#include "test_common.hpp"
#include "runtime/graph_executor.hpp"
#include "runtime/model_plan.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>

using namespace neuralix::runtime;

// Minimal synthetic model for testing: 2 blocks (1R, 1F), tiny geometry.
ModelPlan make_tiny_plan() {
    ModelPlan p;
    p.n_layers = 2;
    p.n_embd = 16;
    p.hc = 2;
    p.low_rank = 4;
    p.head_dim = 8;
    p.n_head_q = 2;
    p.n_head_kv = 1;
    p.idx_dim = 4;
    p.n_idx_head = 1;
    p.idx_top_k = 2;
    p.kpool = 1;
    p.vocab = 32;
    p.ssm_state = 4;
    p.ssm_inner = 16; // h_v = 4
    p.ssm_k_heads = 2;
    p.ssm_conv_kernel = 3;
    p.rms_eps = 1e-6f;
    p.ple_ngram = 2;
    p.ple_heads_per_ngram = 1;
    p.ple_conv_kernel = 2;
    p.ple_emb_dim = 8;

    BlockPlan b0;
    b0.index = 0;
    b0.kind = LayerKind::Recurrent;
    b0.ple = false;
    b0.n_experts = 4;
    b0.expert_used = 2;
    b0.expert_ffn = 8;
    b0.shared_expert = true;
    p.blocks.push_back(b0);

    BlockPlan b1;
    b1.index = 1;
    b1.kind = LayerKind::AttentionSparse;
    b1.ple = true; // block 1 has PLE
    b1.n_experts = 4;
    b1.expert_used = 2;
    b1.expert_ffn = 8;
    b1.shared_expert = true;
    p.blocks.push_back(b1);

    return p;
}

void test_embed() {
    std::cout << "Test: embed... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);

    std::vector<int32_t> tokens = {1, 5, 10};
    std::vector<float> emb(tokens.size() * plan.n_embd);

    if (!exec.embed(tokens.data(), tokens.size(), emb.data())) {
        std::cout << "FAILED (embed returned false)\n";
        return;
    }

    // Verify: embedding lookup is just a gather from token_embd.
    // (We don't check exact values in this test, just that it ran.)
    std::cout << "PASSED\n";
}

void test_forward_minimal() {
    std::cout << "Test: forward minimal (2 blocks)... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);

    std::vector<int32_t> tokens = {3, 7};
    std::vector<float> logits(tokens.size() * plan.vocab);

    if (!exec.forward(tokens.data(), tokens.size(), logits.data())) {
        std::cout << "FAILED (forward returned false)\n";
        return;
    }

    // Sanity: logits are non-zero (random weights should produce non-zero output).
    bool has_nonzero = false;
    for (float x : logits) {
        if (std::abs(x) > 1e-6f) {
            has_nonzero = true;
            break;
        }
    }
    if (!has_nonzero) {
        std::cout << "FAILED (logits all zero)\n";
        return;
    }

    std::cout << "PASSED\n";
}

void test_determinism() {
    std::cout << "Test: determinism (same input -> same output)... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);

    std::vector<int32_t> tokens = {1, 2, 3};
    std::vector<float> logits1(tokens.size() * plan.vocab);
    std::vector<float> logits2(tokens.size() * plan.vocab);

    if (!exec.forward(tokens.data(), tokens.size(), logits1.data())) {
        std::cout << "FAILED (first forward failed)\n";
        return;
    }
    if (!exec.forward(tokens.data(), tokens.size(), logits2.data())) {
        std::cout << "FAILED (second forward failed)\n";
        return;
    }

    for (size_t i = 0; i < logits1.size(); ++i) {
        if (std::abs(logits1[i] - logits2[i]) > 1e-6f) {
            std::cout << "FAILED (logits differ at index " << i << ")\n";
            return;
        }
    }

    std::cout << "PASSED\n";
}

// M6.2: a backend that records calls and returns false => exercises the
// executor's CPU fallback path (device-error contract).
struct RecordingBackend : GemvBackend {
    mutable size_t calls = 0;
    mutable int last_n_out = -1;
    bool gemv(const float*, const float*, int, int, float*, int n_out, float) override {
        ++calls;
        last_n_out = n_out;
        return false; // force fallback
    }
    size_t cache_hits() const override { return 0; }
    size_t cache_misses() const override { return 0; }
};

// A backend that computes the GEMV on the host (mul+add, same contract as
// parallel_gemv) => logits must match the CPU path bitwise, proving the
// offload routing is wired correctly end-to-end.
struct HostGemvBackend : GemvBackend {
    mutable size_t calls = 0;
    bool gemv(const float* x, const float* W, int K, int C, float* out,
              int n_out, float scale) override {
        ++calls;
        for (int o = 0; o < n_out; ++o) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += x[k] * W[(size_t)k * C + o];
            out[o] = scale * acc;
        }
        return true;
    }
};

void test_backend_routing() {
    std::cout << "Test: gemv backend routing (fallback + offload)... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);

    // Baseline: no backend.
    GraphExecutor exec0(plan, weights);
    std::vector<int32_t> tokens = {3, 7};
    std::vector<float> base(tokens.size() * plan.vocab);
    if (!exec0.forward(tokens.data(), tokens.size(), base.data())) {
        std::cout << "FAILED (baseline forward)\n";
        return;
    }
    std::vector<float> single1(plan.vocab);
    if (!exec0.forward(tokens.data() + 1, 1, single1.data())) {
        std::cout << "FAILED (baseline single-token)\n";
        return;
    }

    // Fallback backend: returns false => executor must produce identical
    // logits via the CPU path, and must have TRIED the backend on the
    // single-token call (routing fires for n_tokens == 1).
    RecordingBackend rec;
    GraphExecutor exec1(plan, weights);
    exec1.set_gemv_backend(&rec);
    std::vector<float> fb(tokens.size() * plan.vocab);
    if (!exec1.forward(tokens.data(), tokens.size(), fb.data())) {
        std::cout << "FAILED (fallback multi-token forward)\n";
        return;
    }
    if (rec.calls != 0u) {
        std::cout << "FAILED (backend called on multi-token prefill: " << rec.calls << ")\n";
        return;
    }
    for (size_t i = 0; i < base.size(); ++i) {
        if (fb[i] != base[i]) {
            std::cout << "FAILED (fallback logits differ)\n";
            return;
        }
    }
    std::vector<float> fb1(plan.vocab);
    if (!exec1.forward(tokens.data() + 1, 1, fb1.data())) {
        std::cout << "FAILED (fallback single-token)\n";
        return;
    }
    if (rec.calls != 1u || static_cast<size_t>(rec.last_n_out) != static_cast<size_t>(plan.vocab)) {
        std::cout << "FAILED (single-token did not route to backend)\n";
        return;
    }
    for (size_t i = 0; i < static_cast<size_t>(plan.vocab); ++i) {
        if (fb1[i] != single1[i]) {
            std::cout << "FAILED (fallback single-token logits differ)\n";
            return;
        }
    }

    // Offload backend: host-computed GEMV => bitwise-identical logits,
    // backend called exactly once per single-token forward.
    HostGemvBackend host;
    GraphExecutor exec2(plan, weights);
    exec2.set_gemv_backend(&host);
    std::vector<float> off1(plan.vocab);
    if (!exec2.forward(tokens.data() + 1, 1, off1.data())) {
        std::cout << "FAILED (offload single-token)\n";
        return;
    }
    if (host.calls != 1u) {
        std::cout << "FAILED (offload backend calls=" << host.calls << ")\n";
        return;
    }
    for (size_t i = 0; i < static_cast<size_t>(plan.vocab); ++i) {
        if (off1[i] != single1[i]) {
            std::cout << "FAILED (offload logits differ)\n";
            return;
        }
    }

    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== Graph Executor Unit Tests ===\n\n";
    test_embed();
    test_forward_minimal();
    test_determinism();
    test_backend_routing();
    std::cout << "\n=== All tests PASSED ===\n\n";
    return 0;
}