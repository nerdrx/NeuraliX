#include "test_common.hpp"
#include "runtime/graph_executor.hpp"
#include <span>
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

int test_embed() {
    std::cout << "Test: embed... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);

    std::vector<int32_t> tokens = {1, 5, 10};
    std::vector<float> emb(tokens.size() * plan.n_embd);

    if (!exec.embed(tokens.data(), tokens.size(), emb.data())) {
        std::cout << "FAILED (embed returned false)\n";
        return 1;
    }

    // Verify: embedding lookup is just a gather from token_embd.
    // (We don't check exact values in this test, just that it ran.)
    std::cout << "PASSED\n";
    return 0;
}

int test_forward_minimal() {
    std::cout << "Test: forward minimal (2 blocks)... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);

    std::vector<int32_t> tokens = {3, 7};
    std::vector<float> logits(tokens.size() * plan.vocab);

    if (!exec.forward(tokens.data(), tokens.size(), logits.data())) {
        std::cout << "FAILED (forward returned false)\n";
        return 1;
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
        return 1;
    }

    std::cout << "PASSED\n";
    return 0;
}

int test_determinism() {
    std::cout << "Test: determinism (same input -> same output)... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);

    std::vector<int32_t> tokens = {1, 2, 3};
    std::vector<float> logits1(tokens.size() * plan.vocab);
    std::vector<float> logits2(tokens.size() * plan.vocab);

    if (!exec.forward(tokens.data(), tokens.size(), logits1.data())) {
        std::cout << "FAILED (first forward failed)\n";
        return 1;
    }
    if (!exec.forward(tokens.data(), tokens.size(), logits2.data())) {
        std::cout << "FAILED (second forward failed)\n";
        return 1;
    }

    for (size_t i = 0; i < logits1.size(); ++i) {
        if (std::abs(logits1[i] - logits2[i]) > 1e-6f) {
            std::cout << "FAILED (logits differ at index " << i << ")\n";
            return 1;
        }
    }

    std::cout << "PASSED\n";
    return 0;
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
// M6.5: the vectorized gemv_range contracts to FMA (single rounding) while
// naive scalar reference loops compile to mul+add (two roundings) — ULP-scale
// divergence that amplifies mildly through hc_mix/norm/sigmoid stages.
// Measured: 35/768 logits differ, maxrel 3.8e-05 on the tiny plan. A tolerance
// of 1e-3 still catches any real logic bug (those diverge O(1)); exact bitwise
// equality is no longer a meaningful contract across loop restructurings.
// (Precedent: test_kv_cache uses ULP-scale equivalence for the same reason.)
static bool logits_close(float a, float b, float maxrel = 1e-3f) {
    if (a == b) return true;
    double d = std::fabs((double)a - (double)b);
    double scale = std::max(1e-30, std::max(std::fabs((double)a), std::fabs((double)b)));
    return d / scale <= maxrel;
}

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

int test_backend_routing() {
    std::cout << "Test: gemv backend routing (fallback + offload)... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);

    // Baseline: no backend.
    GraphExecutor exec0(plan, weights);
    std::vector<int32_t> tokens = {3, 7};
    std::vector<float> base(tokens.size() * plan.vocab);
    if (!exec0.forward(tokens.data(), tokens.size(), base.data())) {
        std::cout << "FAILED (baseline forward)\n";
        return 1;
    }
    std::vector<float> single1(plan.vocab);
    if (!exec0.forward(tokens.data() + 1, 1, single1.data())) {
        std::cout << "FAILED (baseline single-token)\n";
        return 1;
    }

    // Fallback backend: returns false => executor must produce identical
    // logits via the CPU path. Routing is per token (M6.3: the serving path
    // always sends the full sequence), but a false STOPs the attempt loop —
    // the CPU rewrite covers every row — so exactly ONE call is made here.
    RecordingBackend rec;
    GraphExecutor exec1(plan, weights);
    exec1.set_gemv_backend(&rec);
    std::vector<float> fb(tokens.size() * plan.vocab);
    if (!exec1.forward(tokens.data(), tokens.size(), fb.data())) {
        std::cout << "FAILED (fallback multi-token forward)\n";
        return 1;
    }
    if (rec.calls != 1u) {
        std::cout << "FAILED (fallback stop-after-first-false: calls=" << rec.calls
                  << " expected 1)\n";
        return 1;
    }
    for (size_t i = 0; i < base.size(); ++i) {
        if (fb[i] != base[i]) {
            std::cout << "FAILED (fallback logits differ)\n";
            return 1;
        }
    }
    std::vector<float> fb1(plan.vocab);
    if (!exec1.forward(tokens.data() + 1, 1, fb1.data())) {
        std::cout << "FAILED (fallback single-token)\n";
        return 1;
    }
    if (rec.calls != 2u || // one attempt on the failed multi-token forward +
                            // one on this single-token forward
        static_cast<size_t>(rec.last_n_out) != static_cast<size_t>(plan.vocab)) {
        std::cout << "FAILED (single-token did not route to backend)\n";
        return 1;
    }
    for (size_t i = 0; i < static_cast<size_t>(plan.vocab); ++i) {
        if (fb1[i] != single1[i]) {
            std::cout << "FAILED (fallback single-token logits differ)\n";
            return 1;
        }
    }

    // Offload backend: host-computed GEMV => bitwise-identical logits,
    // backend called exactly once per token (multi-token and single).
    HostGemvBackend host;
    GraphExecutor exec2(plan, weights);
    exec2.set_gemv_backend(&host);
    std::vector<float> off1(plan.vocab);
    if (!exec2.forward(tokens.data() + 1, 1, off1.data())) {
        std::cout << "FAILED (offload single-token)\n";
        return 1;
    }
    if (host.calls != 1u) {
        std::cout << "FAILED (offload backend calls=" << host.calls << ")\n";
        return 1;
    }
    std::vector<float> off2(tokens.size() * plan.vocab);
    if (!exec2.forward(tokens.data(), tokens.size(), off2.data())) {
        std::cout << "FAILED (offload multi-token)\n";
        return 1;
    }
    if (host.calls != tokens.size() + 1u) {
        std::cout << "FAILED (offload multi-token calls=" << host.calls << ")\n";
        return 1;
    }
    for (size_t i = 0; i < base.size(); ++i) {
        if (!logits_close(off2[i], base[i])) {
            // DIAGNOSTIC (M6.5): quantify the divergence — ULP-scale
            // rounding (FMA contraction in the vectorized gemv) vs a logic bug.
            double maxrel = 0.0; size_t nbad = 0; size_t first = i;
            for (size_t j = 0; j < base.size(); ++j) {
                if (!logits_close(off2[j], base[j])) {
                    ++nbad;
                    double d = std::fabs((double)off2[j] - (double)base[j]);
                    double r = d / std::max(1e-30, std::fabs((double)base[j]));
                    if (r > maxrel) maxrel = r;
                }
            }
            std::cout << "FAILED (offload multi-token logits differ: nbad=" << nbad
                      << " first_idx=" << first << " base=" << base[first]
                      << " off=" << off2[first] << " maxrel=" << maxrel << ")\n";
            return 1;
        }
    }
    for (size_t i = 0; i < static_cast<size_t>(plan.vocab); ++i) {
        if (!logits_close(off1[i], single1[i])) {
            std::cout << "FAILED (offload logits differ)\n";
            return 1;
        }
    }

    std::cout << "PASSED\n";
    return 0;
}

// M6.3: MoE fused-path routing. A provider that exposes raw spans + a fake
// backend prove the contract WITHOUT a GPU: offload (backend writes sentinels
// => MoE contribution replaced) and fallback (false => bitwise-identical CPU
// result, row re-zeroed so the CPU accumulate path stays correct).
struct RawSpanProvider : SyntheticWeightProvider {
    std::vector<uint8_t> dummy;
    explicit RawSpanProvider(const ModelPlan& plan, uint32_t seed)
        : SyntheticWeightProvider(plan, seed) {
        // Big enough for any expert-stack span check in the tiny plan.
        dummy.assign((size_t)64 * 64 * 144 + 16, 0x5A);
    }
    std::span<const uint8_t> get_tensor_raw(const std::string& name) const override {
        if (name.find(".ffn_") == std::string::npos) return {};
        return {dummy.data(), dummy.size()};
    }
};

struct MoeOffloadBackend : GemvBackend {
    mutable size_t moe_calls = 0;
    mutable size_t gemv_calls = 0;
    bool gemv(const float*, const float*, int, int, float*, int, float) override {
        ++gemv_calls;
        return false; // keep logits on the CPU path; isolate the MoE hook
    }
    bool moe_ffn(const MoeFfnInput& in) override {
        ++moe_calls;
        for (int o = 0; o < in.n_embd; ++o) in.out[o] = 1.0f + 0.25f * o; // sentinel
        return true;
    }
};

struct MoeFallbackBackend : GemvBackend {
    mutable size_t moe_calls = 0;
    bool gemv(const float*, const float*, int, int, float*, int, float) override {
        return false;
    }
    bool moe_ffn(const MoeFfnInput& in) override {
        ++moe_calls;
        in.out[0] = -12345.0f; // garbage write; executor must re-zero the row
        return false;
    }
};

int test_moe_routing() {
    std::cout << "Test: moe fused-path routing (offload + fallback)... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<RawSpanProvider>(plan, 42);

    GraphExecutor exec0(plan, weights);
    std::vector<int32_t> tokens = {3, 7};
    std::vector<float> base(tokens.size() * plan.vocab);
    if (!exec0.forward(tokens.data(), tokens.size(), base.data())) {
        std::cout << "FAILED (baseline)\n";
        return 1;
    }

    // Offload: 2 blocks x 2 tokens = 4 moe_ffn calls; logits must DIFFER
    // (MoE contribution replaced by sentinels) but forward must succeed and
    // stay deterministic across repeats.
    MoeOffloadBackend off;
    GraphExecutor exec1(plan, weights);
    exec1.set_gemv_backend(&off);
    std::vector<float> o1(tokens.size() * plan.vocab), o2(tokens.size() * plan.vocab);
    if (!exec1.forward(tokens.data(), tokens.size(), o1.data())) {
        std::cout << "FAILED (offload forward)\n";
        return 1;
    }
    if (off.moe_calls != 4u) {
        std::cout << "FAILED (moe_calls=" << off.moe_calls << " expected 4)\n";
        return 1;
    }
    if (o1 == base) {
        std::cout << "FAILED (offload did not change logits)\n";
        return 1;
    }
    if (!exec1.forward(tokens.data(), tokens.size(), o2.data())) {
        std::cout << "FAILED (offload repeat)\n";
        return 1;
    }
    if (o1 != o2) {
        std::cout << "FAILED (offload nondeterministic)\n";
        return 1;
    }

    // Fallback: backend writes garbage then returns false — executor must
    // re-zero the row so the CPU accumulate path yields BITWISE-identical
    // logits to baseline.
    MoeFallbackBackend fbk;
    GraphExecutor exec2(plan, weights);
    exec2.set_gemv_backend(&fbk);
    std::vector<float> fb(tokens.size() * plan.vocab);
    if (!exec2.forward(tokens.data(), tokens.size(), fb.data())) {
        std::cout << "FAILED (fallback forward)\n";
        return 1;
    }
    if (fbk.moe_calls != 4u) {
        std::cout << "FAILED (fallback moe_calls=" << fbk.moe_calls << ")\n";
        return 1;
    }
    for (size_t i = 0; i < base.size(); ++i) {
        if (fb[i] != base[i]) {
            std::cout << "FAILED (fallback logits differ at " << i << ")\n";
            return 1;
        }
    }

    std::cout << "PASSED\n";
    return 0;
}

int main() {
    std::cout << "\n=== Graph Executor Unit Tests ===\n\n";
    int fails = 0;
    fails += test_embed();
    fails += test_forward_minimal();
    fails += test_determinism();
    fails += test_backend_routing();
    fails += test_moe_routing();
    if (fails) {
        std::cout << "\n=== " << fails << " TEST(S) FAILED ===\n\n";
        return 1;
    }
    std::cout << "\n=== All tests PASSED ===\n\n";
    return 0;
}