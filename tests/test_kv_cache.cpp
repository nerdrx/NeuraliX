// M6.4 KV-cache equivalence tests: the incremental decode path (prefill +
// decode_cached) must produce per-step logits within 1e-5 relative of the
// stateless full-recompute reference, and be deterministic across repeats.
#include "test_common.hpp"
#include "runtime/graph_executor.hpp"
#include "runtime/model_plan.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

using namespace neuralix::runtime;

// Minimal synthetic model for testing: 2 blocks (1R, 1F), tiny geometry.
// Mirrors tests/test_graph_executor.cpp::make_tiny_plan.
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

    BlockPlan b1 = b0;
    b1.index = 1;
    b1.kind = LayerKind::AttentionSparse;
    b1.ple = true;
    p.blocks.push_back(b1);

    return p;
}

static double rel_err(const float* a, const float* b, size_t n) {
    // Scale-relative error: denominator is the MAX |a| over the row (the
    // logit scale), not per-element. Per-element denominators explode on
    // near-zero logits and mask the fact that 3.7e-08 abs == 1-2 ULP.
    double scale = 0.0, worst = 0.0;
    for (size_t i = 0; i < n; ++i) scale = std::max(scale, (double)std::abs(a[i]));
    scale = std::max(scale, 1e-12);
    for (size_t i = 0; i < n; ++i) {
        worst = std::max(worst, std::abs((double)a[i] - (double)b[i]) / scale);
    }
    return worst;
}

// Reference: full-recompute logits at position `pos` for seq[0..pos].
static void ref_logits(GraphExecutor& exec, const std::vector<int32_t>& seq,
                       int pos, std::vector<float>& out) {
    out.assign((size_t)(pos + 1) * exec.plan().vocab, 0.0f);
    CHECK(exec.forward(seq.data(), pos + 1, out.data()));
}

void test_incremental_equivalence() {
    std::cout << "test: incremental decode == full recompute ... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);
    const size_t vocab = plan.vocab;

    std::vector<int32_t> prompt = {3, 7, 11, 15, 19, 2, 5, 9}; // 8 tokens
    DecodeCache cache;

    // Prefill: cache build + last-position logits must match reference.
    std::vector<float> pre_logits;
    ref_logits(exec, prompt, (int)prompt.size() - 1, pre_logits);
    std::vector<float> cached_last(vocab);
    CHECK(exec.prefill(prompt.data(), (int)prompt.size(), cached_last.data(), cache));
    CHECK(cache.active);
    CHECK(cache.n_cached == (int)prompt.size());
    double e = rel_err(pre_logits.data() + (prompt.size() - 1) * vocab,
                       cached_last.data(), vocab);
    CHECK(e < 1e-5); // prefill logits == reference last position

    // Decode: append tokens one at a time; each step must match the
    // from-scratch forward on the growing sequence at the last position.
    std::vector<int32_t> gen = {13, 17, 21, 25, 29, 31}; // 6 new tokens
    std::vector<int32_t> seq = prompt;
    std::vector<float> ref_all;
    for (size_t s = 0; s < gen.size(); ++s) {
        seq.push_back(gen[s]);
        ref_logits(exec, seq, (int)seq.size() - 1, ref_all);
        std::vector<float> got(vocab);
        CHECK(exec.decode_cached(gen[s], cache, got.data()));
        double er = rel_err(ref_all.data() + (seq.size() - 1) * vocab,
                            got.data(), vocab);
        if (!(er < 1e-5)) {
            std::cerr << "\n  step " << s << " rel_err=" << er << "\n";
        }
        CHECK(er < 1e-5);
        CHECK(cache.n_cached == (int)seq.size());
    }
    std::cout << "ok (max rel_err < 1e-5 over " << gen.size() << " steps) ";
}

void test_determinism() {
    std::cout << "test: incremental decode is deterministic ... ";
    ModelPlan plan = make_tiny_plan();
    std::vector<int32_t> prompt = {3, 7, 11, 15, 19, 2, 5, 9};

    auto run_once = [&]() {
        auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
        GraphExecutor exec(plan, weights);
        DecodeCache cache;
        std::vector<float> out(plan.vocab);
        CHECK(exec.prefill(prompt.data(), (int)prompt.size(), out.data(), cache));
        for (int32_t tok : {13, 17, 21}) {
            CHECK(exec.decode_cached(tok, cache, out.data()));
        }
        return out;
    };
    std::vector<float> a = run_once();
    std::vector<float> b = run_once();
    CHECK(a == b); // bitwise identical across repeats
    std::cout << "ok ";
}

void test_cache_bytes_bounded() {
    std::cout << "test: cache size bounded + formula sane ... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);
    std::vector<int32_t> prompt = {3, 7, 11, 15, 19, 2, 5, 9};
    DecodeCache cache;
    std::vector<float> out(plan.vocab);
    CHECK(exec.prefill(prompt.data(), (int)prompt.size(), out.data(), cache));
    size_t b0 = exec.cache_bytes(cache);
    CHECK(b0 > 0);
    for (int i = 0; i < 10; ++i) {
        CHECK(exec.decode_cached(13 + i, cache, out.data()));
    }
    size_t b1 = exec.cache_bytes(cache);
    // R-block conv windows are bounded: growth must come only from F-block
    // k/v pools (linear in tokens), and stay small for a 10-token growth.
    CHECK(b1 > b0);
    CHECK(b1 - b0 < 10 * 1024); // < 10 KB for 10 tokens on the tiny plan
    std::cout << "ok (" << b0 << "B -> " << b1 << "B) ";
}

void test_invalid_inputs() {
    std::cout << "test: invalid inputs rejected ... ";
    ModelPlan plan = make_tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);
    DecodeCache cache;
    std::vector<float> out(plan.vocab);
    CHECK(!exec.decode_cached(1, cache, out.data())); // no prefill yet
    CHECK(!exec.prefill(nullptr, 4, out.data(), cache));
    CHECK(!exec.prefill(out.empty() ? nullptr : (int32_t*)"\x01\x02", 0, out.data(), cache));
    std::cout << "ok ";
}

int main() {
    std::cout << "=== KV-cache (M6.4) tests ===\n";
    test_incremental_equivalence();
    test_determinism();
    test_cache_bytes_bounded();
    test_invalid_inputs();
    std::cout << "\n=== All KV-cache tests PASSED ===\n";
    return 0;
}