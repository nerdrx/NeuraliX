// Forward-pass timing harness (M5.9 speed hunt).
//
// Two modes:
//   1. synthetic plan (default): tiny model, N forwards — isolates kernel +
//      allocation cost, runs in seconds, safe to iterate.
//   2. real GGUF (NEURALIX_TEST_GGUF set): the actual serving path — times
//      ONE cold forward + reports provider cache hits/misses.
//
// Reports wall time per forward so build-flag changes (-march=native, LTO)
// and kernel changes have an A/B number. Not part of ctest (prints only).
#include "runtime/graph_executor.hpp"
#include "runtime/gguf_weight_provider.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace neuralix::runtime;

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

ModelPlan tiny_plan() {
    ModelPlan p;
    p.n_layers = 2;
    p.n_embd = 64;
    p.hc = 2;
    p.low_rank = 8;
    p.head_dim = 16;
    p.n_head_q = 2;
    p.n_head_kv = 1;
    p.idx_dim = 8;
    p.n_idx_head = 1;
    p.idx_top_k = 2;
    p.kpool = 1;
    p.vocab = 64;
    p.ssm_state = 8;
    p.ssm_inner = 32;
    p.ssm_k_heads = 2;
    p.ssm_conv_kernel = 3;
    p.rms_eps = 1e-6f;
    p.ple_ngram = 2;
    p.ple_heads_per_ngram = 1;
    p.ple_conv_kernel = 2;
    p.ple_emb_dim = 16;
    for (int i = 0; i < p.n_layers; ++i) {
        BlockPlan b;
        b.index = i;
        b.kind = i == 0 ? LayerKind::Recurrent : LayerKind::AttentionSparse;
        b.ple = (i == 1);
        b.n_experts = 8;
        b.expert_used = 2;
        b.expert_ffn = 64;
        b.shared_expert = true;
        p.blocks.push_back(b);
    }
    return p;
}

void bench_synthetic(int forwards) {
    auto plan = tiny_plan();
    auto weights = std::make_shared<SyntheticWeightProvider>(plan, 42);
    GraphExecutor exec(plan, weights);
    const int32_t tokens[] = {1, 2, 3, 4}; // must be < plan.vocab (tiny plan vocab=64)
    std::vector<float> logits((size_t)4 * plan.vocab, 0.0f); // [n_tokens, vocab] contract
    // Warm one forward (allocator growth, first-touch faults).
    exec.forward(tokens, 4, logits.data());

    double t0 = now_ms();
    for (int i = 0; i < forwards; ++i) {
        exec.forward(tokens, 4, logits.data());
    }
    double ms = (now_ms() - t0) / forwards;
    std::cout << "[bench] synthetic plan: " << forwards << " forwards of 4 tokens"
              << " -> " << ms << " ms/forward (warm, resident)\n";
}

void bench_real() {
    const char* path = std::getenv("NEURALIX_TEST_GGUF");
    if (!path || !*path) return;
    auto weights = GGUFWeightProvider::open(path, 4ull << 30);
    auto* wraw = weights.get();
    std::vector<TensorSpec> inventory;
    const auto& file = wraw->file();
    inventory.reserve(file.tensors.size());
    for (const auto& info : file.tensors) {
        TensorSpec spec;
        spec.name = info.name;
        spec.dims.assign(info.dimensions.begin(), info.dimensions.end());
        inventory.push_back(std::move(spec));
    }
    auto plan = build_plan(inventory);
    if (!plan.valid()) {
        std::cout << "[bench] REAL model: SKIPPED (plan invalid — synthetic-only)\n";
        return;
    }
    std::shared_ptr<const WeightProvider> wp = std::move(weights);
    GraphExecutor exec(plan, wp);
    // forward() writes logits_out as [n_tokens, vocab] (run_final_mixer),
    // so the buffer MUST be n_tokens*vocab, not vocab — ASAN caught the
    // 1-row overflow when it was plan.vocab. Tokens must be < vocab.
    int32_t safe[4] = {1, 2, 3, 4};
    int n_safe = 0;
    for (int32_t tk : {1, 2, 3, 4}) if (tk < plan.vocab) safe[n_safe++] = tk;
    if (n_safe == 0) { std::cout << "[bench] REAL: no in-range tokens\n"; return; }
    std::vector<float> logits((size_t)n_safe * plan.vocab, 0.0f);

    double t0 = now_ms();
    try {
        exec.forward(safe, n_safe, logits.data());
    } catch (const std::exception& e) {
        std::cout << "[bench] REAL forward threw: " << e.what() << "\n";
        return;
    }
    double ms = now_ms() - t0;
    std::cout << "[bench] REAL model: COLD forward (" << n_safe << " tokens, 1 pass)"
              << " -> " << ms / 1000.0 << " s"
              << " | provider cache hits=" << wraw->cache_hits()
              << " misses=" << wraw->cache_misses() << "\n";
}

} // namespace

int main(int argc, char** argv) {
    int forwards = 20;
    if (argc > 1) forwards = std::atoi(argv[1]);
    if (forwards <= 0) forwards = 20;
    bench_synthetic(forwards);
    bench_real();
    return 0;
}