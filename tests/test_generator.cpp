// Generator loop tests (M5 serving): greedy generation, determinism,
// stop conditions, streaming callback. Runs on the tiny synthetic model
// (2 blocks, vocab 32) — fast, no GGUF needed.
#include "test_common.hpp"
#include "runtime/graph_executor.hpp"
#include "server/generator.hpp"

#include <memory>
#include <vector>

using namespace neuralix;

static runtime::ModelPlan make_tiny_plan() {
    runtime::ModelPlan p;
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

    runtime::BlockPlan b0;
    b0.index = 0;
    b0.kind = runtime::LayerKind::Recurrent;
    b0.ple = false;
    b0.n_experts = 4;
    b0.expert_used = 2;
    b0.expert_ffn = 8;
    b0.shared_expert = true;
    p.blocks.push_back(b0);

    runtime::BlockPlan b1;
    b1.index = 1;
    b1.kind = runtime::LayerKind::AttentionSparse;
    b1.ple = true; // block 1 has PLE
    b1.n_experts = 4;
    b1.expert_used = 2;
    b1.expert_ffn = 8;
    b1.shared_expert = true;
    p.blocks.push_back(b1);
    return p;
}

static server::Generator make_generator() {
    auto plan = make_tiny_plan();
    auto weights = std::make_shared<runtime::SyntheticWeightProvider>(plan, 42);
    return server::Generator(plan, weights);
}

static void test_greedy_generation() {
    std::cout << "Test: greedy generation... ";
    auto gen = make_generator();
    server::GenerationConfig cfg;
    cfg.max_new_tokens = 5; // greedy by default (temperature 0)

    server::GenerationResult res;
    CHECK(gen.generate({1, 2, 3}, cfg, nullptr, &res));
    CHECK(res.generated.size() == 5);
    CHECK(res.tokens.size() == 8); // 3 prompt + 5 generated
    CHECK(res.tokens.front() == 1);
    CHECK(res.prompt.size() == 3);
    CHECK(res.finish == server::FinishReason::MaxTokens);
    CHECK(res.forward_calls == 5);
    for (int32_t t : res.generated) CHECK(t >= 0 && t < 32);
    std::cout << "PASSED\n";
}

static void test_determinism() {
    std::cout << "Test: determinism (same config -> same tokens)... ";
    auto gen = make_generator();
    server::GenerationConfig cfg;
    cfg.max_new_tokens = 6;
    cfg.sampling.temperature = 0.9f; // exercise the sampling path too
    cfg.sampling.top_k = 8;
    cfg.sampling.seed = 777;

    server::GenerationResult a, b;
    CHECK(gen.generate({4, 5, 6, 7}, cfg, nullptr, &a));
    CHECK(gen.generate({4, 5, 6, 7}, cfg, nullptr, &b));
    CHECK(a.generated == b.generated);
    std::cout << "PASSED\n";
}

static void test_stop_token() {
    std::cout << "Test: stop token halts generation... ";
    auto gen = make_generator();
    server::GenerationConfig cfg;
    cfg.max_new_tokens = 10;

    // First run: learn what the greedy model emits first.
    server::GenerationResult probe;
    CHECK(gen.generate({1, 2, 3}, cfg, nullptr, &probe));
    CHECK(!probe.generated.empty());
    const int32_t stopper = probe.generated[0];

    // Second run: that token is now a stop token -> halts after 1 token.
    server::GenerationConfig cfg2 = cfg;
    cfg2.stop_tokens = {stopper};
    server::GenerationResult res;
    CHECK(gen.generate({1, 2, 3}, cfg2, nullptr, &res));
    CHECK(res.generated.size() == 1);
    CHECK(res.generated[0] == stopper);
    CHECK(res.finish == server::FinishReason::StopToken);
    std::cout << "PASSED\n";
}

static void test_streaming_callback() {
    std::cout << "Test: streaming callback fires per token... ";
    auto gen = make_generator();
    server::GenerationConfig cfg;
    cfg.max_new_tokens = 4;

    server::GenerationResult res;
    std::vector<int32_t> streamed;
    CHECK(gen.generate({9, 9}, cfg,
                       [&](int32_t t) { streamed.push_back(t); }, &res));
    CHECK(streamed == res.generated);
    CHECK(streamed.size() == 4);
    std::cout << "PASSED\n";
}

static void test_invalid_inputs() {
    std::cout << "Test: invalid inputs rejected... ";
    auto gen = make_generator();
    server::GenerationConfig cfg;
    cfg.max_new_tokens = 2;

    CHECK(!gen.generate({}, cfg));                    // empty prompt
    CHECK(!gen.generate({32}, cfg));                  // token >= vocab
    CHECK(!gen.generate({-1}, cfg));                  // negative token
    CHECK(!gen.generate({1, 2}, cfg) == false);       // sanity: valid ok
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "=== Generator Tests ===\n";
    test_greedy_generation();
    test_determinism();
    test_stop_token();
    test_streaming_callback();
    test_invalid_inputs();
    std::cout << "=== All generator tests PASSED ===\n";
    return 0;
}