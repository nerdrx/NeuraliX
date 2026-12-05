// Sampler unit tests (M5 serving): greedy, top-k, top-p, min-p, repetition
// penalty, determinism. No model needed — pure logits in, token out.
#include "test_common.hpp"
#include "server/sampler.hpp"
#include <random>
#include <set>
#include <vector>

using namespace neuralix::server;

static void test_greedy() {
    std::cout << "Test: greedy argmax... ";
    const float logits[] = {0.1f, 5.0f, 0.2f, 5.0f, -1.0f};
    // Note: tie between idx 1 and 3 — first max wins (strict >).
    CHECK(greedy_token(logits, 5) == 1);
    std::cout << "PASSED\n";
}

static void test_topk1_is_greedy() {
    std::cout << "Test: top_k=1 equals greedy... ";
    const float logits[] = {0.1f, 5.0f, 0.2f, -1.0f, 3.0f};
    std::mt19937 rng(7);
    SamplingParams p;
    p.temperature = 0.8f; // would sample otherwise
    p.top_k = 1;
    CHECK(sample_token(logits, 5, p, rng) == 1);
    std::cout << "PASSED\n";
}

static void test_determinism() {
    std::cout << "Test: determinism (same seed -> same sequence)... ";
    const float logits[] = {1.0f, 2.0f, 3.0f, 0.5f, 4.0f, 1.5f};
    SamplingParams p;
    p.temperature = 1.2f;
    p.top_k = 4;
    p.top_p = 0.9f;

    std::vector<int32_t> seq_a, seq_b;
    for (int run = 0; run < 2; ++run) {
        std::mt19937 rng(p.seed);
        std::vector<int32_t>& seq = (run == 0) ? seq_a : seq_b;
        for (int i = 0; i < 50; ++i) {
            seq.push_back(sample_token(logits, 6, p, rng));
        }
    }
    CHECK(seq_a == seq_b);
    std::cout << "PASSED\n";
}

static void test_topk_respected() {
    std::cout << "Test: top_k filter... ";
    // Logits: idx2 dominant, idx5 second, rest tiny.
    const float logits[] = {0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 2.0f};
    std::mt19937 rng(123);
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 2;
    std::set<int32_t> seen;
    for (int i = 0; i < 200; ++i) seen.insert(sample_token(logits, 6, p, rng));
    // With top_k=2 only idx 2 and 5 can ever be sampled (their softmax mass
    // dominates after filtering; the tiny ones are cut).
    CHECK(seen.size() <= 2);
    CHECK(seen.count(2) == 1);
    CHECK(seen.count(5) == 1);
    std::cout << "PASSED\n";
}

static void test_topp_respected() {
    std::cout << "Test: top_p nucleus... ";
    // softmax([4,3,0,0,0]): idx0 ~0.731, idx1 ~0.269, rest ~0.
    // top_p=0.8 nucleus = {idx0, idx1} exactly (0.731 < 0.8 <= 1.0).
    const float logits[] = {4.0f, 3.0f, 0.0f, 0.0f, 0.0f};
    std::mt19937 rng(99);
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 0.8f;
    std::set<int32_t> seen;
    for (int i = 0; i < 300; ++i) seen.insert(sample_token(logits, 5, p, rng));
    CHECK(seen.count(0) == 1);
    CHECK(seen.count(1) == 1);
    CHECK(seen.count(2) == 0); // outside the nucleus
    CHECK(seen.count(3) == 0);
    CHECK(seen.count(4) == 0);
    std::cout << "PASSED\n";
}

static void test_minp_respected() {
    std::cout << "Test: min_p filter... ";
    const float logits[] = {4.0f, 3.9f, 0.0f, 0.0f, 0.0f};
    std::mt19937 rng(55);
    SamplingParams p;
    p.temperature = 1.0f;
    p.min_p = 0.5f; // keep only tokens >= 0.5 * max_prob
    std::set<int32_t> seen;
    for (int i = 0; i < 300; ++i) seen.insert(sample_token(logits, 5, p, rng));
    CHECK(seen.count(0) == 1);
    CHECK(seen.count(2) == 0); // ~0 prob tokens must be cut
    std::cout << "PASSED\n";
}

static void test_repetition_penalty() {
    std::cout << "Test: repetition penalty... ";
    // Without penalty idx1 wins; with a heavy penalty on idx1 it must lose.
    const float logits[] = {1.0f, 3.0f, 2.0f};
    std::mt19937 rng(11);
    SamplingParams clean;
    clean.temperature = 0.0f;
    CHECK(sample_token(logits, 3, clean, rng) == 1);

    SamplingParams penalized;
    penalized.temperature = 0.0f;
    penalized.repetition_penalty = 4.0f;
    penalized.repeat_tokens = {1};
    // 3.0 / 4.0 = 0.75 < 2.0 -> idx2 now wins.
    CHECK(sample_token(logits, 3, penalized, rng) == 2);
    std::cout << "PASSED\n";
}

static void test_edge_cases() {
    std::cout << "Test: edge cases... ";
    const float one[] = {2.5f};
    std::mt19937 rng(3);
    SamplingParams p;
    p.temperature = 1.0f;
    CHECK(sample_token(one, 1, p, rng) == 0);

    // All-equal logits: any token is valid, must not crash or hang.
    const float flat[] = {0.0f, 0.0f, 0.0f, 0.0f};
    p.top_p = 0.5f;
    int32_t t = sample_token(flat, 4, p, rng);
    CHECK(t >= 0 && t < 4);
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "=== Sampler Tests ===\n";
    test_greedy();
    test_topk1_is_greedy();
    test_determinism();
    test_topk_respected();
    test_topp_respected();
    test_minp_respected();
    test_repetition_penalty();
    test_edge_cases();
    std::cout << "=== All sampler tests PASSED ===\n";
    return 0;
}