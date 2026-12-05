// M3 MoE router tests: softmax, top-8 selection, dispatch permutation,
// weighted reduction — cross-checked against naive brute-force references.
#include "kernels/moe/moe_router.hpp"
#include "gguf/gguf_parser.hpp"
#include <vector>
#include <cmath>
#include <numeric>
#include <random>
#include <iostream>
#include <algorithm>
#include "test_common.hpp"

using namespace neuralix::kernels;

namespace {

// Deterministic PRNG for reproducibility
std::vector<float> rand_logits(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, 3.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// Naive brute-force top-k: full sort, take first K, tie-break by index
void brute_top_k(const std::vector<float>& probs, uint32_t k,
                 std::vector<uint32_t>& idx, std::vector<float>& w) {
    std::vector<size_t> order(probs.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return probs[a] > probs[b]; });
    idx.resize(k);
    w.resize(k);
    double sum = 0;
    for (uint32_t s = 0; s < k; ++s) {
        idx[s] = static_cast<uint32_t>(order[s]);
        w[s] = probs[order[s]];
        sum += probs[order[s]];
    }
    for (auto& x : w) x = static_cast<float>(x / sum);
}

} // namespace

void test_softmax() {
    std::cout << "Test: router softmax... ";
    
    const size_t E = 256;
    auto logits = rand_logits(E, 42);
    std::vector<float> probs(E);
    CHECK(router_softmax(logits.data(), probs.data(), E));
    
    double sum = 0;
    for (float p : probs) {
        CHECK(p >= 0.0f);
        CHECK(p <= 1.0f);
        sum += p;
    }
    CHECK(std::abs(sum - 1.0) < 1e-5);
    
    // Stability: huge logits must not overflow
    std::vector<float> big(E, -1000.0f);
    big[7] = 1000.0f;
    std::vector<float> bp(E);
    CHECK(router_softmax(big.data(), bp.data(), E));
    CHECK(bp[7] > 0.999f);
    CHECK(std::abs(std::accumulate(bp.begin(), bp.end(), 0.0) - 1.0) < 1e-5);
    
    // Zero logits -> uniform
    std::vector<float> zero(E, 0.0f);
    std::vector<float> up(E);
    CHECK(router_softmax(zero.data(), up.data(), E));
    for (float p : up) CHECK(std::abs(p - 1.0 / E) < 1e-6);
    
    CHECK(!router_softmax(nullptr, nullptr, 0));
    std::cout << "PASSED\n";
}

void test_top_k_matches_brute_force() {
    std::cout << "Test: top-8 matches brute force (50 random tokens)... ";
    
    const size_t E = 256;
    constexpr uint32_t K = 8;
    std::mt19937 rng(1234);
    
    for (int trial = 0; trial < 50; ++trial) {
        auto logits = rand_logits(E, trial * 7919u + 1);
        std::vector<float> probs(E);
        router_softmax(logits.data(), probs.data(), E);
        
        std::vector<uint32_t> mine_idx(K);
        std::vector<float> mine_w(K), mine_p(K);
        CHECK(router_top_k(probs.data(), E, K, mine_idx.data(), mine_w.data(), mine_p.data()));
        
        std::vector<uint32_t> ref_idx;
        std::vector<float> ref_w;
        brute_top_k(probs, K, ref_idx, ref_w);
        
        CHECK(mine_idx == ref_idx);
        for (uint32_t s = 0; s < K; ++s) {
            CHECK(std::abs(mine_w[s] - ref_w[s]) < 1e-6f);
        }
        // Weights sum to 1, descending order
        double wsum = 0;
        for (uint32_t s = 0; s < K; ++s) wsum += mine_w[s];
        CHECK(std::abs(wsum - 1.0) < 1e-5);
        for (uint32_t s = 1; s < K; ++s) CHECK(mine_p[s] <= mine_p[s - 1]);
    }
    std::cout << "PASSED\n";
}

void test_top_k_tie_breaking() {
    std::cout << "Test: top-k tie-breaking (lower index wins)... ";
    
    // All-equal probs: must select 0..7 in order, deterministically
    std::vector<float> flat(256, 1.0f / 256);
    std::vector<uint32_t> idx(8);
    std::vector<float> w(8), p(8);
    CHECK(router_top_k(flat.data(), 256, 8, idx.data(), w.data(), p.data()));
    for (uint32_t s = 0; s < 8; ++s) {
        CHECK(idx[s] == s);
        CHECK(std::abs(w[s] - 0.125f) < 1e-6f);   // 1/8 after renorm
    }
    
    // Two-way tie at the boundary: indices 5 and 100 equal, both outside top-8
    std::vector<float> tie(256, 0.001f);
    for (int i = 0; i < 8; ++i) tie[i] = 0.5f;
    tie[5] = tie[100] = 0.001f;
    CHECK(router_top_k(tie.data(), 256, 8, idx.data(), w.data(), p.data()));
    for (uint32_t s = 0; s < 8; ++s) CHECK(idx[s] < 8);
    
    CHECK(!router_top_k(flat.data(), 4, 8, idx.data(), w.data(), p.data()));  // len < K
    std::cout << "PASSED\n";
}

void test_dispatch_plan() {
    std::cout << "Test: dispatch plan counting sort... ";
    
    // 4 tokens, deterministic expert assignment (K=8 slots each = 32 ids)
    const uint32_t ids[] = {
        5, 3, 5, 200,   0, 0, 0, 0,   // token 0
        3, 3, 7, 200,   0, 0, 0, 0,   // token 1
        200, 0, 0, 5,   0, 0, 0, 0,   // token 2
        7, 7, 7, 5,     0, 0, 0, 0    // token 3
    };
    static_assert(sizeof(ids) / sizeof(ids[0]) == 32, "need num_tokens * K ids");
    auto plan = build_dispatch_plan(ids, 4, 256);
    
    CHECK(plan.permuted_token.size() == 32);
    CHECK(plan.expert_offsets[256] == 32);
    
    // Expert 3 has 3 positions (t0s1, t1s0, t1s1), in token order
    uint32_t e3 = plan.expert_offsets[3];
    CHECK(plan.expert_offsets[4] - e3 == 3);
    CHECK(plan.permuted_token[e3] == 0 && plan.permuted_slot[e3] == 1);
    CHECK(plan.permuted_token[e3 + 1] == 1 && plan.permuted_slot[e3 + 1] == 0);
    CHECK(plan.permuted_token[e3 + 2] == 1 && plan.permuted_slot[e3 + 2] == 1);
    
    // Expert 5: t0s0, t0s2, t2s3, t3s3 -> 4 positions in (token, slot) order
    uint32_t e5 = plan.expert_offsets[5];
    CHECK(plan.expert_offsets[6] - e5 == 4);
    CHECK(plan.permuted_token[e5] == 0 && plan.permuted_slot[e5] == 0);
    CHECK(plan.permuted_token[e5 + 1] == 0 && plan.permuted_slot[e5 + 1] == 2);
    CHECK(plan.permuted_token[e5 + 2] == 2 && plan.permuted_slot[e5 + 2] == 3);
    CHECK(plan.permuted_token[e5 + 3] == 3 && plan.permuted_slot[e5 + 3] == 3);
    
    // Every expert's range partitions all 32 positions exactly once
    std::vector<int> seen(256, 0);
    for (uint32_t p = 0; p < 32; ++p) seen[plan.permuted_token[p]]++;
    // sanity: token counts don't matter, but positions do — verify via offsets
    for (uint32_t e = 0; e < 256; ++e) {
        CHECK(plan.expert_offsets[e + 1] >= plan.expert_offsets[e]);
    }
    CHECK(plan.expert_offsets[0] == 0);
    std::cout << "PASSED\n";
}

void test_weighted_reduce() {
    std::cout << "Test: weighted expert reduction... ";
    
    // 2 tokens, hidden 4. Token 0 routes to experts {3 (w 0.75), 7 (w 0.25)}
    const uint32_t ids[] = {3, 7, 0,0,0,0,0,0,   7, 3, 0,0,0,0,0,0};
    static_assert(sizeof(ids) / sizeof(ids[0]) == 16, "need 2 tokens * K=8");
    auto plan = build_dispatch_plan(ids, 2, 256);
    
    // Build fake expert outputs in permuted layout: each row = slot index
    // encoded as value. expert_out row p must equal the source that produced it.
    const uint32_t hidden = 4;
    std::vector<float> expert_out(plan.total_positions() * hidden);
    // Token 0: slot0->expert3 (w 0.75), slot1->expert7 (w 0.25)
    // Token 1: slot0->expert7 (w 0.25), slot1->expert3 (w 0.75)
    std::vector<float> sel_w(16, 0.0f);
    sel_w[0] = 0.75f; sel_w[1] = 0.25f;
    sel_w[8] = 0.25f; sel_w[9] = 0.75f;
    for (size_t p = 0; p < plan.total_positions(); ++p) {
        // encode: row value = token*100 + slot (so we can verify provenance)
        const float v = plan.permuted_token[p] * 100.0f + plan.permuted_slot[p];
        for (uint32_t h = 0; h < hidden; ++h)
            expert_out[p * hidden + h] = v;
    }
    
    std::vector<float> out(2 * hidden, -1.0f);
    CHECK(expert_weighted_reduce(expert_out.data(), plan, sel_w.data(), 2, hidden, out.data()));
    
    // Token 0: 0.75 * (row for t0 slot3) + 0.25 * (row for t0 slot7)
    // Token 1: 0.25 * (row for t1 slot7) + 0.75 * (row for t1 slot3)
    // Row values encode token*100 + slot.
    // Token 0: slot0 (expert3, w 0.75) -> row 0;   slot1 (expert7, w 0.25) -> row 1
    // Token 1: slot0 (expert7, w 0.25) -> row 100; slot1 (expert3, w 0.75) -> row 101
    const float expect0 = 0.75f * 0.0f + 0.25f * 1.0f;              // = 0.25
    const float expect1 = 0.25f * 100.0f + 0.75f * 101.0f;          // = 100.75
    for (uint32_t h = 0; h < hidden; ++h) {
        CHECK(std::abs(out[h] - expect0) < 1e-4f);
        CHECK(std::abs(out[hidden + h] - expect1) < 1e-4f);
    }
    
    // Dimension mismatch rejected
    std::vector<float> dummy(8);
    CHECK(!expert_weighted_reduce(dummy.data(), plan, sel_w.data(), 3, hidden, out.data()));
    std::cout << "PASSED\n";
}

// Real router weights: dequantize-free F32 gate_inp — verify softmax+top-8
// produces a sane expert distribution over a synthetic hidden state.
void test_real_router_weights() {
    std::cout << "Test: real router weight distribution... ";
    const char* path = std::getenv("NEURALIX_TEST_GGUF");
    if (!path) { std::cout << "SKIPPED\n"; return; }
    
    auto file = neuralix::gguf::GGUFParser::parse_file(path);
    CHECK(file.has_value());
    if (!file.has_value()) return;
    auto& f = file.value();
    
    const auto* gate = f.find_tensor("blk.0.ffn_gate_inp.weight");
    CHECK(gate != nullptr);
    if (gate) {
        CHECK(gate->dimensions.size() == 2);
        CHECK(gate->dimensions[0] == 2048);   // hidden
        CHECK(gate->dimensions[1] == 256);    // experts
        CHECK(gate->type == neuralix::gguf::GGUFType::F32);
        
        auto data = f.get_tensor_data(*gate);
        CHECK(!data.empty());
        
        // logits = hidden_state @ W  (W is [2048, 256] row-major = hidden x expert)
        // Synthetic hidden state: deterministic pattern
        std::vector<float> hidden_state(2048), probs(256);
        std::mt19937 rng(99);
        std::normal_distribution<float> d(0.0f, 1.0f);
        for (auto& x : hidden_state) x = d(rng);
        
        std::vector<float> logits(256, 0.0f);
        const float* W = reinterpret_cast<const float*>(data.data());
        for (uint32_t e = 0; e < 256; ++e) {
            double acc = 0;
            for (uint32_t h = 0; h < 2048; ++h) acc += (double)hidden_state[h] * W[h * 256 + e];
            logits[e] = (float)acc;
        }
        CHECK(router_softmax(logits.data(), probs.data(), 256));
        
        std::vector<uint32_t> idx(8);
        std::vector<float> w(8), p(8);
        CHECK(router_top_k(probs.data(), 256, 8, idx.data(), w.data(), p.data()));
        
        // Distribution sanity: weights sum to 1, all positive, distinct experts
        double ws = 0;
        std::vector<char> seen(256, 0);
        for (uint32_t s = 0; s < 8; ++s) {
            CHECK(w[s] > 0.0f);
            CHECK(idx[s] < 256);
            CHECK(!seen[idx[s]]);
            seen[idx[s]] = 1;
            ws += w[s];
        }
        CHECK(std::abs(ws - 1.0) < 1e-4);
    }
    
    neuralix::gguf::GGUFParser::munmap(f.data_ptr, f.data_size);
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== MoE Router Unit Tests (M3) ===\n\n";
    try {
        test_softmax();
        test_top_k_matches_brute_force();
        test_top_k_tie_breaking();
        test_dispatch_plan();
        test_weighted_reduce();
        test_real_router_weights();
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED with exception: " << e.what() << "\n\n";
        return 1;
    }
}