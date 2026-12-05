// M3.4 FSA tests: indexer scoring, pool keys, QSA selection, masked GQA
// attention vs naive softmax, output gate.
#include "kernels/attention/fsa_cpu.hpp"
#include <vector>
#include <random>
#include <iostream>
#include <algorithm>
#include "test_common.hpp"

using namespace neuralix::kernels;

void test_lightning_indexer_scores() {
    std::cout << "Test: lightning indexer score = sum_h ReLU(q.k)*w + mask... ";
    // 1 token, 2 idx heads, dim 4, 2 pools
    const int T = 1, H = 2, D = 4, P = 2;
    std::vector<float> q = {
        // token 0, head 0, dim 4
         1.0f, -1.0f,  0.5f,  0.0f,
        // token 0, head 1
        -0.5f,  0.5f,  1.0f,  1.0f,
    };
    std::vector<float> kp = {
        // pool 0
         1.0f,  1.0f,  0.0f,  0.0f,
        // pool 1
        -1.0f,  0.0f,  1.0f, -1.0f,
    };
    std::vector<float> w = {0.25f, 0.5f};          // prescaled weights
    std::vector<float> mask = {0.0f, -INFINITY};   // pool 1 invisible
    std::vector<float> out((size_t)T * P, 12345.0f);

    lightning_indexer_scores(q.data(), kp.data(), w.data(), mask.data(), T, H, D, P, out.data());

    // hand computation:
    // head0: q0.k0 = 1*1 + -1*1 + 0 = 0    -> ReLU = 0
    //        q0.k1 = -1 + 0 + 0.5 + 0 = -0.5 -> ReLU = 0
    // head1: q1.k0 = -0.5 + 0.5 + 0 + 0 = 0 -> ReLU = 0
    //        q1.k1 = 0.5 + 0 + 1 - 1 = 0.5  -> ReLU = 0.5
    // score[0] = 0*0.25 + 0*0.5 + 0 = 0
    // score[1] = 0 + 0.5*0.5 + (-inf) = -inf
    CHECK(std::abs(out[0] - 0.0f) < 1e-6f);
    CHECK(out[1] == -INFINITY);
    std::cout << "PASSED\n";
}

void test_pool_indexer_key() {
    std::cout << "Test: pool key = RMSnorm(mean(members))... ";
    const int D = 4, K = 2;
    std::vector<float> raw = {
         1.0f,  0.0f,  0.0f,  0.0f,   // member 0
         3.0f,  0.0f,  0.0f,  0.0f,   // member 1
    };
    std::vector<float> weight = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> out(D, 0.0f);
    pool_indexer_key(raw.data(), weight.data(), 1e-6f, D, K, out.data());
    // mean = [2,0,0,0]; rms = sqrt(4/4 + eps) ~ 1; normed ~ [2,0,0,0]
    CHECK(std::abs(out[0] - 2.0f) < 1e-3f);
    CHECK(std::abs(out[1]) < 1e-6f);
    std::cout << "PASSED\n";
}

void test_qsa_select() {
    std::cout << "Test: QSA top-k pool selection + tail... ";
    const int T = 1, P = 4, K = 2, NK = 8;
    std::vector<float> scores = {
        // token 0: pool scores (pool 2 highest, pool 0 lowest)
        0.1f, 0.5f, 0.9f, 0.3f,
    };
    std::vector<float> tail = {
        // cells 6,7 are the incomplete tail
        0,0, 0,0, 0,0, 1.0f, 1.0f
    };
    std::vector<float> sel((size_t)T * NK, 12345.0f);
    const int n_top = 2;   // keep top 2 pools = pools 2 and 1
    int kept = qsa_select_topk(scores.data(), tail.data(), T, P, K, NK, n_top, sel.data());
    // pool 2 -> cells 4,5 ; pool 1 -> cells 2,3 ; tail -> cells 6,7
    CHECK(sel[2] == 0.0f && sel[3] == 0.0f);
    CHECK(sel[4] == 0.0f && sel[5] == 0.0f);
    CHECK(sel[6] == 0.0f && sel[7] == 0.0f);
    CHECK(sel[0] == -INFINITY && sel[1] == -INFINITY);  // pool 0 dropped
    CHECK(kept == 6);
    std::cout << "PASSED\n";
}

void test_gqa_attention_vs_naive() {
    std::cout << "Test: masked GQA attention == naive softmax... ";
    std::mt19937 rng(7);
    std::normal_distribution<float> d(0, 1);
    FSAConfig cfg;
    cfg.n_head_q = 4; cfg.n_head_kv = 2; cfg.head_dim = 8;  // small for hand check
    cfg.kq_scale = 0.5f;
    const int T = 3, NK = 5;
    std::vector<float> q((size_t)T * cfg.n_head_q * cfg.head_dim);
    std::vector<float> k((size_t)NK * cfg.n_head_kv * cfg.head_dim);
    std::vector<float> v((size_t)NK * cfg.n_head_kv * cfg.head_dim);
    for (auto& x : q) x = d(rng);
    for (auto& x : k) x = d(rng);
    for (auto& x : v) x = d(rng);
    // mask: keep cells 0..3, drop 4 (and make one row all-kept)
    std::vector<float> mask((size_t)T * NK, -INFINITY);
    for (int t = 0; t < T; ++t)
        for (int ik = 0; ik < 4; ++ik) mask[(size_t)t * NK + ik] = 0.0f;

    std::vector<float> out((size_t)T * cfg.n_head_q * cfg.head_dim, 0.0f);
    CHECK(gqa_sparse_attention(q.data(), k.data(), v.data(), mask.data(),
                               out.data(), T, NK, cfg));

    // naive: two-pass softmax over kept cells, head h -> kv head h/2
    const int rk2 = cfg.n_head_q / cfg.n_head_kv;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < cfg.n_head_q; ++h) {
            const int ik2 = h / rk2;
            std::vector<float> s;
            for (int ik = 0; ik < NK; ++ik) {
                if (mask[(size_t)t * NK + ik] == -INFINITY) continue;
                const float* kr = k.data() + ((size_t)ik * cfg.n_head_kv + ik2) * cfg.head_dim;
                const float* qr = q.data() + ((size_t)t * cfg.n_head_q + h) * cfg.head_dim;
                float dot = 0; for (int dd = 0; dd < cfg.head_dim; ++dd) dot += qr[dd] * kr[dd];
                s.push_back(dot * cfg.kq_scale);
            }
            float mx = *std::max_element(s.begin(), s.end());
            std::vector<float> p(s.size());
            float Z = 0;
            for (size_t i = 0; i < s.size(); ++i) { p[i] = std::exp(s[i] - mx); Z += p[i]; }
            std::vector<float> ref(cfg.head_dim, 0.0f);
            int idx = 0;
            for (int ik = 0; ik < NK; ++ik) {
                if (mask[(size_t)t * NK + ik] == -INFINITY) continue;
                const float* vr = v.data() + ((size_t)ik * cfg.n_head_kv + ik2) * cfg.head_dim;
                for (int dd = 0; dd < cfg.head_dim; ++dd)
                    ref[dd] += (p[idx] / Z) * vr[dd];
                ++idx;
            }
            for (int dd = 0; dd < cfg.head_dim; ++dd) {
                const float got = out[((size_t)t * cfg.n_head_q + h) * cfg.head_dim + dd];
                CHECK(std::abs(got - ref[dd]) < 1e-4f);
            }
        }
    }
    std::cout << "PASSED\n";
}

void test_gqa_head_mapping() {
    std::cout << "Test: GQA head mapping h -> h/(n_q/n_kv)... ";
    // 4 q heads, 2 kv heads: heads 0,1 share kv 0; heads 2,3 share kv 1.
    // v varies per (ik, h2) so the head->kv-head mapping is observable:
    //   v[(ik*n_kv + h2)*dim + d] = 10*ik + h2
    // q=k=0 -> all scores 0 -> uniform average over kept cells:
    //   heads with ik2=0 average (0+0, 10+0)/... = 5, heads with ik2=1 -> 6
    FSAConfig cfg;
    cfg.n_head_q = 4; cfg.n_head_kv = 2; cfg.head_dim = 4; cfg.kq_scale = 1.0f;
    const int T = 1, NK = 2;
    std::vector<float> q((size_t)T * 4 * 4, 0.0f);
    std::vector<float> k((size_t)NK * 2 * 4, 0.0f);
    std::vector<float> v((size_t)NK * 2 * 4, 0.0f);
    for (int ik = 0; ik < NK; ++ik)
        for (int h2 = 0; h2 < 2; ++h2)
            for (int dd = 0; dd < 4; ++dd)
                v[((size_t)ik * 2 + h2) * 4 + dd] = (float)(10 * ik + h2);
    std::vector<float> mask((size_t)T * NK, 0.0f);
    std::vector<float> out((size_t)T * 4 * 4, 0.0f);
    CHECK(gqa_sparse_attention(q.data(), k.data(), v.data(), mask.data(),
                               out.data(), T, NK, cfg));
    // all scores are 0 (q=k=0) -> uniform average of kept v rows.
    // ik2=0 heads see v in {0, 10} -> mean 5; ik2=1 heads see {1, 11} -> mean 6
    for (int h = 0; h < 4; ++h) {
        const float expect = (h / 2 == 0) ? 5.0f : 6.0f;
        for (int dd = 0; dd < 4; ++dd) {
            const float got = out[(size_t)h * 4 + dd];
            CHECK(std::abs(got - expect) < 1e-5f);
        }
    }
    std::cout << "PASSED\n";
}

void test_attention_gate() {
    std::cout << "Test: attention output gate (sigmoid)... ";
    std::vector<float> attn = {1.0f, 2.0f, -1.0f};
    std::vector<float> gate = {0.0f, 100.0f, -100.0f};
    attention_gate(attn.data(), gate.data(), 3);
    CHECK(std::abs(attn[0] - 0.5f) < 1e-6f);          // sigmoid(0)=0.5
    CHECK(std::abs(attn[1] - 2.0f) < 1e-4f);          // sigmoid(100)~1
    CHECK(std::abs(attn[2]) < 1e-6f);                 // sigmoid(-100)~0
    std::cout << "PASSED\n";
}

void test_guards() {
    std::cout << "Test: FSA input guards... ";
    // mismatched head grouping must be rejected (3/2=1, 1*2 != 3)
    FSAConfig bad;
    bad.n_head_q = 3; bad.n_head_kv = 2; bad.head_dim = 4;
    // small valid config; buffers sized exactly for it
    FSAConfig cfg;
    cfg.n_head_q = 4; cfg.n_head_kv = 2; cfg.head_dim = 4;
    const int T = 1, NK = 1;
    std::vector<float> q((size_t)T * 4 * 4, 0.0f);
    std::vector<float> kv((size_t)NK * 2 * 4, 0.0f);
    std::vector<float> mask((size_t)T * NK, 0.0f);
    std::vector<float> out((size_t)T * 4 * 4, 0.0f);
    CHECK(!gqa_sparse_attention(q.data(), kv.data(), kv.data(), mask.data(),
                                out.data(), T, NK, bad));
    CHECK(gqa_sparse_attention(q.data(), kv.data(), kv.data(), mask.data(),
                               out.data(), T, NK, cfg));
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== FSA / Lightning Indexer Unit Tests (M3.4) ===\n\n";
    try {
        test_lightning_indexer_scores();
        test_pool_indexer_key();
        test_qsa_select();
        test_gqa_attention_vs_naive();
        test_gqa_head_mapping();
        test_attention_gate();
        test_guards();
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED: " << e.what() << "\n\n";
        return 1;
    }
}