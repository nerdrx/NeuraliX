// M3.4 DeltaNet tests: property-based + independent brute-force cross-check.
// Recurrence transcribed from llama.cpp ggml-cpu ops.cpp (see deltanet_cpu.hpp).
#include "kernels/attention/deltanet_cpu.hpp"
#include <vector>
#include <cmath>
#include <random>
#include <numeric>
#include <iostream>
#include "test_common.hpp"

using namespace neuralix::kernels;

namespace {

// Small config for fast tests
constexpr DeltaNetConfig kSmall{8, 4, 2};   // S_v=8, H_v=4, H_k=2

void rand_vec(float* dst, int n, std::mt19937& rng) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (int i = 0; i < n; ++i) dst[i] = d(rng);
}

void normalize(float* v, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += (double)v[i] * v[i];
    const float inv = 1.0f / std::sqrt((float)s);
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

// Independent naive implementation using EXPLICIT S[i][j] indexing
// (the opposite convention of the kernel's transposed storage) — catches
// any transpose/indexing slip in the main implementation.
void brute_ref(const std::vector<float>& q, const std::vector<float>& k,
               const std::vector<float>& v, const std::vector<float>& g,
               bool kda, const std::vector<float>& beta,
               std::vector<float>& state,   // [Hv][S*S], S[i][j] at i*S+j
               std::vector<float>& attn,    // [T][Hv][S]
               int T, const DeltaNetConfig& cfg) {
    const int S = cfg.s_v, Hv = cfg.h_v, Hk = cfg.h_k;
    const float scale = 1.0f / std::sqrt((float)S);
    for (int h = 0; h < Hv; ++h) {
        const int qh = h % Hk;
        float* Smat = state.data() + (size_t)h * S * S;
        for (int t = 0; t < T; ++t) {
            const float* q_d = q.data() + ((size_t)t * Hk + qh) * S;
            const float* k_d = k.data() + ((size_t)t * Hk + qh) * S;
            const float* v_d = v.data() + ((size_t)t * Hv + h) * S;
            const float bt = beta[(size_t)t * Hv + h];
            if (kda) {
                for (int i = 0; i < S; ++i) {
                    const float e = std::exp(g[((size_t)t * Hv + h) * S + i]);
                    for (int j = 0; j < S; ++j) Smat[i * S + j] *= e;
                }
            } else {
                const float e = std::exp(g[(size_t)t * Hv + h]);
                for (size_t e2 = 0; e2 < (size_t)S * S; ++e2) Smat[e2] *= e;
            }
            // delta[j] = (v[j] - sum_i S[i][j] k[i]) * beta
            std::vector<float> dl(S);
            for (int j = 0; j < S; ++j) {
                float s = 0;
                for (int i = 0; i < S; ++i) s += Smat[i * S + j] * k_d[i];
                dl[j] = (v_d[j] - s) * bt;
            }
            // S[i][j] += k[i]*dl[j]
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < S; ++j) Smat[i * S + j] += k_d[i] * dl[j];
            // attn[j] = (sum_i S[i][j] q[i]) * scale
            float* ao = attn.data() + ((size_t)t * Hv + h) * S;
            for (int j = 0; j < S; ++j) {
                float s = 0;
                for (int i = 0; i < S; ++i) s += Smat[i * S + j] * q_d[i];
                ao[j] = s * scale;
            }
        }
    }
}

} // namespace

void test_write_read_back() {
    std::cout << "Test: DeltaNet write/read (beta=1, no decay)... ";
    // Write unit k -> v into zero state; reading with q=k must return v
    // (since S = k v^T and S^T k = v (k.k) = v for unit k).
    std::mt19937 rng(7);
    const int S = kSmall.s_v;
    // Buffers must span the full token-major layouts: q/k [T,H_k,S], v [T,H_v,S]
    std::vector<float> kv(2 * S);           // [H_k=2][S] — both q and k heads
    rand_vec(kv.data(), (int)kv.size(), rng);
    normalize(kv.data(), S);                // unit-norm per q/k head
    normalize(kv.data() + S, S);
    std::vector<float> v4(4 * S);           // [H_v=4][S]
    rand_vec(v4.data(), (int)v4.size(), rng);
    
    std::vector<float> state(kSmall.h_v * S * S, 0.0f);
    std::vector<float> attn(1 * kSmall.h_v * S);
    std::vector<float> g(1 * kSmall.h_v, 0.0f);        // exp(0)=1 decay
    std::vector<float> beta(1 * kSmall.h_v, 1.0f);
    
    // q == k for every head (read back with the write key)
    CHECK(gated_delta_net_seq(kv.data(), kv.data(), v4.data(), g.data(), false,
                              beta.data(), state.data(), attn.data(), 1, kSmall));
    // Readout is scaled by 1/sqrt(S_v) (as in the reference op), and k.k = 1:
    //   attn[j] = v[j] * (k.q) / sqrt(S) = v[j] / sqrt(S)
    const float scale = 1.0f / std::sqrt((float)S);
    for (int h = 0; h < kSmall.h_v; ++h) {
        for (int j = 0; j < S; ++j) {
            CHECK(std::abs(attn[h * S + j] - v4[h * S + j] * scale) < 1e-5f);
        }
    }
    std::cout << "PASSED\n";
}

void test_beta_zero_noop() {
    std::cout << "Test: DeltaNet beta=0 (no state change)... ";
    std::mt19937 rng(8);
    const int S = kSmall.s_v;
    const int T = 2;
    std::vector<float> q(T * kSmall.h_k * S), k(T * kSmall.h_k * S);
    std::vector<float> v(T * kSmall.h_v * S), g(T * kSmall.h_v), beta(T * kSmall.h_v, 0.0f);
    rand_vec(q.data(), (int)q.size(), rng); rand_vec(k.data(), (int)k.size(), rng);
    rand_vec(v.data(), (int)v.size(), rng); rand_vec(g.data(), (int)g.size(), rng);
    
    // Preload random state, run with beta=0: state must only decay by exp(g)
    std::vector<float> state0(kSmall.h_v * S * S);
    rand_vec(state0.data(), (int)state0.size(), rng);
    std::vector<float> state1 = state0;
    std::vector<float> attn(T * kSmall.h_v * S);
    
    CHECK(gated_delta_net_seq(q.data(), k.data(), v.data(), g.data(), false,
                              beta.data(), state1.data(), attn.data(), T, kSmall));
    // Recompute expected: apply decay per token in order
    std::vector<float> expect = state0;
    for (int t = 0; t < T; ++t) {
        const float d = std::exp(g[t * kSmall.h_v + 0]);   // head 0 gate
        for (size_t i = 0; i < (size_t)S * S; ++i) expect[i] *= d;
    }
    for (size_t i = 0; i < (size_t)S * S; ++i) {
        CHECK(std::abs(state1[i] - expect[i]) < 1e-4f);    // head 0 block
    }
    std::cout << "PASSED\n";
}

void test_kda_per_channel() {
    std::cout << "Test: DeltaNet KDA per-channel decay... ";
    std::mt19937 rng(9);
    const int S = kSmall.s_v;
    std::vector<float> kv(2 * kSmall.h_k * S), v4(2 * kSmall.h_v * S);   // full [T][H][S]
    rand_vec(kv.data(), (int)kv.size(), rng);
    rand_vec(v4.data(), (int)v4.size(), rng);
    std::vector<float> g(2 * kSmall.h_v * S), beta(2 * kSmall.h_v, 0.0f);
    // Token 0: no decay (g=0), beta=1 -> pure write kv -> v4
    // Token 1: beta=0 (no write), g kills odd channels -> decay-only step
    for (int h = 0; h < kSmall.h_v; ++h) {
        beta[0 * kSmall.h_v + h] = 1.0f;
        for (int i = 0; i < S; ++i) {
            g[1 * kSmall.h_v * S + h * S + i] = (i % 2 == 0) ? 0.0f : -100.0f;
        }
    }
    
    std::vector<float> state(kSmall.h_v * S * S, 0.0f);
    std::vector<float> attn(2 * kSmall.h_v * S);
    // Token 0: write kv -> v4 with NO decay (g=0), beta=1
    // Token 1: beta=0 (no write), decay kills odd channels (g=-100 there)
    CHECK(gated_delta_net_seq(kv.data(), kv.data(), v4.data(), g.data(), true,
                              beta.data(), state.data(), attn.data(), 2, kSmall));
    // After token 1's decay, odd-i columns of S must be ~0 (written content died)
    for (int h = 0; h < kSmall.h_v; ++h) {
        float* M = state.data() + (size_t)h * S * S;
        for (int i = 1; i < S; i += 2) {
            for (int j = 0; j < S; ++j) {
                CHECK(std::abs(M[(size_t)j * S + i]) < 1e-3f);  // killed channels
            }
        }
        // Token-1 readout must equal the decayed state's even-channel readout
        const float* q_d = kv.data() + (1 * kSmall.h_k + (h % kSmall.h_k)) * S;
        const float* attn1 = attn.data() + ((size_t)1 * kSmall.h_v + h) * S;
        for (int j = 0; j < S; ++j) {
            float s = 0;
            for (int i = 0; i < S; i += 2) s += M[(size_t)j * S + i] * q_d[i];
            CHECK(std::abs(attn1[j] - s / std::sqrt((float)S)) < 1e-4f);
        }
    }
    std::cout << "PASSED\n";
}

void test_gqa_sharing() {
    std::cout << "Test: DeltaNet GQA head mapping... ";
    // v-heads h and h+H_k share q/k head (h % H_k). With identical v/g/beta
    // inputs on shared q/k, their outputs and states must be identical.
    std::mt19937 rng(10);
    const int S = kSmall.s_v, T = 2;
    std::vector<float> q(T * kSmall.h_k * S), k(T * kSmall.h_k * S);
    std::vector<float> v(T * kSmall.h_v * S), g(T * kSmall.h_v), beta(T * kSmall.h_v);
    rand_vec(q.data(), (int)q.size(), rng); rand_vec(k.data(), (int)k.size(), rng);
    rand_vec(v.data(), (int)v.size(), rng); rand_vec(g.data(), (int)g.size(), rng);
    rand_vec(beta.data(), (int)beta.size(), rng);
    // Force v identical for heads 0 and 2 (share qk head 0), and 1 vs 3
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < S; ++i) {
            v[((size_t)t * kSmall.h_v + 2) * S + i] = v[((size_t)t * kSmall.h_v + 0) * S + i];
            v[((size_t)t * kSmall.h_v + 3) * S + i] = v[((size_t)t * kSmall.h_v + 1) * S + i];
        }
        g[(size_t)t * kSmall.h_v + 2] = g[(size_t)t * kSmall.h_v + 0];
        g[(size_t)t * kSmall.h_v + 3] = g[(size_t)t * kSmall.h_v + 1];
        beta[(size_t)t * kSmall.h_v + 2] = beta[(size_t)t * kSmall.h_v + 0];
        beta[(size_t)t * kSmall.h_v + 3] = beta[(size_t)t * kSmall.h_v + 1];
    }
    std::vector<float> state(kSmall.h_v * S * S, 0.0f), attn(T * kSmall.h_v * S);
    CHECK(gated_delta_net_seq(q.data(), k.data(), v.data(), g.data(), false,
                              beta.data(), state.data(), attn.data(), T, kSmall));
    for (int h = 0; h < kSmall.h_v; ++h) {
        const int peer = (h + kSmall.h_k) % kSmall.h_v;   // 0<->2, 1<->3
        for (size_t i = 0; i < (size_t)S * S; ++i)
            CHECK(state[(size_t)h * S * S + i] == state[(size_t)peer * S * S + i]);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < S; ++j)
                CHECK(attn[((size_t)t * kSmall.h_v + h) * S + j] ==
                      attn[((size_t)t * kSmall.h_v + peer) * S + j]);
    }
    std::cout << "PASSED\n";
}

void test_brute_force_crosscheck() {
    std::cout << "Test: DeltaNet vs independent brute force... ";
    std::mt19937 rng(11);
    const int S = kSmall.s_v, T = 3;
    std::vector<float> q(T * kSmall.h_k * S), k(T * kSmall.h_k * S);
    std::vector<float> v(T * kSmall.h_v * S), beta(T * kSmall.h_v);
    rand_vec(q.data(), (int)q.size(), rng); rand_vec(k.data(), (int)k.size(), rng);
    rand_vec(v.data(), (int)v.size(), rng);
    // beta must stay in (0,1): delta-rule eigenvalues are (1-beta); negative
    // beta amplifies the state and float-order differences exceed tolerance
    for (size_t i = 0; i < beta.size(); ++i) beta[i] = 0.05f + 0.9f * (float)(i % 97) / 97.0f;
    
    for (int mode = 0; mode < 2; ++mode) {
        const bool kda = mode == 1;
        std::vector<float> g(kda ? (size_t)T * kSmall.h_v * S : (size_t)T * kSmall.h_v);
        // gates: log-space negatives (decay) mixed with 0
        for (auto& x : g) x = ((std::rand() % 3) == 0) ? 0.0f : -std::abs((float)(std::rand() % 200)) / 100.0f;
        
        std::vector<float> st_a(kSmall.h_v * S * S, 0.0f), st_b = st_a;
        std::vector<float> at_a(T * kSmall.h_v * S), at_b(T * kSmall.h_v * S);
        
        CHECK(gated_delta_net_seq(q.data(), k.data(), v.data(), g.data(), kda,
                                  beta.data(), st_a.data(), at_a.data(), T, kSmall));
        brute_ref(q, k, v, g, kda, beta, st_b, at_b, T, kSmall);
        
        // Relative tolerance: both implementations are mathematically
        // identical but accumulate in different orders; the recurrence
        // amplifies tiny float differences over tokens.
        auto close = [](float a, float b) {
            return std::abs(a - b) <= 1e-3f * std::max(1.0f, std::abs(b));
        };
        // State comparison is TRANSPOSE-AWARE: kernel stores flat j*S+i = S[i][j]
        // (transposed), brute_ref stores flat i*S+j = S[i][j] (natural).
        for (int h = 0; h < kSmall.h_v; ++h) {
            for (int i = 0; i < kSmall.s_v; ++i) {
                for (int j = 0; j < kSmall.s_v; ++j) {
                    const float ka = st_a[(size_t)h*kSmall.s_v*kSmall.s_v + (size_t)j*kSmall.s_v + i];
                    const float kb = st_b[(size_t)h*kSmall.s_v*kSmall.s_v + (size_t)i*kSmall.s_v + j];
                    CHECK(close(ka, kb));
                }
            }
        }
        // attn buffers share layout — direct compare
        for (size_t i = 0; i < at_a.size(); ++i) CHECK(close(at_a[i], at_b[i]));
    }
    std::cout << "PASSED\n";
}

void test_real_shapes() {
    std::cout << "Test: DeltaNet real Qwen4 shapes (S=128,Hv=32,Hk=16)... ";
    std::mt19937 rng(12);
    const DeltaNetConfig cfg;  // real defaults: 128/32/16
    CHECK(cfg.s_v == 128 && cfg.h_v == 32 && cfg.h_k == 16);
    const int T = 4;
    std::vector<float> q(T * cfg.h_k * cfg.s_v), k(T * cfg.h_k * cfg.s_v);
    std::vector<float> v(T * cfg.h_v * cfg.s_v), g(T * cfg.h_v, -0.1f);
    std::vector<float> beta(T * cfg.h_v, 0.5f);
    rand_vec(q.data(), (int)q.size(), rng); rand_vec(k.data(), (int)k.size(), rng);
    rand_vec(v.data(), (int)v.size(), rng);
    std::vector<float> state(cfg.h_v * cfg.s_v * cfg.s_v, 0.0f);
    std::vector<float> attn(T * cfg.h_v * cfg.s_v);
    CHECK(gated_delta_net_seq(q.data(), k.data(), v.data(), g.data(), false,
                              beta.data(), state.data(), attn.data(), T, cfg));
    size_t finite = 0;
    for (float x : attn) if (std::isfinite(x)) finite++;
    CHECK(finite == attn.size());
    // State carrying across calls: second call continues from st
    std::vector<float> attn2(T * cfg.h_v * cfg.s_v);
    CHECK(gated_delta_net_seq(q.data(), k.data(), v.data(), g.data(), false,
                              beta.data(), state.data(), attn2.data(), T, cfg));
    bool differs = false;
    for (size_t i = 0; i < attn.size(); ++i) if (attn[i] != attn2[i]) { differs = true; break; }
    CHECK(differs);  // state must have evolved, not reset
    std::cout << "PASSED\n";
}

void test_null_guards() {
    std::cout << "Test: DeltaNet input guards... ";
    std::vector<float> buf(64, 0.0f);
    DeltaNetConfig cfg;
    CHECK(!gated_delta_net_seq(nullptr, buf.data(), buf.data(), buf.data(), false,
                               buf.data(), buf.data(), buf.data(), 1, cfg));
    CHECK(!gated_delta_net_seq(buf.data(), buf.data(), buf.data(), buf.data(), false,
                               buf.data(), buf.data(), buf.data(), 0, cfg));
    DeltaNetConfig bad{8, 3, 2};  // H_v % H_k != 0
    CHECK(!gated_delta_net_seq(buf.data(), buf.data(), buf.data(), buf.data(), false,
                               buf.data(), buf.data(), buf.data(), 1, bad));
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== DeltaNet Unit Tests (M3.4) ===\n\n";
    try {
        test_write_read_back();
        test_beta_zero_noop();
        test_kda_per_channel();
        test_gqa_sharing();
        test_brute_force_crosscheck();
        test_real_shapes();
        test_null_guards();
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED: " << e.what() << "\n\n";
        return 1;
    }
}