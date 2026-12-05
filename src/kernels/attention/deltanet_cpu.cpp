#include "kernels/attention/deltanet_cpu.hpp"
#include <cmath>
#include <vector>

namespace neuralix::kernels {

// Transcribed from llama.cpp ggml/src/ggml-cpu/ops.cpp
// ggml_compute_forward_gated_delta_net_one_chunk (2026-12-05, ~/.unsloth tree).
// Operation order within each step mirrors the reference.
bool gated_delta_net_seq(const float* q, const float* k, const float* v,
                         const float* g, bool kda, const float* beta,
                         float* state, float* attn, int num_tokens,
                         const DeltaNetConfig& cfg) {
    if (!q || !k || !v || !g || !beta || !state || !attn) return false;
    if (num_tokens <= 0) return false;
    
    const int S_v = cfg.s_v;
    const int H_v = cfg.h_v;
    const int H_k = cfg.h_k;
    if (S_v <= 0 || H_v <= 0 || H_k <= 0 || H_v % H_k != 0) return false;
    
    const float scale = 1.0f / std::sqrt(static_cast<float>(S_v));  // as in ops.cpp
    std::vector<float> delta(S_v);  // scratch, reused (same trick as reference)
    
    for (int h = 0; h < H_v; ++h) {
        const int qk_head = h % H_k;   // GQA mapping, verbatim: iq1 = iv1 % neq1
        float* s_out = state + static_cast<size_t>(h) * S_v * S_v;
        // state is stored transposed: row j of s_out = column j of S
        
        for (int t = 0; t < num_tokens; ++t) {
            // token-major layouts: q/k [T,H_k,S], v [T,H_v,S], attn [T,H_v,S]
            const float* q_d = q + (static_cast<size_t>(t) * H_k + qk_head) * S_v;
            const float* k_d = k + (static_cast<size_t>(t) * H_k + qk_head) * S_v;
            const float* v_d = v + (static_cast<size_t>(t) * H_v + h) * S_v;
            const float beta_val = beta[static_cast<size_t>(t) * H_v + h];
            
            // 1) decay. Gated layouts:
            //    scalar : g[t*H_v + h]              (ne[0] == 1)
            //    kda    : g[(t*H_v + h)*S + i]      (ne[0] == S_v)
            if (kda) {
                const float* g_d = g + (static_cast<size_t>(t) * H_v + h) * S_v;
                for (int i = 0; i < S_v; ++i) delta[i] = std::exp(g_d[i]);
                for (int j = 0; j < S_v; ++j) {
                    float* row = s_out + static_cast<size_t>(j) * S_v;
                    for (int i = 0; i < S_v; ++i) row[i] *= delta[i];
                }
            } else {
                const float decay = std::exp(g[static_cast<size_t>(t) * H_v + h]);
                for (size_t e = 0; e < static_cast<size_t>(S_v) * S_v; ++e) {
                    s_out[e] *= decay;
                }
            }
            
            // 2) delta rule: delta[j] = (v[j] - dot(M_row_j, k)) * beta
            for (int j = 0; j < S_v; ++j) {
                const float* row = s_out + static_cast<size_t>(j) * S_v;
                float sum = 0.0f;
                for (int i = 0; i < S_v; ++i) sum += row[i] * k_d[i];
                delta[j] = (v_d[j] - sum) * beta_val;
            }
            
            // 3) rank-1 update: M_row_j += k * delta[j]
            for (int j = 0; j < S_v; ++j) {
                float* row = s_out + static_cast<size_t>(j) * S_v;
                for (int i = 0; i < S_v; ++i) row[i] += k_d[i] * delta[j];
            }
            
            // 4) readout: attn[j] = dot(M_row_j, q) * scale
            float* attn_out = attn + (static_cast<size_t>(t) * H_v + h) * S_v;
            for (int j = 0; j < S_v; ++j) {
                const float* row = s_out + static_cast<size_t>(j) * S_v;
                float sum = 0.0f;
                for (int i = 0; i < S_v; ++i) sum += row[i] * q_d[i];
                attn_out[j] = sum * scale;
            }
        }
    }
    return true;
}

} // namespace neuralix::kernels