#include "kernels/attention/fsa_cpu.hpp"
#include <cstring>
#include <algorithm>
#include <numeric>

namespace neuralix::kernels {

void lightning_indexer_scores(const float* q_idx, const float* k_pool,
                              const float* w, const float* mask,
                              int n_tokens, int n_idx_head, int idx_dim,
                              int n_pool, float* out) {
    // ops.cpp:12869 transcription: per (token, pool): sum_h ReLU(q_h . k) * w_h + mask
    for (int t = 0; t < n_tokens; ++t) {
        const float* q_t = q_idx + (size_t)t * n_idx_head * idx_dim;
        const float* w_t = w + (size_t)t * n_idx_head;
        const float* m_t = mask + (size_t)t * n_pool;
        float* o_t = out + (size_t)t * n_pool;
        for (int ik = 0; ik < n_pool; ++ik) {
            const float* k_row = k_pool + (size_t)ik * idx_dim;
            float score = 0.0f;
            for (int h = 0; h < n_idx_head; ++h) {
                const float* q_row = q_t + (size_t)h * idx_dim;
                float qk = 0.0f;
                for (int d = 0; d < idx_dim; ++d) qk += q_row[d] * k_row[d];
                score += std::fmax(qk, 0.0f) * w_t[h];   // ReLU and weights (prescaled)
            }
            o_t[ik] = score + m_t[ik];                   // apply mask
        }
    }
}

void pool_indexer_key(const float* raw, const float* norm_weight, float eps,
                      int idx_dim, int kpool, float* out) {
    // build_qsa_sel: mean over member slices, then build_norm(LLM_NORM_RMS)
    std::vector<float> mean(idx_dim, 0.0f);
    for (int i = 0; i < kpool; ++i) {
        const float* row = raw + (size_t)i * idx_dim;
        for (int d = 0; d < idx_dim; ++d) mean[d] += row[d];
    }
    const float inv = 1.0f / (float)kpool;
    for (int d = 0; d < idx_dim; ++d) mean[d] *= inv;

    // RMS norm (rms_norm reference): x * rsqrt(mean(x^2) + eps) * weight
    float ss = 0.0f;
    for (int d = 0; d < idx_dim; ++d) ss += mean[d] * mean[d];
    const float rstd = 1.0f / std::sqrt(ss / (float)idx_dim + eps);
    for (int d = 0; d < idx_dim; ++d) {
        out[d] = mean[d] * rstd * (norm_weight ? norm_weight[d] : 1.0f);
    }
}

int qsa_select_topk(const float* scores, const float* tail, int n_tokens,
                    int n_pool, int kpool, int n_kv, int n_top_pool,
                    float* sel_out) {
    // per token: rank pools by score desc (stable: lower index wins ties),
    // keep the top n_top_pool pools' cells + tail-flagged cells; -inf elsewhere
    std::vector<int> order(n_pool);
    std::iota(order.begin(), order.end(), 0);
    int kept_total = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const float* s_t = scores + (size_t)t * n_pool;
        float* sel_t = sel_out + (size_t)t * n_kv;
        std::fill(sel_t, sel_t + n_kv, -INFINITY);

        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return s_t[a] > s_t[b]; });

        const int n_keep_pools = std::min(n_top_pool, n_pool);
        for (int r = 0; r < n_keep_pools; ++r) {
            const int pool = order[r];
            for (int c = 0; c < kpool; ++c) {
                const int cell = pool * kpool + c;
                if (cell < n_kv) sel_t[cell] = 0.0f;
            }
        }
        for (int cell = 0; cell < n_kv; ++cell) {
            if (tail && tail[cell] != 0.0f) sel_t[cell] = 0.0f;
        }
        kept_total += std::count_if(sel_t, sel_t + n_kv,
                                    [](float x) { return x == 0.0f; });
    }
    return kept_total;
}

bool gqa_sparse_attention(const float* q, const float* k, const float* v,
                          const float* mask, float* out,
                          int n_tokens, int n_kv, const FSAConfig& cfg) {
    const int rk2 = cfg.n_head_q / cfg.n_head_kv;   // q heads per kv head (ops.cpp ik2 = iq2/rk2)
    if (rk2 * cfg.n_head_kv != cfg.n_head_q) return false;
    if (cfg.head_dim <= 0 || cfg.kpool <= 0) return false;

    for (int t = 0; t < n_tokens; ++t) {
        const float* m_t = mask + (size_t)t * n_kv;
        for (int h = 0; h < cfg.n_head_q; ++h) {
            const float* q_row = q + ((size_t)t * cfg.n_head_q + h) * cfg.head_dim;
            const int ik2 = h / rk2;   // contiguous GQA grouping

            float S = 0.0f;             // sum of exp weights
            float M = -INFINITY;        // running max KQ value
            std::vector<float> VKQ(cfg.head_dim, 0.0f);   // FP32 accumulator

            for (int ik = 0; ik < n_kv; ++ik) {
                const float mv = m_t[ik];
                if (mv == -INFINITY) continue;            // masked cell: skip

                const float* k_row = k + ((size_t)ik * cfg.n_head_kv + ik2) * cfg.head_dim;
                float s = 0.0f;
                for (int d = 0; d < cfg.head_dim; ++d) s += q_row[d] * k_row[d];
                s *= cfg.kq_scale;

                if (cfg.logit_softcap != 0.0f) {
                    s = cfg.logit_softcap * std::tanh(s);
                }
                s += mv;                                  // apply mask

                const float* v_row = v + ((size_t)ik * cfg.n_head_kv + ik2) * cfg.head_dim;

                float ms = 1.0f, vs = 1.0f;
                if (s > M) {
                    const float Mold = M;
                    M = s;
                    ms = std::exp(Mold - M);              // rescale accumulator
                    for (int d = 0; d < cfg.head_dim; ++d) VKQ[d] *= ms;
                } else {
                    vs = std::exp(s - M);
                }
                for (int d = 0; d < cfg.head_dim; ++d) VKQ[d] += v_row[d] * vs;
                S = S * ms + vs;   // scale and increment sum with partial sum (ops.cpp:9239)
            }

            float* o_row = out + ((size_t)t * cfg.n_head_q + h) * cfg.head_dim;
            const float inv_S = (S > 0.0f) ? 1.0f / S : 0.0f;
            for (int d = 0; d < cfg.head_dim; ++d) o_row[d] = VKQ[d] * inv_S;
        }
    }
    return true;
}

void attention_gate(float* attn_out, const float* gate, int n) {
    // build_layer_attn:1085 cur = cur * sigmoid(gate)
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        attn_out[i] *= 1.0f / (1.0f + std::exp(-g));
    }
}

} // namespace neuralix::kernels