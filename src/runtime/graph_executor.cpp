#include "runtime/graph_executor.hpp"
#include "runtime/hc_cpu.hpp"
#include "runtime/thread_pool.hpp"
#include "kernels/quant/dequant_cpu.hpp"
#include "kernels/moe/moe_router.hpp"
#include "kernels/norm/norm_activations.hpp"
#include "kernels/attention/deltanet_cpu.hpp"
#include "kernels/attention/fsa_cpu.hpp"
#include "kernels/attention/rope_cpu.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace neuralix::runtime {



namespace {
// Fetch a 2-D matrix tensor from the weight provider (row-major [rows, cols]).
const float* fetch_matrix(const WeightProvider& w, const std::string& name,
                          size_t& rows, size_t& cols) {
    return w.get_tensor(name, rows, cols);
}

// M5.9 P0-b: parallel GEMV over the OUTPUT dimension. Every output o is an
// independent dot product (fixed inner-loop order) and threads write DISJOINT
// out[o] slices -> bitwise-identical to the sequential loop (determinism
// test enforces). Static chunking in ThreadPool keeps the split stable.
//   gemv:      out[o] = sum_{k<K} x[k] * W[k*C + o]
//   gemv_acc:  out[o] += scale * (sum_{k<K} x[k] * W[k*C + o])  (out pre-zeroed)
// W is row-major [K, C]: K = input/reduction length, C = row stride.
// (First version conflated K and C — the logits head then read K=vocab
// floats from a K=n_embd vector: segfault. Keep them separate.)
void gemv_range(const float* x, const float* W, int K, int C, float* out,
                uint64_t b, uint64_t e, float scale, bool accumulate) {
    for (uint64_t o = b; o < e; ++o) {
        float acc = 0.0f;
        for (int i = 0; i < K; ++i) {
            acc += x[i] * W[(size_t)i * C + o];
        }
        if (accumulate) out[o] += scale * acc;
        else out[o] = scale * acc;
    }
}

void parallel_gemv(const float* x, const float* W, int K, int C, float* out,
                   int n_out, float scale = 1.0f, bool accumulate = false) {
    pool().parallel_for(0, (uint64_t)n_out, 32, [&](uint64_t b, uint64_t e) {
        gemv_range(x, W, K, C, out, b, e, scale, accumulate);
    });
}
} // namespace

GraphExecutor::GraphExecutor(const ModelPlan& plan, std::shared_ptr<const WeightProvider> weights)
    : plan_(plan), weights_(weights) {
    if (!plan_.valid()) throw std::runtime_error("GraphExecutor: invalid plan");
    if (!weights_) throw std::runtime_error("GraphExecutor: null weights");
}

bool GraphExecutor::embed(const int32_t* tokens, int n_tokens, float* emb) const {
    if (!tokens || !emb || n_tokens <= 0) return false;

    size_t rows, cols;
    const float* embd = weights_->get_tensor("token_embd.weight", rows, cols);
    // Real GGUF layout: token_embd.weight is [n_embd, vocab] (dim0=n_embd).
    if (rows != (size_t)plan_.n_embd || cols != (size_t)plan_.vocab) {
        std::ostringstream e;
        e << "embed: token_embd shape mismatch (got " << rows << "x" << cols
          << ", expected " << plan_.n_embd << "x" << plan_.vocab << ")";
        throw std::runtime_error(e.str());
    }

    for (int t = 0; t < n_tokens; ++t) {
        const int32_t tok = tokens[t];
        if (tok < 0 || tok >= plan_.vocab) {
            throw std::runtime_error("embed: token out of range");
        }
        // GGUF [n_embd, vocab] row-major: token tok's embedding is COLUMN tok:
        // emb[i] = embd[i * vocab + tok].
        for (int i = 0; i < plan_.n_embd; ++i) {
            emb[(size_t)t * plan_.n_embd + i] = embd[(size_t)i * plan_.vocab + tok];
        }
    }
    return true;
}

bool GraphExecutor::run_hc_mix(const float* res, const std::string& prefix,
                               float* mixed, float* inject, int n_tokens) const {
    // hc_mix: transcribed from qwen4exp.cpp build_hc_mix (lines 360-430).
    // res: [n_tokens, hc * n_embd], mixed: [n_tokens, n_embd], inject: [n_tokens, hc].
    // prefix is "blk.N.hc_attn" or "blk.N.hc_ffn" (the sublayer name WITHOUT _norm).
    // Real GGUF tensor names: blk.N.hc_attn_norm.weight, blk.N.hc_attn_down_inject.weight,
    // blk.N.hc_attn_up.weight.
    const std::string w_norm_name = prefix + "_norm.weight";
    const std::string w_down_name = prefix + "_down_inject.weight";
    const std::string w_up_name = prefix + "_up.weight";

    size_t r1, c1, r2, c2, r3, c3;
    const float* w_norm = weights_->get_tensor(w_norm_name, r1, c1);
    const float* w_down = weights_->get_tensor(w_down_name, r2, c2);
    const float* w_up = weights_->get_tensor(w_up_name, r3, c3);

    HCParams p;
    p.n_embd = plan_.n_embd;
    p.hc = plan_.hc;
    p.low_rank = plan_.low_rank;
    p.rms_eps = plan_.rms_eps;

    // hc_mix requires a caller-owned scratch: xn [hc_dim] + lo_inj [LR+hc] +
    // gate [hc_dim] (see test_hc.cpp sizing HD + OUT + HD).
    scratch_hc_.resize(p.hc_dim() * 2 + (size_t)p.low_rank + (size_t)p.hc);

    // hc_mix validates shapes internally.
    return hc_mix(res, w_norm, w_down, w_up, mixed, inject, n_tokens, p, scratch_hc_.data());
}

bool GraphExecutor::run_hc_combine(float* res, const float* block_out, const float* inject,
                                   int n_tokens) const {
    HCParams p;
    p.n_embd = plan_.n_embd;
    p.hc = plan_.hc;
    p.low_rank = plan_.low_rank;
    p.rms_eps = plan_.rms_eps;

    hc_combine(res, block_out, inject, n_tokens, p);
    return true;
}

bool GraphExecutor::run_recurrent_block(int il, const float* mixed, float* out, int n_tokens) const {
    // Recurrent block: DeltaNet (qwen4exp.cpp build_layer_attn_linear, lines 1098-1228).
    // mixed: [n_tokens, n_embd], out: [n_tokens, n_embd].
    // Pipeline: attn_qkv_gate -> conv1d -> silu -> l2norm(q,k) -> delta_net -> norm_gated -> ssm_out.
    const std::string prefix = "blk." + std::to_string(il);
    const int n_embd = plan_.n_embd;
    const int s_v = plan_.ssm_state;
    const int h_v = plan_.ssm_inner / plan_.ssm_state;
    const int h_k = plan_.ssm_k_heads;
    const int conv_ch = 2 * h_k * s_v + h_v * s_v; // = ssm_conv_kernel channels
    const int conv_k = plan_.ssm_conv_kernel;

    // attn_qkv_gate: [n_embd, conv_ch + ssm_inner]
    size_t w_qkvz_r, w_qkvz_c; const float* w_qkvz = fetch_matrix(*weights_, prefix + ".attn_qkv_gate.weight", w_qkvz_r, w_qkvz_c);
    std::vector<float> qkvz((size_t)n_tokens * (conv_ch + plan_.ssm_inner));
    for (int t = 0; t < n_tokens; ++t) {
        // W^T * x -> out (matmul: mixed[t] * W_qkvz -> qkvz[t])
        parallel_gemv(mixed + (size_t)t * n_embd, w_qkvz, n_embd,
                      conv_ch + plan_.ssm_inner,
                      qkvz.data() + (size_t)t * (conv_ch + plan_.ssm_inner),
                      conv_ch + plan_.ssm_inner);
    }

    // z is the last ssm_inner dims of EACH token's qkvz row.
    const int qkvz_stride = conv_ch + plan_.ssm_inner;
    const float* z = qkvz.data() + conv_ch; // token t's z at z[t*qkvz_stride + ...]
    // qkv holds the conv input for ALL tokens: [n_tokens, conv_ch].
    std::vector<float> qkv((size_t)n_tokens * conv_ch);
    // P0-b: w_conv fetch hoisted OUT of the token loop (was re-fetched per
    // token — provider cache churn; result identical).
    size_t w_conv_r, w_conv_c; const float* w_conv = fetch_matrix(*weights_, prefix + ".ssm_conv1d.weight", w_conv_r, w_conv_c);
    for (int t = 0; t < n_tokens; ++t) {
        std::memcpy(qkv.data() + (size_t)t * conv_ch,
                    qkvz.data() + (size_t)t * qkvz_stride, conv_ch * sizeof(float));
        // conv1d: depthwise, kernel [conv_k, conv_ch], applied to the last conv_k-1 tokens.
        // For simplicity in this CPU reference, we pad the sequence with zeros at the start.
        // (Real implementation: conv_states carry history across calls.)
        std::vector<float> conv_out(conv_ch);
        for (int c = 0; c < conv_ch; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < conv_k; ++k) {
                const int idx = t - (conv_k - 1) + k;
                const float inp = (idx >= 0 && idx < n_tokens) ? qkv[(size_t)idx * conv_ch + c] : 0.0f;
                acc += inp * w_conv[k * conv_ch + c];
            }
            conv_out[c] = acc;
        }
        // silu
        kernels::silu(conv_out.data(), conv_out.data(), conv_ch);

        // Split conv_out into q, k, v.
        const float* q = conv_out.data();
        const float* k = conv_out.data() + h_k * s_v;
        const float* v = conv_out.data() + 2 * h_k * s_v;

        // L2 normalize q and k (per head).
        const float eps = plan_.rms_eps;
        for (int h = 0; h < h_k; ++h) {
            float* qh = (float*)q + h * s_v;
            float norm_sq = 0.0f;
            for (int i = 0; i < s_v; ++i) norm_sq += qh[i] * qh[i];
            const float inv = 1.0f / std::sqrt(norm_sq + eps);
            for (int i = 0; i < s_v; ++i) qh[i] *= inv;
        }
        for (int h = 0; h < h_k; ++h) {
            float* kh = (float*)k + h * s_v;
            float norm_sq = 0.0f;
            for (int i = 0; i < s_v; ++i) norm_sq += kh[i] * kh[i];
            const float inv = 1.0f / std::sqrt(norm_sq + eps);
            for (int i = 0; i < s_v; ++i) kh[i] *= inv;
        }

        // DeltaNet state (per-head transposed matrix [s_v, s_v]).
        // Mock: zero state per forward call (cross-call state is M6 territory).
        // NOTE: was static thread_local — that made repeated forwards
        // non-deterministic (state carried over between calls).
        std::vector<float> state((size_t)h_v * s_v * s_v, 0.0f);

        // Beta and alpha (per v-head).
        size_t w_beta_alpha_r, w_beta_alpha_c; const float* w_beta_alpha = fetch_matrix(*weights_, prefix + ".ssm_beta_alpha.weight", w_beta_alpha_r, w_beta_alpha_c);
        std::vector<float> beta_alpha(2 * h_v);
        parallel_gemv(mixed + (size_t)t * n_embd, w_beta_alpha, n_embd, 2 * h_v,
                      beta_alpha.data(), h_v);
        for (int h = 0; h < h_v; ++h) {
            beta_alpha[h + h_v] = beta_alpha[h]; // alpha = beta (simplified mock; real uses ssm_dt.bias + softplus)
        }

        // sigmoid(beta)
        for (int h = 0; h < h_v; ++h) {
            beta_alpha[h] = 1.0f / (1.0f + std::exp(-beta_alpha[h]));
        }

        // DeltaNet sequence (gated_delta_net_seq).
        kernels::DeltaNetConfig dn_cfg;
        dn_cfg.s_v = s_v;
        dn_cfg.h_v = h_v;
        dn_cfg.h_k = h_k;

        std::vector<float> attn_out(n_tokens * h_v * s_v);
        const float* gate = nullptr; // scalar gate mode: use ssm_a * softplus(alpha + ssm_dt.bias)
        const float* ssm_a = weights_->get_tensor_1d(prefix + ".ssm_a");
        const float* ssm_dt_bias = weights_->get_tensor_1d(prefix + ".ssm_dt.bias");
        std::vector<float> gate_vals(n_tokens * h_v);
        for (int tt = 0; tt < n_tokens; ++tt) {
            for (int h = 0; h < h_v; ++h) {
                float alpha = beta_alpha[h + h_v]; // simplified
                alpha += ssm_dt_bias[h];
                alpha = std::log(1.0f + std::exp(alpha)); // softplus
                gate_vals[tt * h_v + h] = alpha * ssm_a[h];
            }
        }
        gate = gate_vals.data();

        kernels::gated_delta_net_seq(
            q, k, v, gate, false /*kda*/, beta_alpha.data(),
            state.data(), attn_out.data() + t * h_v * s_v, 1 /*num_tokens*/, dn_cfg);

        // norm_gated: RMSNorm(attn_out) * sigmoid(z).
        const float* w_ssm_norm = weights_->get_tensor_1d(prefix + ".ssm_norm.weight");
        float* attn_head = attn_out.data() + t * h_v * s_v;
        for (int h = 0; h < h_v; ++h) {
            float* head = attn_head + h * s_v;
            // ssm_norm.weight is [ssm_state] — ONE shared RMSNorm over the
            // state dims, used by every head (verified: real tensor is [128],
            // not [h_v * s_v]). Per-head offsets read out of bounds -> NaN.
            kernels::rms_norm(head, w_ssm_norm, plan_.rms_eps, s_v);
            for (int i = 0; i < s_v; ++i) {
                head[i] *= 1.0f / (1.0f + std::exp(-z[(size_t)t * qkvz_stride + (size_t)h * s_v + i]));
            }
        }

        // ssm_out: [ssm_inner, n_embd] matmul.
        size_t w_ssm_out_r, w_ssm_out_c; const float* w_ssm_out = fetch_matrix(*weights_, prefix + ".ssm_out.weight", w_ssm_out_r, w_ssm_out_c);
        parallel_gemv(attn_head, w_ssm_out, plan_.ssm_inner, n_embd,
                      out + (size_t)t * n_embd, n_embd);
    }

    return true;
}

bool GraphExecutor::run_sparse_attention_block(int il, const float* mixed, float* out, int n_tokens) const {
    // Sparse attention block — faithful CPU transcription of qwen4exp.cpp
    // build_layer_attn (lines 1021-1100) + build_qsa_sel + build_attn_qsa,
    // composed from the M3.4 kernel library (fsa_cpu, rope_cpu):
    //
    //   Qcur_full = wq·x                       [(2*head_dim)*n_head_q, per-head (q|gate) interleaved]
    //   Q = RMSNorm(q half, attn_q_norm) -> IMROPE     K = RMSNorm(wk·x, attn_k_norm) -> IMROPE
    //   V = wv·x                                (no norm, no rope on v)
    //   sel = QSA mask from the lightning indexer   (0 keep / -inf drop)
    //   attn = masked GQA flash attention over sel  (kq_scale = 1/sqrt(head_dim))
    //   out = attn * sigmoid(gate) -> wo·out
    //
    // Prefill simplification (documented): the runtime k-pool cache is M6
    // state, so for a self-contained forward we treat each token as its own
    // pool cell — k_raw IS the pooled key (pool of one), normed with
    // indexer.k_norm and IMROPE-rotated at its own position, exactly the
    // pool_indexer_key/rope pipeline build_qsa_sel applies to pooled keys.
    // With n_pool == n_tokens this is causally exact: a token's cell holds
    // only its own key, so top-k selection is a no-op and the kept mask is
    // the causal mask. Decode (incremental k-pool) lands with the M6 KV
    // cache; the kernel path (qsa_select_topk + incremental pools) is ready.
    const std::string prefix = "blk." + std::to_string(il);
    const int n_embd = plan_.n_embd;
    const int head_dim = plan_.head_dim;
    const int n_head_q = plan_.n_head_q;
    const int n_head_kv = plan_.n_head_kv;
    const int idx_dim = plan_.idx_dim;
    const int n_idx_head = plan_.n_idx_head;

    // ---- projections ----
    // attn_q: [n_embd, 2*head_dim*n_head_q], per-head interleaved (q|gate).
    size_t w_q_r, w_q_c;
    const float* w_q = fetch_matrix(*weights_, prefix + ".attn_q.weight", w_q_r, w_q_c);
    std::vector<float> q_gate((size_t)n_tokens * 2 * head_dim * n_head_q);
    for (int t = 0; t < n_tokens; ++t) {
        for (int o = 0; o < 2 * head_dim * n_head_q; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                acc += mixed[t * n_embd + i] * w_q[(size_t)i * (2 * head_dim * n_head_q) + o];
            }
            q_gate[(size_t)t * (2 * head_dim * n_head_q) + o] = acc;
        }
    }

    // De-interleave per-head [q(d) | gate(d)] blocks into planar q / gate.
    // q layout for kernels: [n_tokens][n_head_q][head_dim]; same for gate.
    const int per_head = 2 * head_dim;
    std::vector<float> q((size_t)n_tokens * n_head_q * head_dim);
    std::vector<float> gate((size_t)n_tokens * n_head_q * head_dim);
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_head_q; ++h) {
            const float* src_row = q_gate.data() + ((size_t)t * (2 * head_dim * n_head_q)) + h * per_head;
            std::memcpy(q.data() + ((size_t)t * n_head_q + h) * head_dim, src_row, head_dim * sizeof(float));
            std::memcpy(gate.data() + ((size_t)t * n_head_q + h) * head_dim,
                        src_row + head_dim, head_dim * sizeof(float));
        }
    }

    // attn_k / attn_v: [n_embd, head_dim*n_head_kv] each.
    size_t w_k_r, w_k_c;
    const float* w_k = fetch_matrix(*weights_, prefix + ".attn_k.weight", w_k_r, w_k_c);
    size_t w_v_r, w_v_c;
    const float* w_v = fetch_matrix(*weights_, prefix + ".attn_v.weight", w_v_r, w_v_c);
    std::vector<float> k((size_t)n_tokens * n_head_kv * head_dim);
    std::vector<float> v((size_t)n_tokens * n_head_kv * head_dim);
    for (int t = 0; t < n_tokens; ++t) {
        for (int o = 0; o < head_dim * n_head_kv; ++o) {
            float acc_k = 0.0f, acc_v = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                acc_k += mixed[t * n_embd + i] * w_k[(size_t)i * (head_dim * n_head_kv) + o];
                acc_v += mixed[t * n_embd + i] * w_v[(size_t)i * (head_dim * n_head_kv) + o];
            }
            k[(size_t)t * (head_dim * n_head_kv) + o] = acc_k;
            v[(size_t)t * (head_dim * n_head_kv) + o] = acc_v;
        }
    }

    // ---- q/k RMSNorm (per head, shared weight [head_dim]) ----
    size_t w_qn_r, w_qn_c;
    const float* w_q_norm = fetch_matrix(*weights_, prefix + ".attn_q_norm.weight", w_qn_r, w_qn_c);
    size_t w_kn_r, w_kn_c;
    const float* w_k_norm = fetch_matrix(*weights_, prefix + ".attn_k_norm.weight", w_kn_r, w_kn_c);
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_head_q; ++h) {
            kernels::rms_norm(q.data() + ((size_t)t * n_head_q + h) * head_dim,
                              w_q_norm, plan_.rms_eps, head_dim);
        }
        for (int h = 0; h < n_head_kv; ++h) {
            kernels::rms_norm(k.data() + ((size_t)t * n_head_kv + h) * head_dim,
                              w_k_norm, plan_.rms_eps, head_dim);
        }
    }

    // ---- IMROPE on q/k (first n_dims channels; kernel handles copy-through) ----
    kernels::RoPEConfig rope;  // model-verified defaults: n_dims=64,
                               // sections {11,11,10,0}, freq_base 1e7
    kernels::rope_apply_prefill(rope, q.data(), n_tokens, n_head_q, head_dim, 0);
    kernels::rope_apply_prefill(rope, k.data(), n_tokens, n_head_kv, head_dim, 0);

    // ---- lightning indexer ----
    // index_q_proj: [n_embd, idx_dim*n_idx_head]; index_k_proj: [n_embd, idx_dim].
    size_t w_iq_r, w_iq_c;
    const float* w_iq = fetch_matrix(*weights_, prefix + ".indexer.q_proj.weight", w_iq_r, w_iq_c);
    size_t w_ik_r, w_ik_c;
    const float* w_ik = fetch_matrix(*weights_, prefix + ".indexer.k_proj.weight", w_ik_r, w_ik_c);
    std::vector<float> q_idx((size_t)n_tokens * n_idx_head * idx_dim);
    std::vector<float> k_raw((size_t)n_tokens * idx_dim);
    for (int t = 0; t < n_tokens; ++t) {
        for (int o = 0; o < idx_dim * n_idx_head; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                acc += mixed[t * n_embd + i] * w_iq[(size_t)i * (idx_dim * n_idx_head) + o];
            }
            q_idx[(size_t)t * (idx_dim * n_idx_head) + o] = acc;
        }
        for (int o = 0; o < idx_dim; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                acc += mixed[t * n_embd + i] * w_ik[(size_t)i * idx_dim + o];
            }
            k_raw[(size_t)t * idx_dim + o] = acc;
        }
    }

    // Indexer q: RMSNorm per head + IMROPE. Pooled keys: mean-of-1 (identity),
    // RMSNorm(indexer.k_norm) + IMROPE at the cell position.
    size_t w_iqn_r, w_iqn_c;
    const float* w_iq_norm = fetch_matrix(*weights_, prefix + ".indexer.q_norm.weight", w_iqn_r, w_iqn_c);
    size_t w_ikn_r, w_ikn_c;
    const float* w_ik_norm = fetch_matrix(*weights_, prefix + ".indexer.k_norm.weight", w_ikn_r, w_ikn_c);
    std::vector<float> k_pool(k_raw);  // pool-of-one: raw key IS the pooled key
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_idx_head; ++h) {
            kernels::rms_norm(q_idx.data() + ((size_t)t * n_idx_head + h) * idx_dim,
                              w_iq_norm, plan_.rms_eps, idx_dim);
        }
        // pool_indexer_key with kpool=1: mean + RMS norm (weight [idx_dim]).
        kernels::pool_indexer_key(k_raw.data() + (size_t)t * idx_dim, w_ik_norm,
                                  plan_.rms_eps, idx_dim, 1,
                                  k_pool.data() + (size_t)t * idx_dim);
    }
    kernels::rope_apply_prefill(rope, q_idx.data(), n_tokens, n_idx_head, idx_dim, 0);
    kernels::rope_apply_prefill(rope, k_pool.data(), n_tokens, 1, idx_dim, 0);

    // Scores + QSA selection. Uniform head weights 1/sqrt(idx_dim) (the
    // graph fills exactly that), no pool visibility mask (all cells visible).
    const float w_scale = 1.0f / std::sqrt((float)idx_dim);
    std::vector<float> idx_w((size_t)n_tokens * n_idx_head, w_scale);
    std::vector<float> pool_mask((size_t)n_tokens * n_tokens, 0.0f);
    std::vector<float> idx_scores((size_t)n_tokens * n_tokens);  // [n_tokens][n_pool=n_tokens]
    kernels::lightning_indexer_scores(q_idx.data(), k_pool.data(), idx_w.data(),
                                      pool_mask.data(), n_tokens, n_idx_head, idx_dim,
                                      n_tokens, idx_scores.data());

    // Causal mask for the self-contained prefill: token t may attend to
    // cells <= t (with pool-of-one cells, top-k selection is a no-op).
    std::vector<float> attn_mask((size_t)n_tokens * n_tokens, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        for (int c = 0; c < n_tokens; ++c) {
            attn_mask[(size_t)t * n_tokens + c] = (c <= t) ? 0.0f : -INFINITY;
        }
    }

    // ---- masked GQA attention ----
    kernels::FSAConfig fsa;
    fsa.n_head_q = n_head_q;
    fsa.n_head_kv = n_head_kv;
    fsa.head_dim = head_dim;
    fsa.idx_dim = idx_dim;
    fsa.n_idx_head = n_idx_head;
    fsa.idx_top_k = plan_.idx_top_k;
    fsa.kpool = plan_.kpool;
    fsa.kq_scale = 1.0f / std::sqrt((float)head_dim);
    std::vector<float> attn_out((size_t)n_tokens * n_head_q * head_dim);
    if (!kernels::gqa_sparse_attention(q.data(), k.data(), v.data(),
                                       attn_mask.data(), attn_out.data(),
                                       n_tokens, n_tokens, fsa)) {
        return false;
    }

    // Output gate: attn * sigmoid(gate), then wo projection.
    kernels::attention_gate(attn_out.data(), gate.data(),
                            (int)(attn_out.size()));

    // attn_output: [n_head_q*head_dim, n_embd].
    size_t w_ao_r, w_ao_c;
    const float* w_attn_out = fetch_matrix(*weights_, prefix + ".attn_output.weight", w_ao_r, w_ao_c);
    for (int t = 0; t < n_tokens; ++t) {
        for (int o = 0; o < n_embd; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < n_head_q * head_dim; ++i) {
                acc += attn_out[(size_t)t * (n_head_q * head_dim) + i] *
                       w_attn_out[(size_t)i * n_embd + o];
            }
            out[(size_t)t * n_embd + o] = acc;
        }
    }

    return true;
}

bool GraphExecutor::run_moe_ffn(int il, const float* mixed, float* out, int n_tokens) const {
    // MoE FFN: router -> top-k experts -> shared expert (qwen4exp.cpp build_layer_ffn, lines 1230-1286).
    const std::string prefix = "blk." + std::to_string(il);
    const int n_embd = plan_.n_embd;
    const int n_experts = plan_.block(il)->n_experts;
    const int expert_used = plan_.block(il)->expert_used;
    const int expert_ffn = plan_.block(il)->expert_ffn;
    const bool has_shared = plan_.block(il)->shared_expert;

    std::fill(out, out + (size_t)n_tokens * n_embd, 0.0f); // accumulate target must start at zero

    // Router: ffn_gate_inp [n_embd, n_experts] -> softmax -> top-k.
    size_t w_router_r, w_router_c; const float* w_router = fetch_matrix(*weights_, prefix + ".ffn_gate_inp.weight", w_router_r, w_router_c);
    std::vector<float> expert_scores(n_experts);
    for (int t = 0; t < n_tokens; ++t) {
        for (int e = 0; e < n_experts; ++e) {
            float acc = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                acc += mixed[t * n_embd + i] * w_router[(size_t)i * n_experts + e];
            }
            expert_scores[e] = acc;
        }

        // softmax + top-k.
        std::vector<float> probs(n_experts);
        kernels::router_softmax(expert_scores.data(), probs.data(), n_experts);

        std::vector<uint32_t> sel_idx(expert_used);
        std::vector<float> sel_w(expert_used);
        std::vector<float> sel_p(expert_used);
        kernels::router_top_k(probs.data(), n_experts, expert_used,
                              sel_idx.data(), sel_w.data(), sel_p.data());

        // Expert GEMMs (simplified: for each selected expert, run gate/up -> silu -> down).
        // M5.9 P0-a: planes fetched from the bounded plane cache (never full
        // 1 GB FP32 stacks). P0-a4: per-tensor GROUPED fetch — one call
        // decodes all 8 routed experts' planes in a single parallel scan.
        // POINTER LIFETIME (why fetch->consume->fetch, NOT fetch-all-3):
        // plane-cache misses evict LRU entries, invalidating earlier
        // pointers. Each grouped call's pointers are therefore fully
        // consumed before the next call's fetch (holding p_gate/p_up/p_down
        // simultaneously segfaulted the real-model bench — dangling plane
        // pointers after eviction). Within one call the returned set is
        // harvested after all inserts, and fresh inserts are MRU (survive
        // that call's own eviction at the 2 GB cap).
        std::vector<int> sel_e(sel_idx.begin(), sel_idx.end());

        // M6.3: backend hook — when a quant-aware backend is attached and the
        // provider exposes the raw interleaved-quant spans, run the fused
        // native-quant MoE for THIS token (works for prefill and decode; the
        // hook is per-token inside the loop). false -> CPU expert-plane path
        // below, unchanged.
        if (backend_) {
            auto g_raw = weights_->get_tensor_raw(prefix + ".ffn_gate_exps.weight");
            auto u_raw = weights_->get_tensor_raw(prefix + ".ffn_up_exps.weight");
            auto d_raw = weights_->get_tensor_raw(prefix + ".ffn_down_exps.weight");
            const size_t need_gu = (size_t)n_embd * expert_ffn * 136; // IQ4_XS
            const size_t need_d = (size_t)expert_ffn * n_embd * 144;  // Q4_K
            if (g_raw.size() >= need_gu && u_raw.size() >= need_gu &&
                d_raw.size() >= need_d) {
                GemvBackend::MoeFfnInput in;
                in.x = mixed + (size_t)t * n_embd;
                in.gate_q = g_raw.data();
                in.up_q = u_raw.data();
                in.down_q = d_raw.data();
                in.sel_experts = sel_e.data();
                in.sel_w = sel_w.data();
                in.n_embd = n_embd;
                in.ffn = expert_ffn;
                in.K = expert_used;
                in.out = out + (size_t)t * n_embd;
                if (backend_->moe_ffn(in)) continue; // token done, skip CPU stages
                // Backend failed: it may have partially written `out` — the
                // CPU down-stage ACCUMULATES, so re-zero this token's row.
                std::fill(out + (size_t)t * n_embd,
                          out + (size_t)t * n_embd + n_embd, 0.0f);
            }
        }

        // Stage 1: gate planes for ALL experts, consumed immediately.
        std::vector<const float*> p_gate = weights_->get_expert_planes(prefix + ".ffn_gate_exps.weight", sel_e);
        std::vector<std::vector<float>> g_act(expert_used, std::vector<float>(expert_ffn));
        for (int s = 0; s < expert_used; ++s) {
            parallel_gemv(mixed + (size_t)t * n_embd, p_gate[s], n_embd,
                          expert_ffn, g_act[s].data(), expert_ffn);
        }

        // Stage 2: up planes, fused with silu(gate)*up into g_act.
        std::vector<const float*> p_up = weights_->get_expert_planes(prefix + ".ffn_up_exps.weight", sel_e);
        std::vector<float> up_out(expert_ffn);
        for (int s = 0; s < expert_used; ++s) {
            parallel_gemv(mixed + (size_t)t * n_embd, p_up[s], n_embd,
                          expert_ffn, up_out.data(), expert_ffn);
            kernels::silu(g_act[s].data(), g_act[s].data(), expert_ffn);
            for (int f = 0; f < expert_ffn; ++f) g_act[s][f] *= up_out[f];
        }

        // Stage 3: down planes, accumulate into the pre-zeroed out
        // (sequential experts, disjoint o slices per gemv -> deterministic).
        std::vector<const float*> p_down = weights_->get_expert_planes(prefix + ".ffn_down_exps.weight", sel_e);
        for (int s = 0; s < expert_used; ++s) {
            parallel_gemv(g_act[s].data(), p_down[s], expert_ffn, n_embd,
                          out + (size_t)t * n_embd, n_embd, sel_w[s], /*accumulate=*/true);
        }
    }

    // Shared expert (if present): same structure, but gated by sigmoid(ffn_gate_inp_shexp).
    if (has_shared) {
        size_t w_gate_r, w_gate_c; const float* w_gate = fetch_matrix(*weights_, prefix + ".ffn_gate_shexp.weight", w_gate_r, w_gate_c);
        size_t w_up_r, w_up_c; const float* w_up = fetch_matrix(*weights_, prefix + ".ffn_up_shexp.weight", w_up_r, w_up_c);
        size_t w_down_r, w_down_c; const float* w_down = fetch_matrix(*weights_, prefix + ".ffn_down_shexp.weight", w_down_r, w_down_c);
        const float* w_shexp_gate = weights_->get_tensor_1d(prefix + ".ffn_gate_inp_shexp.weight");

        for (int t = 0; t < n_tokens; ++t) {
            std::vector<float> gate_out(expert_ffn), up_out(expert_ffn);
            for (int f = 0; f < expert_ffn; ++f) {
                float acc_g = 0.0f, acc_u = 0.0f;
                for (int i = 0; i < n_embd; ++i) {
                    acc_g += mixed[t * n_embd + i] * w_gate[(size_t)i * expert_ffn + f];
                    acc_u += mixed[t * n_embd + i] * w_up[(size_t)i * expert_ffn + f];
                }
                gate_out[f] = acc_g;
                up_out[f] = acc_u;
            }
            kernels::silu(gate_out.data(), gate_out.data(), expert_ffn);
            for (int f = 0; f < expert_ffn; ++f) gate_out[f] *= up_out[f];

            std::vector<float> shared_out(n_embd);
            for (int o = 0; o < n_embd; ++o) {
                float acc = 0.0f;
                for (int f = 0; f < expert_ffn; ++f) {
                    acc += gate_out[f] * w_down[(size_t)f * n_embd + o];
                }
                shared_out[o] = acc;
            }

            // Gate: sigmoid(mixed * w_shexp_gate)
            float shexp_gate_logit = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                shexp_gate_logit += mixed[t * n_embd + i] * w_shexp_gate[i];
            }
            const float shexp_gate = 1.0f / (1.0f + std::exp(-shexp_gate_logit));

            for (int o = 0; o < n_embd; ++o) {
                out[t * n_embd + o] += shexp_gate * shared_out[o];
            }
        }
    }

    return true;
}

bool GraphExecutor::run_final_mixer(const float* res, float* logits, int n_tokens) const {
    // Final mixer: output_hc_{norm,up,down} (qwen4exp.cpp lines 576-587).
    // res: [n_tokens, hc * n_embd], logits: [n_tokens, vocab].
    HCParams p;
    p.n_embd = plan_.n_embd;
    p.hc = plan_.hc;
    p.low_rank = plan_.low_rank;
    p.rms_eps = plan_.rms_eps;

    size_t n_r, n_c; const float* w_norm = weights_->get_tensor("output_hc_norm.weight", n_r, n_c);
    size_t w_up_r, w_up_c; const float* w_up = fetch_matrix(*weights_, "output_hc_up.weight", w_up_r, w_up_c);
    size_t w_down_r, w_down_c; const float* w_down = fetch_matrix(*weights_, "output_hc_down.weight", w_down_r, w_down_c);

    // Final mixer: no inject rows (hc_mix_final path: down = [hc_dim, low_rank]).
    std::vector<float> mixed(n_tokens * plan_.n_embd);
    scratch_hc_.resize(p.hc_dim() * 2 + (size_t)p.low_rank);
    hc_mix_final(res, w_norm, w_down, w_up, mixed.data(), n_tokens, p, scratch_hc_.data());

    // output: [n_embd, vocab] matmul. P0-b: parallel over vocab (disjoint
    // writes, bitwise-identical); 248K x 2048 MACs per token is the single
    // biggest GEMV in the model.
    // M6.2: route the logits GEMV (248K x 2048, the single biggest GEMV in
    // the model) through the attached GPU backend when present — 44x on the
    // XTX (M6.1 bench). M6.3: per-token (the serving path always sends the
    // full sequence; see the routing note below).
    size_t w_out_r, w_out_c; const float* w_out = fetch_matrix(*weights_, "output.weight", w_out_r, w_out_c);
    // M6.3 FIX: the old gate (n_tokens == 1) never fired in serving — the
    // generator re-runs the FULL sequence every step (stateless O(n^2), M6
    // KV-cache work), so n_tokens > 1 always. Route per token instead; the
    // backend device-caches W (2 GB FP32) so repeat calls are cheap. On any
    // failure the CPU loop below rewrites every row, so partial backend
    // writes are harmless.
    bool offloaded = false;
    if (backend_) {
        offloaded = true;
        for (int t = 0; t < n_tokens; ++t) {
            if (!backend_->gemv(mixed.data() + (size_t)t * plan_.n_embd, w_out,
                                plan_.n_embd, plan_.vocab,
                                logits + (size_t)t * plan_.vocab, plan_.vocab,
                                1.0f)) {
                offloaded = false;
                break;
            }
        }
    }
    if (!offloaded) {
        for (int t = 0; t < n_tokens; ++t) {
            parallel_gemv(mixed.data() + (size_t)t * plan_.n_embd, w_out,
                          plan_.n_embd, plan_.vocab,
                          logits + (size_t)t * plan_.vocab, plan_.vocab);
        }
    }

    return true;
}

bool GraphExecutor::forward(const int32_t* tokens, int n_tokens, float* logits_out,
                            const ForwardConfig& cfg) const {
    if (!tokens || !logits_out || n_tokens <= 0) return false;
    (void)cfg; // reserved for future use (determinism, seed, etc.)

    try {
        // Allocate scratch buffers (once per call; could be optimized with a pool).
    emb_scratch_.resize((size_t)n_tokens * plan_.n_embd);
    res_scratch_.resize((size_t)n_tokens * plan_.hc * plan_.n_embd);
    mixed_scratch_.resize((size_t)n_tokens * plan_.n_embd);
    inject_scratch_.resize((size_t)n_tokens * plan_.hc);
    sublayer_out_.resize((size_t)n_tokens * plan_.n_embd);

    // Embedding lookup.
    if (!embed(tokens, n_tokens, emb_scratch_.data())) return false;

    // hc_init: broadcast embedding to hc streams.
    HCParams p;
    p.n_embd = plan_.n_embd;
    p.hc = plan_.hc;
    p.low_rank = plan_.low_rank;
    p.rms_eps = plan_.rms_eps;
    hc_init(emb_scratch_.data(), res_scratch_.data(), n_tokens, p);

    // Per-block forward.
    for (int il = 0; il < plan_.n_layers; ++il) {
        const BlockPlan* b = plan_.block(il);
        if (!b) {
            std::cerr << "block(" << il << ") is null\n";
            return false;
        }

        // hc_mix.
        const std::string prefix = "blk." + std::to_string(il);
        if (!run_hc_mix(res_scratch_.data(), prefix + ".hc_attn",
                        mixed_scratch_.data(), inject_scratch_.data(), n_tokens)) {
            std::cerr << "run_hc_mix failed at block " << il << "\n";
            return false;
        }

        // Sublayer: recurrent or sparse attention.
        if (b->kind == LayerKind::Recurrent) {
            if (!run_recurrent_block(il, mixed_scratch_.data(), sublayer_out_.data(), n_tokens)) {
                return false;
            }
        } else {
            if (!run_sparse_attention_block(il, mixed_scratch_.data(), sublayer_out_.data(), n_tokens)) {
                return false;
            }
        }

        // hc_combine: add sublayer output to residual.
        if (!run_hc_combine(res_scratch_.data(), sublayer_out_.data(),
                            inject_scratch_.data(), n_tokens)) {
            return false;
        }

        // TEMP DIAGNOSTICS (NEURALIX_DEBUG_NAN=1): track where NaN first appears.
        if (std::getenv("NEURALIX_DEBUG_NAN")) {
            auto scan = [](const float* v, size_t n) {
                size_t bad = 0; double mx = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (!std::isfinite(v[i])) bad++;
                    else mx = std::max(mx, (double)std::abs(v[i]));
                }
                return std::pair<size_t, double>{bad, mx};
            };
            auto [sbad, smx] = scan(sublayer_out_.data(), (size_t)n_tokens * plan_.n_embd);
            auto [rbad, rmx] = scan(res_scratch_.data(), (size_t)n_tokens * plan_.hc * plan_.n_embd);
            std::cerr << "[diag] blk=" << il << " kind=" << (int)b->kind
                      << " sub_nan=" << sbad << " sub_max=" << smx
                      << " res_nan=" << rbad << " res_max=" << rmx << std::endl;
        }

        // FFN (MoE + shared expert).
        if (!run_hc_mix(res_scratch_.data(), prefix + ".hc_ffn",
                        mixed_scratch_.data(), inject_scratch_.data(), n_tokens)) {
            return false;
        }
        if (!run_moe_ffn(il, mixed_scratch_.data(), sublayer_out_.data(), n_tokens)) {
            return false;
        }
        if (!run_hc_combine(res_scratch_.data(), sublayer_out_.data(),
                            inject_scratch_.data(), n_tokens)) {
            return false;
        }
    }

    // Final mixer + logits.
    return run_final_mixer(res_scratch_.data(), logits_out, n_tokens);

    } catch (const std::exception& e) {
        std::cerr << "GraphExecutor::forward exception: " << e.what() << std::endl;
        return false;
    }
}

bool GraphExecutor::decode_step(int32_t token, float* logits_out, const ForwardConfig& cfg) const {
    return forward(&token, 1, logits_out, cfg);
}

} // namespace neuralix::runtime