#pragma once

#include <cstdint>
#include <vector>
#include <cmath>

namespace neuralix::kernels {

// Flash-Sparse-Attention (QSA) + lightning indexer — CPU reference.
// Transcribed from ~/.unsloth/llama.cpp (2026-12-05 tree):
//   - ggml_compute_forward_lightning_indexer  (ggml-cpu/ops.cpp:12804)
//   - build_qsa_sel / build_attn_qsa / build_attn_mha  (src/models/qwen4exp.cpp,
//     src/llama-graph.cpp:3373)
//   - online-softmax loop  (ggml-cpu/ops.cpp:9035 one-chunk flash-attn path)
//
// Qwen4-35B-A3B verified metadata: head_count=16, head_count_kv=2,
// key_length=value_length=256, indexer.head_count=4, indexer.key_length=128,
// indexer.top_k=2048, compress_ratios[k]=4 (sparse layers), no
// f_attention_scale / attn_soft_cap / alibi keys -> kq_scale=1/sqrt(256),
// softcap=0.
//
// Layer dataflow (build_layer_attn, qwen4exp.cpp:1021):
//   Qcur_full = wq·x            per head: [query(256) | gate(256)] interleaved
//   Q = RMSNorm(view q half) -> IMROPE ; K = RMSNorm(wk·x) -> IMROPE
//   V = wv·x
//   sel = QSA mask from indexer (0 kept / -inf dropped)
//   attn = GQA flash attention over selected cells (kq_scale = 1/16)
//   out  = attn * sigmoid(gate)          <- output gate, second half of wq
//   y    = wo·out
// This file covers: indexer scoring, pool key building, QSA top-k selection,
// masked GQA attention, and the output gate. Projections/RoPE/norms are the
// caller's job (other kernels).
//
// Layouts (row-major, documented per function; ggml's native stride order
// differs but the math is identical):

struct FSAConfig {
    int n_head_q   = 16;
    int n_head_kv  = 2;
    int head_dim   = 256;
    int idx_dim    = 128;
    int n_idx_head = 4;
    int idx_top_k  = 2048;
    int kpool      = 4;                      // compress_ratio of sparse layers
    float kq_scale = 1.0f / 16.0f;           // 1/sqrt(head_dim); no attn scale in file
    float logit_softcap = 0.0f;              // no attn_soft_cap in file
};

// Lightning indexer scoring — ops.cpp:12804 transcription:
//   score[t, ik] = sum_h ReLU(dot(q[t,h,:], k_pool[ik,:])) * w[t,h] + mask[t,ik]
// q_idx:   [n_tokens][n_idx_head][idx_dim]
// k_pool:  [n_pool][idx_dim]           pooled (mean+RMS-normed+roped) indexer keys
// w:       [n_tokens][n_idx_head]      head weights (uniform 1/sqrt(idx_dim) in graph)
// mask:    [n_tokens][n_pool]          pool visibility (0, or -inf for invisible)
// out:     [n_tokens][n_pool]
void lightning_indexer_scores(const float* q_idx, const float* k_pool,
                              const float* w, const float* mask,
                              int n_tokens, int n_idx_head, int idx_dim,
                              int n_pool, float* out);

// Pool key — build_qsa_sel: mean over the kpool member keys, then RMS norm
// (build_norm LLM_NORM_RMS). RoPE on the pooled key is applied by the caller
// (rope kernel) at the pool's first-member position.
// raw: [kpool][idx_dim]; norm_weight: [idx_dim]; out: [idx_dim]
void pool_indexer_key(const float* raw, const float* norm_weight, float eps,
                      int idx_dim, int kpool, float* out);

// QSA selection — build_qsa_sel semantics, deterministic:
// per query token, keep the cells of the top n_top_pool pools by score
// (ties -> lower pool index wins, matching a stable partial selection) plus
// every cell flagged as tail. Emits the flash-attn kq_mask convention:
//   sel[t, ik] = 0.0 kept, -inf dropped.
// scores:  [n_tokens][n_pool]
// tail:    [n_kv]  1.0 = tail cell (runtime supplies tail_idxs; reference
//                  callers mark the incomplete trailing block)
// sel_out: [n_tokens][n_kv]
// n_top_pool = min(n_pool, idx_top_k / kpool) is computed by the caller.
// Returns total kept cells per token (diagnostic).
int qsa_select_topk(const float* scores, const float* tail, int n_tokens,
                    int n_pool, int kpool, int n_kv, int n_top_pool,
                    float* sel_out);

// Masked GQA attention — ops.cpp:9035 online-softmax transcription:
//   s      = dot(q[t,h,:], k[ik,h/r,:]) * kq_scale
//   s     += softcap ? softcap*tanh(s) : 0        (softcap 0 for this model)
//   s     += mask[t,ik];  cells with mask == -inf are skipped
//   online max M, rescale ms=exp(Mold-M), vs=exp(s-M), accumulate V, S+=vs
//   out    = VKQ / S
// Head mapping: q head h uses kv head h / (n_head_q / n_head_kv) (ops.cpp
// `ik2 = iq2 / rk2`, contiguous GQA grouping).
// q:   [n_tokens][n_head_q][head_dim]
// k,v: [n_kv][n_head_kv][head_dim]
// mask:[n_tokens][n_kv]  (0 kept / -inf dropped; carries causality for prefill)
// out: [n_tokens][n_head_q][head_dim]
bool gqa_sparse_attention(const float* q, const float* k, const float* v,
                          const float* mask, float* out,
                          int n_tokens, int n_kv, const FSAConfig& cfg);

// Output gate — build_layer_attn:1085 `cur = cur * sigmoid(gate)`.
// attn_out and gate are both [n] (per-head-gated before wo); in-place on attn_out.
void attention_gate(float* attn_out, const float* gate, int n);

} // namespace neuralix::kernels