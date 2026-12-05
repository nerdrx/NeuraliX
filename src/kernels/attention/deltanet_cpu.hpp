#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace neuralix::kernels {

// Gated DeltaNet (recurrent linear attention) — CPU reference.
//
// VERBATIM TRANSCRIPTION of the llama.cpp CPU op
// ggml_compute_forward_gated_delta_net_one_chunk (ggml/src/ggml-cpu/ops.cpp,
// K=1 path of ggml_gated_delta_net_ext), verified against the local tree
// ~/.unsloth/llama.cpp on 2026-12-05. Real Qwen4 shapes (from file metadata):
//   state_size S_v = 128, v heads H_v = 32 (inner_size 4096),
//   q/k heads H_k = 16 (ssm.group_count) -> GQA: q/k head = v_head % H_k.
//
// State is stored TRANSPOSED: M[j*S_v + i] = S[i][j] (row j of M = column j
// of S, contiguous access — exactly as llama.cpp stores it).
//
// Per token t, per v-head h (kda = per-channel gate when g has S_v values,
// scalar gate when 1):
//   decay:   kda ? M[j][i] *= exp(g[i]) : M *= exp(g_scalar)
//   delta:   delta[j] = (v[j] - dot(M_row_j, k)) * beta
//   update:  M_row_j += k * delta[j]          (rank-1, delta rule)
//   readout: attn[j] = dot(M_row_j, q) * (1/sqrt(S_v))

struct DeltaNetConfig {
    int s_v = 128;   // state_size / value head dim (VERIFIED: qwen4exp.ssm.state_size)
    int h_v = 32;    // value heads            (VERIFIED: ssm.inner_size / state_size)
    int h_k = 16;    // q/k heads (GQA group)  (VERIFIED: ssm.group_count)
};

// Full sequence over T tokens, all H_v heads, GQA-mapped q/k.
// Buffers use explicit TOKEN-MAJOR layout (t slowest), all rows contiguous:
//   q     : [T, H_k, S]      k: [T, H_k, S]
//   v     : [T, H_v, S]
//   g     : scalar mode -> [T, H_v];  kda mode -> [T, H_v, S]
//   beta  : [T, H_v]  (sigmoid applied upstream by the model graph)
//   state : [H_v, S*S] in/out (carries running state across calls; each head
//           block is the transposed matrix, row j = column j of S)
//   attn  : [T, H_v, S] out
// Returns false on null buffers / bad config.
bool gated_delta_net_seq(const float* q, const float* k, const float* v,
                         const float* g, bool kda, const float* beta,
                         float* state, float* attn, int num_tokens,
                         const DeltaNetConfig& cfg = DeltaNetConfig{});

} // namespace neuralix::kernels