#pragma once

#include <cstddef>
#include <vector>

namespace neuralix::runtime {

// Hyper-Connections (DSW4-style multi-stream residual) — CPU reference,
// transcribed from ~/.unsloth/llama.cpp src/models/qwen4exp.cpp
// build_hc_mix (line 360) / build_hc_combine (line 430) / graph() hc_init.
//
// Qwen4-35B-A3B verified: hyper_connection.count = 4 (hc), low_rank = 256,
// n_embd = 2048 -> hc_dim = 8192. Tensor shapes:
//   hc_attn_norm.weight   [hc_dim]           grouped RMSNorm gamma, folded
//                                            to (1 + w) by the converter
//   hc_attn_down_inject   [hc_dim, low_rank + hc]   one matmul: down rows
//                                            then inject rows
//   hc_attn_up            [low_rank, hc_dim]
//
// Layouts here are token-major row-major:
//   res:  [n_tokens][hc][n_embd]     wide residual (hc streams)
//   mixed:[n_tokens][n_embd]         collapsed stream fed to the sublayer
//   inject:[n_tokens][hc]            per-stream scatter weights (pre-sigmoid)
//   block_out: [n_tokens][n_embd]    sublayer output

struct HCParams {
    int n_embd = 2048;
    int hc = 4;
    int low_rank = 256;
    float rms_eps = 1e-6f;
    size_t hc_dim() const { return (size_t)hc * n_embd; }
};

// hc_init: the wide residual starts as hc identical copies of the embedding
// (graph(): ggml_repeat_4d of inpL). emb [n_tokens][n_embd] -> res [n_tokens][hc][n_embd]
void hc_init(const float* emb, float* res, int n_tokens, const HCParams& p);

// hc_mix — transcription of build_hc_mix (fused w_down_inject path):
//   xn      = rms_norm_per_stream(res) * w_norm          grouped over one stream
//   xn2     = flatten [hc_dim]
//   lo_inj  = (W_di^T · xn2) / hc                        [low_rank + hc]
//   lo      = lo_inj[:low_rank]; inject = lo_inj[low_rank:]
//   lo      = silu(lo)
//   gate    = W_up^T · lo                                [hc_dim]
//   gated   = xn * sigmoid(gate)   (per stream, elementwise)
//   mixed   = mean over hc streams
// w_norm: [hc_dim] (gamma), w_down_inject: [hc_dim][low_rank+hc] row-major
// (in=hc_dim, out=low_rank+hc), w_up: [low_rank][hc_dim] row-major.
// mixed: [n_tokens][n_embd], inject: [n_tokens][hc]. scratch must hold
// hc_dim + (low_rank + hc) + hc_dim floats (xn | lo_inj | gate).
// inject must be non-null (fused mode always produces it).
bool hc_mix(const float* res, const float* w_norm, const float* w_down_inject,
            const float* w_up, float* mixed, float* inject,
            int n_tokens, const HCParams& p, float* scratch);

// hc_mix_final — FINAL-MIXER mode (graph(): build_hc_mix(..., nullptr, nullptr,
// -1) for the output_hc head): w_down is a PLAIN [hc_dim][low_rank] matrix
// (no inject rows), no inject output is produced, scratch only needs
// hc_dim + low_rank + hc_dim floats. Used for output_hc_{norm,down,up} —
// the final mixer IS the output norm (there is no separate output norm).
bool hc_mix_final(const float* res, const float* w_norm, const float* w_down,
                  const float* w_up, float* mixed,
                  int n_tokens, const HCParams& p, float* scratch);

// hc_combine — transcription of build_hc_combine:
//   w = 2 * sigmoid(inject)          (centred on 1: zero injection == plain add)
//   res[t][s][:] += block_out[t][:] * w[t][s]
// In-place on res.
void hc_combine(float* res, const float* block_out, const float* inject,
                int n_tokens, const HCParams& p);

// hc_stream_mean: mean over streams -> [n_tokens][n_embd]
// (graph(): hc_stream_mean for embeddings_layer_inp / MTP h_nextn taps)
void hc_stream_mean(const float* res, float* out, int n_tokens, const HCParams& p);

// Grouped RMSNorm helper: per-stream RMS over n_embd, scaled by gamma [hc][n_embd].
// x: [n_tokens][hc][n_embd] in, out: [n_tokens][hc_dim] flattened (same memory order).
void hc_grouped_rms_norm(const float* x, const float* gamma, float eps,
                         float* out, int n_tokens, const HCParams& p);

} // namespace neuralix::runtime