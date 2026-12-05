#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>

namespace neuralix::kernels {

// RoPE — CPU reference, VERBATIM TRANSCRIPTION of llama.cpp
// ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_rope_flt + rope_yarn +
// ggml_mrope_cache_init / ggml_rope_cache_init (~/.unsloth tree, 2026-12-05).
//
// Qwen4-35B-A3B is LLM_ARCH_QWEN4EXP -> rope_type = IMROPE (interleaved M-RoPE,
// "apply interleaved mrope", qwen3vl family). Model metadata (VERIFIED from file):
//   rope.dimension_count = 64      -> n_dims (rotated pairs count*2)
//   rope.dimension_sections = [11, 11, 10, 0]   -> sections (t, h, w, e counts)
//   rope.freq_base = 1e7
//   attention.head_count = 16, head dim 256 (key_length=256)
// The head dim is 256 but only the FIRST n_dims=64 channels are rotated;
// the remaining 192 are copied through untouched (n_offs=0 for text layers).
//
// IMROPE sector->theta mapping (ops.cpp lines 6408-6419):
//   sector = (i0/2) % sect_dims, sect_dims = sum(sections) = 32
//   sector%3==1 && sector < 3*sections[1] -> theta_h
//   sector%3==2 && sector < 3*sections[2] -> theta_w
//   sector%3==0 && sector < 3*sections[0] -> theta_t
//   else -> theta_e
// Each theta stream advances by theta_scale = base^(-2/n_dims) per i0 step.
//
// Rotation (NEOX-style half-split, rotate_pairs with n_offset=n_dims/2):
//   dst[i0]        = x0*cos - x1*sin
//   dst[i0+n_dims/2] = x0*sin + x1*cos

struct RoPEConfig {
    int n_dims = 64;                          // rotated channels (even)
    int sections[4] = {11, 11, 10, 0};        // (t, h, w, e)
    float freq_base = 1.0e7f;
    bool imrope = true;                       // QWEN4EXP uses interleaved M-RoPE
    float freq_scale = 1.0f;                  // rope_scaling.factor absent -> 1
};

// Per-position (cos, sin) cache for one token, laid out [n_dims] interleaved
// (cos at i0, sin at i0+1 for i0 in {0,2,...,n_dims-2}) — same layout as the
// reference wdata cache. Transcription of ggml_rope_cache_init (normal) and
// ggml_mrope_cache_init (mrope/imrope) incl. theta_scale and rope_yarn.
// YaRN extension (ext_factor) is supported but defaults off (model has no
// yarn_* metadata -> ext_factor 0, mscale 1).
void rope_cache_init(const RoPEConfig& cfg,
                     int64_t pos_t, int64_t pos_h, int64_t pos_w, int64_t pos_e,
                     float ext_factor, float mscale,
                     std::vector<float>& cache /* size n_dims */);

// In-place or out-of-place RoPE on one token row of `n_heads` heads.
// x layout: [n_heads, head_dim] row-major; rotation applies to the first
// n_dims channels of each head (half-split pairing), rest copied through.
// out may alias x. Returns false on shape mismatch.
bool rope_apply_token(const RoPEConfig& cfg, float* x, float* out,
                      int n_heads, int head_dim,
                      int64_t pos_t, int64_t pos_h, int64_t pos_w, int64_t pos_e = 0);

// Full prefill sequence: rows [n_tokens, n_heads, head_dim], per-row
// positions start at pos_base and increase by 1 for all four streams
// (text-only decode path; multimodal positions are supplied by the runtime).
bool rope_apply_prefill(const RoPEConfig& cfg, float* x, int n_tokens,
                        int n_heads, int head_dim, int64_t pos_base = 0);

} // namespace neuralix::kernels