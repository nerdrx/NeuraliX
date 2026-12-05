#include "kernels/attention/rope_cpu.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>

namespace neuralix::kernels {

// ---- transcription of llama.cpp ggml-cpu/ops.cpp rope helpers ----

// rope_yarn_ramp (ops.cpp:6334)
static float rope_yarn_ramp_ref(const float low, const float high, const int i0) {
    const float y = (i0 / 2.0f - low) / std::fmax(0.001f, high - low);
    return 1.0f - std::fmin(1.0f, std::fmax(0.0f, y));
}

// rope_yarn (ops.cpp:6341), MSVC-free rewrites of MAX/MIN only
static void rope_yarn(float theta_extrap, float freq_scale,
                      const float corr_dims[2], int64_t i0,
                      float ext_factor, float mscale,
                      float* cos_theta, float* sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp_ref(corr_dims[0], corr_dims[1], (int)i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * std::logf(1.0f / freq_scale);
    }
    *cos_theta = std::cosf(theta) * mscale;
    *sin_theta = std::sinf(theta) * mscale;
}

// ggml_rope_yarn_corr_dims (ggml.c) — only used when ext_factor != 0
static void rope_yarn_corr_dims(const int n_dims, const int n_ctx_orig,
                                const float freq_base, const float beta_fast,
                                const float beta_slow, float dims[2]) {
    auto corr_dim = [](int n_dims_, int ctx, int n_rot, float base) {
        return (float)n_dims_ * std::logf((float)ctx / (n_rot * 2.0f * 3.14159265358979f))
               / (2.0f * std::logf(base));
    };
    float start = corr_dim(n_dims, n_ctx_orig, (int)beta_fast, freq_base);
    float end   = corr_dim(n_dims, n_ctx_orig, (int)beta_slow, freq_base);
    start = std::floor(start); end = std::ceil(end);   // truncate
    dims[0] = std::fmax(0.0f, start);
    dims[1] = std::fmin((float)n_dims - 1.0f, end);
}

void rope_cache_init(const RoPEConfig& cfg,
                     int64_t pos_t, int64_t pos_h, int64_t pos_w, int64_t pos_e,
                     float ext_factor, float mscale,
                     std::vector<float>& cache) {
    const int n_dims = cfg.n_dims;
    cache.assign(n_dims, 0.0f);
    
    const float theta_scale = std::powf(cfg.freq_base, -2.0f / n_dims);
    // Reference layout (ggml-cpu/ops.cpp wdata): cache is [ne0] floats with
    // cos at cache[i0] and sin at cache[i0 + 1] — i.e. 2 floats per pair for
    // n_dims/2 pairs. Sizing it n_dims is correct ONLY if n_dims counts floats
    // per pair; here n_dims=64 means 32 pairs -> 64 floats. OK as-is, but the
    // loop must step i0 by 2 over PAIR INDICES, not float indices, or it
    // overruns. Reference: `for (i0 = 0; i0 < ne0; i0 += 2)` with ne0 = full
    // head dim and cache sized ne0. We rotate only the first cfg.n_dims
    // channels, so the cache must be sized cfg.n_dims and stepped by 2.
    float corr_dims[2] = {0, 0};
    if (ext_factor != 0.0f) {
        // beta_fast/beta_slow come from yarn metadata; Qwen4 file has none,
        // so callers passing ext_factor != 0 must also accept these defaults
        // matching llama_model_defaults (32 / 1).
        rope_yarn_corr_dims(n_dims, 8192, cfg.freq_base, 32.0f, 1.0f, corr_dims);
    }
    
    const int sect_dims = cfg.sections[0] + cfg.sections[1] + cfg.sections[2] + cfg.sections[3];
    const int sec_w = cfg.sections[1] + cfg.sections[0];
    const int sec_e = cfg.sections[2] + sec_w;  // (e boundary; sect_dims covers it)
    (void)sec_e;
    
    float theta_t = (float)pos_t;
    float theta_h = (float)pos_h;
    float theta_w = (float)pos_w;
    float theta_e = (float)pos_e;
    
    for (int64_t i0 = 0; i0 < n_dims; i0 += 2) {
        int sector = (int)((i0 / 2) % sect_dims);
        
        float theta;
        if (cfg.imrope) {
            // ops.cpp 6408-6419 (interleaved, qwen3vl/qwen4exp)
            if (sector % 3 == 1 && sector < 3 * cfg.sections[1]) {
                theta = theta_h;
            } else if (sector % 3 == 2 && sector < 3 * cfg.sections[2]) {
                theta = theta_w;
            } else if (sector % 3 == 0 && sector < 3 * cfg.sections[0]) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        } else {
            // plain M-RoPE block mapping (ops.cpp 6421-6427)
            if (sector >= cfg.sections[0] && sector < sec_w) {
                theta = theta_h;
            } else if (sector >= sec_w && sector < sec_w + cfg.sections[2]) {
                theta = theta_w;
            } else if (sector >= sec_w + cfg.sections[2]) {
                theta = theta_e;
            } else {
                theta = theta_t;
            }
        }
        
        rope_yarn(theta, cfg.freq_scale, corr_dims, i0, ext_factor, mscale,
                  &cache[i0 + 0], &cache[i0 + 1]);
        
        theta_t *= theta_scale;
        theta_w *= theta_scale;
        theta_h *= theta_scale;
        theta_e *= theta_scale;
    }
}

bool rope_apply_token(const RoPEConfig& cfg, float* x, float* out,
                      int n_heads, int head_dim,
                      int64_t pos_t, int64_t pos_h, int64_t pos_w, int64_t pos_e) {
    if (!x || !out || n_heads <= 0 || head_dim <= 0) return false;
    if (cfg.n_dims <= 0 || cfg.n_dims % 2 != 0 || cfg.n_dims > head_dim) return false;
    
    
    std::vector<float> cache;
    rope_cache_init(cfg, pos_t, pos_h, pos_w, pos_e, 0.0f, 1.0f, cache);
    
    const int half = cfg.n_dims / 2;   // pair offset (NEOX half-split)
    for (int h = 0; h < n_heads; ++h) {
        float* row_out = out + (size_t)h * head_dim;
        float* row_x   = x   + (size_t)h * head_dim;
        // rotate_pairs (ops.cpp:6445): pair p = channels (p, p + n_dims/2),
        // p in [0, n_dims/2); cache holds (cos, sin) per pair at [2p], [2p+1].
        // Each channel is written exactly once (the reference reads src and
        // writes dst at ic and ic + n_offset — no double writes).
        for (int p = 0; p < half; ++p) {
            const float cos_t = cache[2 * p + 0];
            const float sin_t = cache[2 * p + 1];
            const float x0 = row_x[p];
            const float x1 = row_x[p + half];
            row_out[p]        = x0 * cos_t - x1 * sin_t;
            row_out[p + half] = x0 * sin_t + x1 * cos_t;
        }
        // passthrough: channels beyond the rotated region
        for (int i = cfg.n_dims; i < head_dim; ++i) {
            row_out[i] = row_x[i];
        }
    }
    return true;
}

bool rope_apply_prefill(const RoPEConfig& cfg, float* x, int n_tokens,
                        int n_heads, int head_dim, int64_t pos_base) {
    if (!x || n_tokens <= 0 || n_heads <= 0 || head_dim <= 0) return false;
    std::vector<float> out((size_t)n_tokens * n_heads * head_dim);
    for (int t = 0; t < n_tokens; ++t) {
        const float* src = x + (size_t)t * n_heads * head_dim;
        float* dst = out.data() + (size_t)t * n_heads * head_dim;
        const int64_t p = pos_base + t;
        if (!rope_apply_token(cfg, const_cast<float*>(src), dst, n_heads, head_dim, p, p, p, p)) {
            return false;
        }
    }
    std::memcpy(x, out.data(), out.size() * sizeof(float));
    return true;
}

} // namespace neuralix::kernels