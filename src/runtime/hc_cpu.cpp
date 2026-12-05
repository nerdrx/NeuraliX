#include "runtime/hc_cpu.hpp"
#include "kernels/norm/norm_activations.hpp"
#include <cmath>
#include <cstring>

namespace neuralix::runtime {

using kernels::rms_norm;
using kernels::silu;

void hc_init(const float* emb, float* res, int n_tokens, const HCParams& p) {
    // graph(): res_hc = repeat(embedding, hc) — hc identical copies
    const size_t stream = (size_t)p.n_embd;
    for (int t = 0; t < n_tokens; ++t) {
        const float* e = emb + (size_t)t * stream;
        for (int s = 0; s < p.hc; ++s) {
            std::memcpy(res + ((size_t)t * p.hc + s) * stream, e, stream * sizeof(float));
        }
    }
}

void hc_grouped_rms_norm(const float* x, const float* gamma, float eps,
                         float* out, int n_tokens, const HCParams& p) {
    // build_hc_mix: ggml_rms_norm over ONE stream (the ggml op reduces the
    // leading dims; here that is n_embd per stream), then * gamma [n_embd, hc]
    // broadcast per stream.
    const size_t stream = (size_t)p.n_embd;
    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < p.hc; ++s) {
            const float* src = x + ((size_t)t * p.hc + s) * stream;
            float* dst = out + ((size_t)t * p.hc + s) * stream;
            // rms_norm in-place semantics: normalize into dst, scale by gamma
            std::memcpy(dst, src, stream * sizeof(float));
            rms_norm(dst, nullptr, eps, stream);
            for (size_t d = 0; d < stream; ++d) {
                dst[d] *= gamma[(size_t)s * stream + d];
            }
        }
    }
}

namespace {

// Shared implementation. fused=true: w_di is [hc_dim][low_rank+hc] and the
// inject rows are emitted (hc_mix). fused=false: w is a plain
// [hc_dim][low_rank] w_down and no inject is produced (hc_mix_final).
bool hc_mix_impl(const float* res, const float* w_norm, const float* w_down,
                 const float* w_up, float* mixed, float* inject,
                 int n_tokens, const HCParams& p, float* scratch, bool fused) {
    const size_t D = (size_t)p.n_embd;
    const size_t HD = p.hc_dim();               // hc * n_embd
    const size_t LR = (size_t)p.low_rank;
    const size_t OUT = fused ? (LR + (size_t)p.hc) : LR;
    if (!res || !w_norm || !w_down || !w_up || !mixed || !scratch) return false;
    if (fused && !inject) return false;

    const float inv_hc = 1.0f / (float)p.hc;

    for (int t = 0; t < n_tokens; ++t) {
        const float* res_t = res + (size_t)t * p.hc * D;
        float* xn = scratch;                    // [hc_dim] grouped-normed, flattened
        hc_grouped_rms_norm(res_t, w_norm, p.rms_eps, xn, 1, p);

        // lo_inject = (W^T · xn) / hc — W row-major [hc_dim][OUT]
        float* lo_inj = scratch + HD;           // [OUT]
        for (size_t o = 0; o < OUT; ++o) {
            float acc = 0.0f;
            const float* wcol = w_down + o;          // stride OUT between rows
            for (size_t j = 0; j < HD; ++j) {
                acc += xn[j] * wcol[j * OUT];
            }
            lo_inj[o] = acc * inv_hc;            // scale the combined rows (1/hc)
        }
        float* lo = lo_inj;                      // [LR]
        if (fused) {
            float* inj = lo_inj + LR;            // [hc]
            std::memcpy(inject + (size_t)t * p.hc, inj, (size_t)p.hc * sizeof(float));
        }

        // silu on the low-rank path
        for (size_t r = 0; r < LR; ++r) lo[r] = lo[r] / (1.0f + std::exp(-lo[r]));

        // gate = W_up^T · lo — W_up row-major [LR][HD]
        float* gate = lo_inj + OUT;              // [HD] scratch tail
        for (size_t j = 0; j < HD; ++j) {
            float acc = 0.0f;
            for (size_t r = 0; r < LR; ++r) {
                acc += lo[r] * w_up[r * HD + j];
            }
            gate[j] = acc;
        }

        // gated = xn * sigmoid(gate) per stream; mixed = mean over streams
        float* mx = mixed + (size_t)t * D;
        std::memset(mx, 0, D * sizeof(float));
        for (int s = 0; s < p.hc; ++s) {
            const float* xn_s = xn + (size_t)s * D;
            const float* g_s = gate + (size_t)s * D;
            for (size_t d = 0; d < D; ++d) {
                const float sig = 1.0f / (1.0f + std::exp(-g_s[d]));
                mx[d] += xn_s[d] * sig;
            }
        }
        for (size_t d = 0; d < D; ++d) mx[d] *= inv_hc;
    }
    return true;
}

} // namespace

bool hc_mix(const float* res, const float* w_norm, const float* w_down_inject,
            const float* w_up, float* mixed, float* inject,
            int n_tokens, const HCParams& p, float* scratch) {
    return hc_mix_impl(res, w_norm, w_down_inject, w_up, mixed, inject,
                       n_tokens, p, scratch, /*fused=*/true);
}

bool hc_mix_final(const float* res, const float* w_norm, const float* w_down,
                  const float* w_up, float* mixed,
                  int n_tokens, const HCParams& p, float* scratch) {
    return hc_mix_impl(res, w_norm, w_down, w_up, mixed, nullptr,
                       n_tokens, p, scratch, /*fused=*/false);
}

void hc_combine(float* res, const float* block_out, const float* inject,
                int n_tokens, const HCParams& p) {
    // build_hc_combine: w = 2*sigmoid(inject); res += block_out (broadcast) * w
    const size_t D = (size_t)p.n_embd;
    for (int t = 0; t < n_tokens; ++t) {
        const float* bo = block_out + (size_t)t * D;
        const float* inj = inject + (size_t)t * p.hc;
        for (int s = 0; s < p.hc; ++s) {
            const float w = 2.0f / (1.0f + std::exp(-inj[s]));
            float* rs = res + ((size_t)t * p.hc + s) * D;
            for (size_t d = 0; d < D; ++d) rs[d] += bo[d] * w;
        }
    }
}

void hc_stream_mean(const float* res, float* out, int n_tokens, const HCParams& p) {
    const size_t D = (size_t)p.n_embd;
    const float inv_hc = 1.0f / (float)p.hc;
    for (int t = 0; t < n_tokens; ++t) {
        for (size_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int s = 0; s < p.hc; ++s) {
                acc += res[((size_t)t * p.hc + s) * D + d];
            }
            out[(size_t)t * D + d] = acc * inv_hc;
        }
    }
}

} // namespace neuralix::runtime