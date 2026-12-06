// M6.3: fused MoE expert FFN — device kernels over the NATIVE interleaved
// quantized 3-D expert tensors, zero FP32 materialization on host.
//
// LAYOUT FACT (verified empirically 2026-12-06 on the real 33 GB GGUF via
// /tmp/probe_layout): ffn_gate_exps.weight [n_embd=2048, ffn=512, E=256]
// IQ4_XS stores one 256-weight quantization block per (i,f) position
// covering ALL experts — E == QK_K == 256, so block index p = i*ffn + f and
// the 256 dequantized floats are expert weights 0..255 for that position.
// ffn_down_exps.weight [ffn, n_embd, E] Q4_K likewise: p = f*n_embd + o.
//
// Single-lane decoding (dev_decode_iq4_xs_lane / dev_decode_q4_k_lane in
// hip_dequant.hpp) reads ~10 bytes of a block instead of materializing 256
// floats — exactly what a routed-expert GEMV needs.
//
// MATH (transcription of GraphExecutor::run_moe_ffn, single token):
//   g[s][f] = sum_i x[i] * gate(i,f,e_s)
//   u[s][f] = sum_i x[i] * up(i,f,e_s)
//   h[s][f] = silu(g) * u
//   out[o] += w_s * sum_f h[s][f] * down(f,o,e_s)
//
// DETERMINISM: every kernel accumulates in fixed sequential order, no
// atomics — deterministic for a given launch config. NOT bitwise-equal to
// the CPU path (parallel_gemv splits reductions differently, and hipcc may
// contract mul+add into FMA); tests use a relative tolerance and compare
// against a CPU reference computed from the same quantized bytes.
#pragma once

#ifdef __HIPCC__

#include <cstdint>
#include "kernels/gpu/hip_dequant.hpp"

namespace neuralix {
namespace kernels {

// silu(x) = x * sigmoid(x), matching kernels::silu's float formula.
__device__ __forceinline__ float dev_silu(float v) {
    return v / (1.0f + __expf(-v));
}

// Kernel 1: gate+up GEMV -> h = silu(g)*u.
// Grid: (ceil(ffn/128), K). Thread computes one f for expert slot s.
//   x:          [n_embd] FP32 (the hc-mixed token vector)
//   gate_q/up_q: interleaved IQ4_XS blocks (136 B each), block p = i*ffn+f
//   sel_experts: [K] int expert ids (lane indices)
//   h:          [K][ffn] FP32 out
__global__ void moe_gate_up_kernel(const float* __restrict__ x,
                                   const uint8_t* __restrict__ gate_q,
                                   const uint8_t* __restrict__ up_q,
                                   const int* __restrict__ sel_experts,
                                   float* __restrict__ h,
                                   int n_embd, int ffn, int K) {
    const int s = blockIdx.y;
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= K || f >= ffn) return;
    const int e = sel_experts[s];

    float g = 0.0f, u = 0.0f;
    for (int i = 0; i < n_embd; ++i) {
        const float xi = x[i];
        if (xi == 0.0f) continue; // block decode would yield nothing useful
        const size_t p = (size_t)i * ffn + f; // block index for (i,f)
        const float gv = dev_decode_iq4_xs_lane(gate_q + p * 136, e);
        const float uv = dev_decode_iq4_xs_lane(up_q + p * 136, e);
        g += xi * gv;
        u += xi * uv;
    }
    h[(size_t)s * ffn + f] = dev_silu(g) * u;
}

// Kernel 2: down GEMV, weighted accumulation across experts.
// Grid: (ceil(n_embd/128)). Thread computes one output o.
//   h:        [K][ffn] FP32 (kernel-1 output)
//   down_q:   interleaved Q4_K blocks (144 B each), block p = f*n_embd+o
//   sel_w:    [K] FP32 router weights (renormalized top-k weights)
//   out:      [n_embd] FP32 (written, not accumulated — one launch = one
//             MoE FFN for one token; caller zeroes nothing)
__global__ void moe_down_kernel(const float* __restrict__ h,
                                const uint8_t* __restrict__ down_q,
                                const int* __restrict__ sel_experts,
                                const float* __restrict__ sel_w,
                                float* __restrict__ out,
                                int ffn, int n_embd, int K) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_embd) return;

    float acc = 0.0f;
    for (int s = 0; s < K; ++s) {
        const int e = sel_experts[s];
        const float w = sel_w[s];
        for (int f = 0; f < ffn; ++f) {
            const float hv = h[(size_t)s * ffn + f];
            if (hv == 0.0f) continue;
            const size_t p = (size_t)f * n_embd + o; // block index (f,o)
            const float dv = dev_decode_q4_k_lane(down_q + p * 144, e);
            acc += w * hv * dv;
        }
    }
    out[o] = acc;
}

// Host-callable entry (compiled in the hipcc TU; declared here, defined in
// the .cu-style companion below or inline for single-TU test builds).
inline void hip_moe_ffn(const float* x,
                        const uint8_t* gate_q, const uint8_t* up_q,
                        const uint8_t* down_q,
                        const int* sel_experts, const float* sel_w,
                        float* h_buf,   // [K*ffn] scratch (device)
                        float* out,     // [n_embd] (device)
                        int n_embd, int ffn, int K,
                        hipStream_t stream = 0) {
    const int t = 128;
    dim3 g1((ffn + t - 1) / t, K);
    moe_gate_up_kernel<<<g1, t, 0, stream>>>(x, gate_q, up_q, sel_experts,
                                             h_buf, n_embd, ffn, K);
    dim3 g2((n_embd + t - 1) / t);
    moe_down_kernel<<<g2, t, 0, stream>>>(h_buf, down_q, sel_experts, sel_w,
                                          out, ffn, n_embd, K);
}

} // namespace kernels
} // namespace neuralix

#endif // __HIPCC__