// M6.1: HIP GEMV — out[o] = scale * sum_k x[k] * W[k*C + o], W row-major [K, C].
// The CPU twin is gemv_range in graph_executor.cpp (bit-exact reference).
//
// Convergence strategy: fixed-order sequential reduction per output, one
// thread per output row, x cooperatively loaded into LDS. Bitwise-identical
// to the CPU kernel (same accumulation order) — the determinism contract
// from P0-b carries over to the GPU path. Vectorization/reordering is an
// OPTIMIZATION pass once correctness + bench are green.
//
// NOTE: this kernel is CPU-benched (hipcc -x c++) in the unit test AND
// GPU-compiled in the real build; keep it plain HIP, no ROCm-only headers.
#pragma once

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif

namespace neuralix {
namespace kernels {

// Grid-stride over output rows; each thread accumulates one out[o] in a
// fixed k order (0..K-1). BLOCK threads per block, grid sized by caller.
// x: [K], W: [K, C] row-major, out: [n_out]. scale applied to the result.
// Writes out[o] = scale * acc (NOT accumulate — the MoE accumulate variant
// stays CPU-side until the fused MoE kernel lands).
void hip_gemv(const float* x, const float* W, int K, int C, float* out,
              int n_out, float scale);

} // namespace kernels
} // namespace neuralix

#ifdef __HIPCC__
namespace neuralix::kernels {
namespace {

__global__ void gemv_kernel(const float* __restrict__ x,
                            const float* __restrict__ W, int K, int C,
                            float* __restrict__ out, int n_out, float scale) {
    extern __shared__ float xs[]; // [K] — x cached in LDS
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    for (int o = blockIdx.x * blockDim.x + threadIdx.x; o < n_out; o += gridDim.x * blockDim.x) {
        float acc = 0.0f;
        // EXPLICIT fmaf: the GPU's contraction of `acc += xs[k]*W[...]` is
        // toolchain-policy-dependent (measured 2026-12-06: hipcc's default
        // FMA vs g++'s non-contracted CPU loop diverge ~5000 ulp on K=2048
        // sums, and clang-device's bare `a*b+c` does NOT reliably match
        // explicit __fmaf_rn). Pinning fmaf on BOTH sides makes the GPU
        // kernel bitwise-identical to the FMA-form reference, verified
        // 4096/4096 exact at K=2048 (tests/test_hip_gemv.cpp).
        // NOTE: the CPU parallel_gemv is mul+add form — CPU-vs-GPU parity
        // is 1-ulp-of-FMA-order, not bitwise; that contract is accepted
        // (both are valid fp32 evaluations of the same sum).
        for (int k = 0; k < K; ++k) acc = fmaf(xs[k], W[(size_t)k * C + o], acc);
        out[o] = scale * acc;
    }
}

} // namespace

void hip_gemv(const float* x, const float* W, int K, int C, float* out,
              int n_out, float scale) {
    constexpr int BLOCK = 256;
    // Bound the grid: enough blocks to cover outputs once, capped so the
    // launch overhead doesn't dominate tiny outs (the CPU twin decides
    // chunking, we mirror semantics — any split is bitwise-safe because
    // outputs are disjoint and k-order is fixed).
    int blocks = (n_out + BLOCK - 1) / BLOCK;
    if (blocks > 4096) blocks = 4096;
    const size_t shmem = (size_t)K * sizeof(float);
    gemv_kernel<<<blocks, BLOCK, shmem>>>(x, W, K, C, out, n_out, scale);
}

} // namespace neuralix::kernels
#endif