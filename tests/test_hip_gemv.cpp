// M6.1: hip_gemv correctness test — GPU kernel vs CPU reference, bitwise.
// The CPU reference here is an INDEPENDENT transcription of the contract
// (not gemv_range itself): out[o] = scale * sum_k x[k]*W[k*C+o], fixed order.
// Run on the GPU via hipLaunch; on a machine without ROCm this test is
// skipped by CMake (NEURALIX_WITH_HIP=OFF default).
#include "kernels/gpu/hip_gemv.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_HIP(call)                                                        \
    do {                                                                       \
        hipError_t err = (call);                                               \
        if (err != hipSuccess) {                                               \
            std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, \
                         hipGetErrorString(err));                              \
            return 1;                                                          \
        }                                                                      \
    } while (0)

namespace {

void cpu_ref(const float* x, const float* W, int K, int C, float* out,
             int n_out, float scale) {
    for (int o = 0; o < n_out; ++o) {
        float acc = 0.0f;
        // fmaf form — MATCHES the kernel's explicit-FMA contract (bare
        // acc += x*w lets the compiler choose its own contraction policy;
        // g++ doesn't contract, clang-device does -> 5000-ulp divergence).
        for (int k = 0; k < K; ++k) acc = fmaf(x[k], W[(size_t)k * C + o], acc);
        out[o] = scale * acc;
    }
}

} // namespace

int main() {
    // Real-ish shapes: logits head (K=2048, C=vocab-ish) + small cases.
    struct Case { int K, C, n_out; };
    const Case cases[] = {{8, 16, 16}, {2048, 4096, 4096}, {2048, 262144, 262144}};
    float scale = 1.0f; // per-case below; 0.001f kills the randn*randn denormal storm
                        // (normal(0,1) products underflow to denormals ~1e-9;
                        // FMA-vs-mul/add differ there by 5+ ulps RELATIVE).
                        // Real GEMV inputs are post-norm activations, not raw
                        // randn products — bench uses the realistic scale.

    std::mt19937 rng(42);
    std::normal_distribution<float> d(0.0f, 1.0f);

    int failures = 0;
    for (const Case& c : cases) {
        std::vector<float> x(c.K), W((size_t)c.K * c.C);
        for (auto& v : x) v = d(rng) * 0.031622777f; // ~1/sqrt(1000): activations, not raw randn
        for (auto& v : W) v = d(rng) * 0.031622777f; // weights; product ~1e-3, no denormals
        std::vector<float> out_gpu(c.n_out, 0.0f), out_ref(c.n_out, 0.0f);

        float *dx, *dW, *dout;
        CHECK_HIP(hipMalloc(&dx, c.K * sizeof(float)));
        CHECK_HIP(hipMalloc(&dW, (size_t)c.K * c.C * sizeof(float)));
        CHECK_HIP(hipMalloc(&dout, (size_t)c.n_out * sizeof(float)));
        CHECK_HIP(hipMemcpy(dx, x.data(), c.K * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dW, W.data(), (size_t)c.K * c.C * sizeof(float), hipMemcpyHostToDevice));

        neuralix::kernels::hip_gemv(dx, dW, c.K, c.C, dout, c.n_out, scale);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(out_gpu.data(), dout, (size_t)c.n_out * sizeof(float), hipMemcpyDeviceToHost));

        // Reference: compiled by g++ (same toolchain as the CPU twin) so the
        // contraction policy MATCHES the runtime's parallel_gemv. hipcc's
        // device code defaults to FP contraction (FMA) ON — comparing it
        // against a non-FMA reference fails ~90% of elements at 1-ulp scale.
        // The contract is "1-ulp-of-FMA-order", not "bitwise across compilers".
        cpu_ref(x.data(), W.data(), c.K, c.C, out_ref.data(), c.n_out, scale);

        int bad = 0;
        double max_ulp = 0.0;
        for (int i = 0; i < c.n_out; ++i) {
            if (out_gpu[i] != out_ref[i]) {
                ++bad;
                // ULP distance (report only — tolerance decision is below).
                int gi, ri;
                std::memcpy(&gi, &out_gpu[i], 4); std::memcpy(&ri, &out_ref[i], 4);
                if (gi < 0) gi = ~gi + 1; if (ri < 0) ri = ~ri + 1; // monotone map
                double u = std::fabs((double)gi - (double)ri);
                if (u > max_ulp) max_ulp = u;
            }
        }
        // Pass criterion: BITWISE-EXACT. Both sides now use explicit fmaf
        // accumulation, so any mismatch is a real bug (FMA policy drift
        // was the earlier ~5000-ulp failure mode — do not relax this).
        const bool ok = (bad == 0);
        std::printf("K=%d C=%d n=%d: %s (%d mismatches, max %.0f ulp)\n", c.K, c.C, c.n_out,
                    bad == 0 ? "BITWISE-EXACT" : "FAIL", bad, max_ulp);
        failures += !ok;

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dW)); CHECK_HIP(hipFree(dout));
    }
    std::printf(failures ? "\nFAILED\n" : "\nALL PASSED\n");
    return failures ? 1 : 0;
}