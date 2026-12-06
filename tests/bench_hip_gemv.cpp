
// M6.1: hip_gemv throughput bench vs CPU parallel_gemv twin.
// Same shapes the runtime actually uses; GPU timed with hipEvents.
#include "kernels/gpu/hip_gemv.hpp"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>
#include <atomic>
#include <cmath>
#include <algorithm>

// CPU twin: EXACT copy of runtime gemv_range semantics (mul+add form,
// disjoint output ranges, all cores) — this is what we're competing with.
static void cpu_gemv_range(const float* x, const float* W, int K, int C,
                           float* out, uint64_t b, uint64_t e) {
    for (uint64_t o = b; o < e; ++o) {
        float acc = 0.0f;
        for (int i = 0; i < K; ++i) acc += x[i] * W[(size_t)i * C + o];
        out[o] = acc;
    }
}
static void cpu_parallel(const float* x, const float* W, int K, int C,
                         float* out, int n_out) {
    unsigned T = std::thread::hardware_concurrency();
    std::vector<std::thread> ts;
    uint64_t per = ((uint64_t)n_out + T - 1) / T;
    for (unsigned t = 0; t < T; ++t) {
        ts.emplace_back([&, t] {
            uint64_t b = (uint64_t)t * per;
            uint64_t e = std::min(b + per, (uint64_t)n_out);
            if (b < e) cpu_gemv_range(x, W, K, C, out, b, e);
        });
    }
    for (auto& th : ts) th.join();
}

struct Case { const char* name; int K, C, n; };

int main() {
    const Case cases[] = {
        {"expert gate plane", 2048, 512, 512},
        {"expert down plane", 512, 2048, 2048},
        {"logits head",       2048, 262144, 262144},
    };
    std::mt19937 rng(7); std::normal_distribution<float> d(0, 1);
    for (const Case& c : cases) {
        std::vector<float> x(c.K), W((size_t)c.K * c.C), oc(c.n), og(c.n);
        for (auto& v : x) v = d(rng) * 0.03f;
        for (auto& v : W) v = d(rng) * 0.03f;
        float *dx, *dW, *do_;
        hipMalloc(&dx, (size_t)c.K * 4);
        hipMalloc(&dW, (size_t)c.K * c.C * 4);
        hipMalloc(&do_, (size_t)c.n * 4);
        hipMemcpy(dx, x.data(), (size_t)c.K * 4, hipMemcpyHostToDevice);
        hipMemcpy(dW, W.data(), (size_t)c.K * c.C * 4, hipMemcpyHostToDevice);

        const int ITERS = 20;
        // warmup
        neuralix::kernels::hip_gemv(dx, dW, c.K, c.C, do_, c.n, 1.0f);
        hipDeviceSynchronize();
        hipEvent_t e0, e1;
        hipEventCreate(&e0); hipEventCreate(&e1);
        hipEventRecord(e0);
        for (int i = 0; i < ITERS; ++i)
            neuralix::kernels::hip_gemv(dx, dW, c.K, c.C, do_, c.n, 1.0f);
        hipEventRecord(e1);
        hipEventSynchronize(e1);
        float ms_gpu = 0; hipEventElapsedTime(&ms_gpu, e0, e1);
        ms_gpu /= ITERS;

        // CPU: 3 reps, take best.
        double best = 1e18;
        for (int r = 0; r < 3; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            cpu_parallel(x.data(), W.data(), c.K, c.C, oc.data(), c.n);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            best = std::min(best, ms);
        }
        // correctness spot check: GPU (fmaf) vs CPU (mul+add) — report
        // max relative deviation; both are valid fp32 evaluations.
        hipMemcpy(og.data(), do_, (size_t)c.n * 4, hipMemcpyDeviceToHost);
        double maxrel = 0;
        for (int i = 0; i < c.n; ++i) {
            double denom = std::max(1e-12, std::fabs((double)oc[i]));
            maxrel = std::max(maxrel, std::fabs((double)og[i] - oc[i]) / denom);
        }
        std::printf("    (gpu-vs-cpu max rel dev: %.2e)\n", maxrel);
        const double gb = (double)c.K * c.C * 4 / 1e9;
        std::printf("%-20s K=%-5d C=%-7d | GPU %8.3f ms (%6.1f GB/s) | CPU %8.3f ms | speedup %5.1fx\n",
                    c.name, c.K, c.C, ms_gpu, gb / (ms_gpu / 1e3), best, best / ms_gpu);
        hipFree(dx); hipFree(dW); hipFree(do_);
    }
    return 0;
}
