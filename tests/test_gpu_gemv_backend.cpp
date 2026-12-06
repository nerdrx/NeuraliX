// M6.2: HipGemvBackend integration test — exercises the executor's
// GemvBackend contract end-to-end:
//   - correctness: device path == host fmaf reference (BITWISE) and
//     within fp32 noise of the mul+add CPU twin (reported, not gating)
//   - device-weight caching: 2nd call = hit (no re-upload), verified via
//     cache counters AND by timing
//   - LRU cap: tiny cap forces eviction without crashing
//   - contract guards: null pointers / bad shapes return false
// Built with hipcc (shared card: keep allocations small; ~20 MB peak here).
#include "runtime/hip_gemv_backend.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace neuralix::runtime;

namespace {

void cpu_fma_ref(const float* x, const float* W, int K, int C, float* out,
                 int n_out, float scale) {
    for (int o = 0; o < n_out; ++o) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc = fmaf(x[k], W[(size_t)k * C + o], acc);
        out[o] = scale * acc;
    }
}

void cpu_muladd(const float* x, const float* W, int K, int C, float* out,
                int n_out, float scale) {
    for (int o = 0; o < n_out; ++o) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += x[k] * W[(size_t)k * C + o];
        out[o] = scale * acc;
    }
}

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("  %-52s %s\n", what, ok ? "ok" : "FAIL");
    std::fflush(stdout);
    if (!ok) ++fails;
}

struct Case { const char* name; int K, C, n; };

void run_case(HipGemvBackend& be, const Case& c, std::mt19937& rng) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> x(c.K), W((size_t)c.K * c.C);
    for (auto& v : x) v = d(rng) * 0.031622777f;
    for (auto& v : W) v = d(rng) * 0.031622777f;
    std::vector<float> out(c.n, 0.0f), ref(c.n), twin(c.n);

    check(be.gemv(x.data(), W.data(), c.K, c.C, out.data(), c.n, 1.0f),
          "gemv returns true");

    cpu_fma_ref(x.data(), W.data(), c.K, c.C, ref.data(), c.n, 1.0f);
    bool bitwise = true;
    for (int i = 0; i < c.n; ++i) if (out[i] != ref[i]) { bitwise = false; break; }
    char buf[128];
    std::snprintf(buf, sizeof buf, "%s: bitwise == fmaf reference", c.name);
    check(bitwise, buf);

    cpu_muladd(x.data(), W.data(), c.K, c.C, twin.data(), c.n, 1.0f);
    // Mixed abs+rel tolerance (np.isclose-style): pure-relative explodes on
    // near-zero outputs (catastrophic cancellation of the dot product);
    // pure-absolute is meaningless at scale. rtol=atol=1e-3 covers FMA-order
    // noise for K<=2048 at realistic magnitudes.
    double worst = 0;
    for (int i = 0; i < c.n; ++i) {
        double diff = std::fabs((double)out[i] - twin[i]);
        double tol = 1e-3 + 1e-3 * std::fabs((double)twin[i]);
        worst = std::max(worst, diff / tol);
    }
    std::snprintf(buf, sizeof buf, "%s: vs mul+add twin worst dev/tol %.2f (<1)",
                  c.name, worst);
    check(worst < 1.0, buf);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== HipGemvBackend integration test ===\n");
    std::mt19937 rng(11);

    { // production-ish expert shapes + a trimmed head (VRAM-tight host:
        // llama-server owns ~25.3/25.7 GB — keep peak transient < 150 MB)
        HipGemvBackend be;
        run_case(be, {"expert gate plane", 2048, 512, 512}, rng);
        run_case(be, {"expert down plane", 512, 2048, 2048}, rng);
        run_case(be, {"trimmed head (Kx16k)", 2048, 16384, 16384}, rng); // 128 MB
    }

    { // cache behavior: hit path + no re-upload
        HipGemvBackend be(64ull << 20); // 64 MB cap
        const int K = 2048, C = 4096, n = 4096; // 32 MB weights
        std::normal_distribution<float> d(0, 1);
        std::vector<float> x(K), W((size_t)K * C), out(n);
        for (auto& v : x) v = d(rng) * 0.03f;
        for (auto& v : W) v = d(rng) * 0.03f;

        be.gemv(x.data(), W.data(), K, C, out.data(), n, 1.0f);
        check(be.cache_misses() == 1 && be.cache_hits() == 0, "first call = miss");
        be.gemv(x.data(), W.data(), K, C, out.data(), n, 1.0f);
        check(be.cache_misses() == 1 && be.cache_hits() == 1, "second call = hit");
        check(be.cached_bytes() == (size_t)K * C * 4, "cached bytes accounted");

        // hit path must be dramatically faster than the cold (upload) path
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) be.gemv(x.data(), W.data(), K, C, out.data(), n, 1.0f);
        auto t1 = std::chrono::steady_clock::now();
        double hit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10;
        std::printf("  hit-path latency: %.3f ms/call\n", hit_ms);
        check(hit_ms < 5.0, "hit path < 5 ms (no per-call upload)");

        // LRU eviction under a tiny cap: insert a 48 MB weight (cap 64 MB)
        // -> total 80 MB > cap -> the 32 MB first weight MUST be evicted.
        const int C2 = 6144; // 2048*6144*4 = 48 MB
        std::vector<float> W2((size_t)K * C2);
        for (auto& v : W2) v = d(rng) * 0.03f;
        be.gemv(x.data(), W2.data(), K, C2, out.data(), n, 1.0f);
        check(be.cached_bytes() <= 64ull << 20, "tiny cap evicts (bytes bounded)");
        check(be.cached_bytes() > (size_t)K * C * 4, "survivor weight still cached");
        // evicted weight re-uploads on next use without crashing:
        check(be.gemv(x.data(), W.data(), K, C, out.data(), n, 1.0f), "evicted weight re-uploads");
    }

    { // contract guards
        HipGemvBackend be;
        std::vector<float> buf(64, 0.5f);
        check(!be.gemv(nullptr, buf.data(), 4, 4, buf.data(), 4, 1.0f), "null x -> false");
        check(!be.gemv(buf.data(), nullptr, 4, 4, buf.data(), 4, 1.0f), "null W -> false");
        check(!be.gemv(buf.data(), buf.data(), 0, 4, buf.data(), 4, 1.0f), "K=0 -> false");
        check(!be.gemv(buf.data(), buf.data(), 4, 4, buf.data(), 0, 1.0f), "n_out=0 -> false");
    }

    std::printf(fails ? "\n=== %d FAILURES ===\n" : "\n=== ALL PASSED ===\n", fails);
    return fails ? 1 : 0;
}