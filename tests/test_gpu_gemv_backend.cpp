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
#include "kernels/quant/dequant_cpu.hpp"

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

// ---------------------------------------------------------------------------
// M6.3: moe_ffn tests — tiny synthetic geometry (~1.2 MB of quant blocks,
// VRAM-safe on the shared card). Reference = CPU block-dequant + lane
// extract + silu + weighted down (same construction as tests/test_hip_moe).
// ---------------------------------------------------------------------------
uint16_t finite_fp16(std::mt19937& rng) {
    for (int t = 0; t < 64; ++t) {
        uint32_t r = rng() & 0xFFFF;
        uint32_t e = (r >> 10) & 0x1F;
        if (e == 0 || e == 31) continue;
        return static_cast<uint16_t>(r);
    }
    return 0x3C00;
}

void cpu_moe_ref(const float* x, const uint8_t* gq, const uint8_t* uq,
                 const uint8_t* dq, const int* sel, const float* sw,
                 float* out, int n_embd, int ffn, int K) {
    std::vector<float> blk(512);
    std::vector<float> h(K * ffn, 0.0f);
    for (int s = 0; s < K; ++s) {
        for (int f = 0; f < ffn; ++f) {
            float g = 0.0f, u = 0.0f;
            for (int i = 0; i < n_embd; ++i) {
                const size_t pp = (size_t)i * ffn + f;
                neuralix::kernels::dequant_iq4_xs_block(gq + pp * 136, blk.data());
                g += x[i] * blk[sel[s]];
                neuralix::kernels::dequant_iq4_xs_block(uq + pp * 136, blk.data());
                u += x[i] * blk[sel[s]];
            }
            h[(size_t)s * ffn + f] = g / (1.0f + std::exp(-g)) * u;
        }
    }
    for (int o = 0; o < n_embd; ++o) {
        float acc = 0.0f;
        for (int s = 0; s < K; ++s)
            for (int f = 0; f < ffn; ++f) {
                neuralix::kernels::dequant_q4_k_block(
                    dq + ((size_t)f * n_embd + o) * 144, blk.data());
                acc += sw[s] * h[(size_t)s * ffn + f] * blk[sel[s]];
            }
        out[o] = acc;
    }
}

void run_moe_case(HipGemvBackend& be, std::mt19937& rng, int n_embd, int ffn,
                  int K) {
    const size_t nb = (size_t)n_embd * ffn;
    std::vector<uint8_t> gq(nb * 136), uq(nb * 136), dq(nb * 144);
    for (auto& v : gq) v = (uint8_t)(rng() & 0xFF);
    for (auto& v : uq) v = (uint8_t)(rng() & 0xFF);
    for (auto& v : dq) v = (uint8_t)(rng() & 0xFF);
    for (size_t b = 0; b < nb; ++b) {
        uint16_t h = finite_fp16(rng);
        std::memcpy(&gq[b * 136], &h, 2);
        std::memcpy(&uq[b * 136], &h, 2);
        h = finite_fp16(rng);
        std::memcpy(&dq[b * 144], &h, 2);
        h = finite_fp16(rng);
        std::memcpy(&dq[b * 144 + 2], &h, 2);
    }
    std::vector<float> x(n_embd), sw(K);
    for (auto& v : x) v = (float)((int)(rng() % 2000) - 1000) / 500.0f;
    for (auto& v : sw) v = 0.5f;
    std::vector<int> sel(K);
    for (auto& v : sel) v = (int)(rng() % 256);

    GemvBackend::MoeFfnInput in{};
    in.x = x.data(); in.gate_q = gq.data(); in.up_q = uq.data();
    in.down_q = dq.data(); in.sel_experts = sel.data(); in.sel_w = sw.data();
    in.n_embd = n_embd; in.ffn = ffn; in.K = K;
    std::vector<float> out(n_embd, 0.0f);
    in.out = out.data();

    check(be.moe_ffn(in), "moe_ffn returns true");
    std::vector<float> ref(n_embd);
    cpu_moe_ref(x.data(), gq.data(), uq.data(), dq.data(), sel.data(),
                sw.data(), ref.data(), n_embd, ffn, K);
    double max_ref = 0, max_diff = 0;
    for (int o = 0; o < n_embd; ++o) {
        max_ref = std::max(max_ref, (double)std::fabs(ref[o]));
        max_diff = std::max(max_diff, (double)std::fabs(out[o] - ref[o]));
    }
    int bad = 0; // second pass: scale must be final before gating
    for (int o = 0; o < n_embd; ++o) {
        if (std::fabs((double)out[o] - ref[o]) >
            1e-4 * (max_ref > 0 ? max_ref : 1.0) + 1e-3 * std::fabs(ref[o]))
            ++bad;
    }
    check(bad == 0, "moe_ffn within scale-normalized tolerance");
    std::printf("      (max|ref|=%.4g max|diff|=%.4g bad=%d)\n",
                max_ref, max_diff, bad);

    // determinism: repeat bitwise
    std::vector<float> out2(n_embd, 0.0f);
    in.out = out2.data();
    check(be.moe_ffn(in) && out == out2, "moe_ffn deterministic (bitwise)");

    // cache hit path exercised by the repeat above; check counters moved
    check(be.moe_hits() >= 1, "moe cache hit counted");
}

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

    { // M6.3: fused MoE over native interleaved quant (tiny geometry, ~1 MB)
        HipGemvBackend be(64ull << 20, 8ull << 20); // gemv 64 MB, moe 8 MB
        run_moe_case(be, rng, 64, 32, 2);
        // disabled when the moe budget is 0 => false => executor CPU path
        HipGemvBackend be0;
        GemvBackend::MoeFfnInput in{};
        std::vector<float> x(4, 0.5f), out(4, 0.0f), sw(1, 1.0f);
        std::vector<int> sel = {0};
        std::vector<uint8_t> blk(136, 0);
        in.x = x.data(); in.gate_q = blk.data(); in.up_q = blk.data();
        in.down_q = blk.data(); in.sel_experts = sel.data();
        in.sel_w = sw.data();
        in.n_embd = 4; in.ffn = 1; in.K = 1; in.out = out.data();
        check(!be0.moe_ffn(in), "moe disabled with 0 budget -> false");
    }

    std::printf(fails ? "\n=== %d FAILURES ===\n" : "\n=== ALL PASSED ===\n", fails);
    return fails ? 1 : 0;
}