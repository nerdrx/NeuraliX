// Quantized-weight GEMV tests (quant_gemv.cpp).
//
// Correctness criterion: quant_gemv(type, w, K, C, x, out) must equal a
// reference GEMV of the SAME quantized values, i.e. dequant_row(type, ...)
// followed by a naive FP32 GEMV:
//   - Q8_0 / BF16 (types 8, 30): tolerance 1e-4 relative. One sub-test also
//     uses a hand-encoded matrix with an analytically known result (exact).
//   - 4-bit types (12, 13, 14, 20, 23): tolerance 1e-3 relative. These use
//     pseudo-RANDOM BYTES blocks (the equivalence test sanctioned by the task
//     spec): quant_gemv must equal dequant-then-GEMV on the SAME bytes, so
//     any mismatch is a layout/order bug, not quantization error. Random bytes
//     exercise every nibble/scale pattern; both paths share the decoders.
//
// Also covered: block-carry edge cases (C < block_weights, C = 1), the
// multi-row-block path (C = 128 with 256-weight blocks), determinism (two
// runs bitwise identical), and all rejection paths (unknown type, partial
// blocks, null pointers, K == 0).
#include "kernels/quant/quant_gemv.hpp"
#include "kernels/quant/dequant_cpu.hpp"
#include "test_common.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace neuralix::kernels;

namespace {

// ---- helpers -------------------------------------------------------------

// Build an IEEE half from a float (exact values only) — same helper as
// test_quant_math.cpp.
uint16_t f32_to_f16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = (int32_t)((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t man = bits & 0x7FFFFF;
    if (exp <= 0) return (uint16_t)sign;  // test uses normal values only
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (man >> 13));
}

void put_half(uint8_t* dst, float f) {
    const uint16_t h = f32_to_f16(f);
    std::memcpy(dst, &h, 2);
}

// bf16 = top 16 bits of f32 (dequant_bf16 shifts them back left by 16).
void put_bf16(uint8_t* dst, float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint16_t h = (uint16_t)(bits >> 16);
    std::memcpy(dst, &h, 2);
}

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s >> 16;
}

// Naive reference GEMV over FP32 W (row-major [K,C]); fixed ascending k order.
void ref_gemv(const float* W, size_t K, size_t C, const float* x, float* out) {
    for (size_t o = 0; o < C; ++o) out[o] = 0.f;
    for (size_t k = 0; k < K; ++k)
        for (size_t o = 0; o < C; ++o)
            out[o] += x[k] * W[k * C + o];
}

// Tolerance check with a global max-relative-error record.
// `scale` = max|ref| of the whole output vector; near-zero elements (cancellation)
// are judged against 1e-9*scale absolute floor instead of a meaningless
// relative error. NaN==NaN and inf==inf count as equal (random K-quant bytes
// can legitimately produce them; both paths see identical inputs).
double g_max_rel_err = 0.0;

bool close(float a, float b, double tol, double scale) {
    if (a == b) return true;  // covers ==, +inf==+inf, -0==+0
    if (std::isnan(a) && std::isnan(b)) return true;
    const double diff = std::fabs((double)a - (double)b);
    const double den = std::fmax(std::fabs((double)b), 1e-9 * scale);
    const double rel = diff / std::fmax(den, 1e-300);
    if (rel > g_max_rel_err) g_max_rel_err = rel;
    return diff <= tol * den;
}

double max_abs_ref(const std::vector<float>& ref) {
    double m = 0.0;
    for (float v : ref) m = std::fmax(m, std::fabs((double)v));
    return m;
}

// ---- Q8_0 -----------------------------------------------------------------

// Hand-encoded, analytically exact: d = 2.0 (power of two), qs = -16..15,
// x = 1 => out[o] = sum_k (o-16)*2 = 3*(o-16)*2 exactly, no rounding anywhere.
void test_q8_0_handcrafted_exact() {
    std::cout << "Test: Q8_0 hand-crafted exact GEMV... ";
    const size_t K = 3, C = 32;
    std::vector<uint8_t> w(K * 34, 0);
    for (size_t b = 0; b < K; ++b) {
        uint8_t* blk = w.data() + b * 34;
        put_half(blk, 2.0f);
        for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)(int8_t)(j - 16);
    }
    const std::vector<float> x(K, 1.0f);
    std::vector<float> out(C, -1.f);
    CHECK(quant_gemv(8, w.data(), K, C, x.data(), out.data()));
    for (size_t o = 0; o < C; ++o) {
        const float expect = (float)(3 * ((int)o - 16)) * 2.0f;
        CHECK(out[o] == expect);
    }
    std::cout << "PASSED (exact)\n";
}

// Random Q8_0 bytes vs dequant_row + naive GEMV of the SAME values (1e-4 rel).
// qs forced to 0..127 and x positive => all-positive weights/inputs, so output
// magnitudes stay well away from cancellation zeros.
void test_q8_0_random_bytes(size_t K, size_t C, uint32_t seed) {
    std::cout << "Test: Q8_0 random bytes vs dequant path (K=" << K
              << ", C=" << C << ")... ";
    const size_t blocks = (K * C) / 32;
    std::vector<uint8_t> w(blocks * 34 + 34, 0);  // +1 block slack (LTO-style)
    uint32_t s = seed;
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* blk = w.data() + b * 34;
        const float d = 0.01f + (float)(lcg(s) % 2000) / 1000.0f;  // [0.01, 2.0]
        put_half(blk, d);
        for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)(lcg(s) & 0x7F);
    }
    std::vector<float> x(K);
    for (float& v : x) v = 0.5f + (float)(lcg(s) % 1000) / 1000.0f;

    std::vector<float> W(K * C), ref(C), got(C, -1.f);
    CHECK(dequant_row(8, w.data(), W.data(), K * C));
    ref_gemv(W.data(), K, C, x.data(), ref.data());
    CHECK(quant_gemv(8, w.data(), K, C, x.data(), got.data()));
    const double scale = max_abs_ref(ref);
    for (size_t o = 0; o < C; ++o) CHECK(close(got[o], ref[o], 1e-4, scale));
    std::cout << "PASSED (max rel err " << g_max_rel_err << ")\n";
}

// ---- BF16 ------------------------------------------------------------------

// Hand-encoded: values are exact multiples of 0.5 => exact in bf16; reference
// is the naive GEMV over the very same FP32 values (1e-4 rel, in practice exact).
void test_bf16_handcrafted() {
    std::cout << "Test: BF16 hand-crafted GEMV... ";
    const size_t K = 4, C = 64;
    std::vector<uint8_t> w(K * C * 2);
    std::vector<float> W(K * C);
    for (size_t i = 0; i < K * C; ++i) {
        const float v = (float)((int)(i % 17) - 8) * 0.5f;  // -4..4 step 0.5
        W[i] = v;
        put_bf16(w.data() + i * 2, v);
    }
    uint32_t s = 4242u;
    std::vector<float> x(K);
    for (float& v : x) v = 0.5f + (float)(lcg(s) % 1000) / 1000.0f;

    std::vector<float> ref(C), got(C, -1.f);
    ref_gemv(W.data(), K, C, x.data(), ref.data());
    CHECK(quant_gemv(30, w.data(), K, C, x.data(), got.data()));
    const double scale = max_abs_ref(ref);
    for (size_t o = 0; o < C; ++o) CHECK(close(got[o], ref[o], 1e-4, scale));
    std::cout << "PASSED (max rel err " << g_max_rel_err << ")\n";
}

// Random bf16 bytes vs dequant_bf16 + naive GEMV (1e-4 rel).
void test_bf16_random_bytes() {
    std::cout << "Test: BF16 random bytes vs dequant path... ";
    const size_t K = 7, C = 100;  // 700 weights, C not a multiple of anything
    std::vector<uint8_t> w(K * C * 2 + 2, 0);
    uint32_t s = 99u;
    for (size_t i = 0; i < K * C; ++i) {
        const uint32_t r = lcg(s);
        w[i * 2] = (uint8_t)(r & 0xFF);
        w[i * 2 + 1] = (uint8_t)((r >> 8) & 0xFF);
    }
    std::vector<float> x(K);
    for (float& v : x) v = 0.5f + (float)(lcg(s) % 1000) / 1000.0f;

    std::vector<float> W(K * C), ref(C), got(C, -1.f);
    CHECK(dequant_bf16(w.data(), W.data(), K * C));
    ref_gemv(W.data(), K, C, x.data(), ref.data());
    CHECK(quant_gemv(30, w.data(), K, C, x.data(), got.data()));
    const double scale = max_abs_ref(ref);
    for (size_t o = 0; o < C; ++o) CHECK(close(got[o], ref[o], 1e-4, scale));
    std::cout << "PASSED (max rel err " << g_max_rel_err << ")\n";
}

// ---- IQ4_NL (type 20) ------------------------------------------------------
// The codebook IS accessible from dequant_cpu.hpp (kIQ4NLCodebook), so type 20
// is supported, NOT skipped.

void test_iq4_nl_handcrafted() {
    std::cout << "Test: IQ4_NL hand-crafted exact GEMV... ";
    // d = 1.0, nibbles = codebook indices => W = codebook values exactly.
    const size_t K = 2, C = 32;
    std::vector<uint8_t> w(K * 18, 0);
    for (size_t b = 0; b < K; ++b) {
        uint8_t* blk = w.data() + b * 18;
        put_half(blk, 1.0f);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = (uint8_t)((j + (int)b) & 0xF);
            const uint8_t hi = (uint8_t)((j * 3 + (int)b) & 0xF);
            blk[2 + j] = (uint8_t)(lo | (hi << 4));
        }
    }
    const std::vector<float> x(K, 1.0f);
    std::vector<float> out(C, -1.f);
    CHECK(quant_gemv(20, w.data(), K, C, x.data(), out.data()));
    // Exact expectation: block b contributes codebook[nib] at linear index
    // b*32 + j (lo nibble) and b*32 + 16 + j (hi nibble); x = 1 sums them.
    std::vector<float> expect(C, 0.f);
    for (size_t b = 0; b < K; ++b) {
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = (uint8_t)((j + (int)b) & 0xF);
            const uint8_t hi = (uint8_t)((j * 3 + (int)b) & 0xF);
            expect[j] += (float)kIQ4NLCodebook[lo];
            expect[j + 16] += (float)kIQ4NLCodebook[hi];
        }
    }
    for (size_t o = 0; o < C; ++o) CHECK(out[o] == expect[o]);
    std::cout << "PASSED (exact)\n";
}

void test_iq4_nl_random_bytes() {
    std::cout << "Test: IQ4_NL random bytes vs dequant path... ";
    const size_t K = 5, C = 32;  // 160 weights = 5 blocks of 32
    std::vector<uint8_t> w(5 * 18 + 18, 0);  // +1 block slack (LTO-style)
    uint32_t s = 20261205u;
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t)lcg(s);

    std::vector<float> x(K);
    for (float& v : x) v = 0.5f + (float)(lcg(s) % 1000) / 1000.0f;

    std::vector<float> W(K * C), ref(C), got(C, -1.f);
    CHECK(dequant_row(20, w.data(), W.data(), K * C));
    ref_gemv(W.data(), K, C, x.data(), ref.data());
    CHECK(quant_gemv(20, w.data(), K, C, x.data(), got.data()));
    const double scale = max_abs_ref(ref);
    for (size_t o = 0; o < C; ++o) CHECK(close(got[o], ref[o], 1e-3, scale));
    std::cout << "PASSED (max rel err " << g_max_rel_err << ")\n";
}

// ---- 4-bit K-quant types (12=Q4_K, 13=Q5_K, 14=Q6_K, 23=IQ4_XS) -----------
// Equivalence test on pseudo-random BYTES (documented above): both paths share
// the block decoders, tolerance 1e-3 relative covers any FMA-contraction
// difference between the two TUs; NaN/inf pairs count as equal.

void test_kquant_random_bytes(int type, const char* name) {
    std::cout << "Test: " << name << " random bytes vs dequant path... ";
    const QuantLayout lay = quant_layout(type);
    const size_t K = 4, C = 512;  // 2048 weights = 8 blocks of 256
    std::vector<uint8_t> w((K * C / lay.block_weights + 1) * lay.block_bytes, 0);
    uint32_t s = (uint32_t)type * 7919u + 13u;
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t)lcg(s);

    std::vector<float> x(K);
    for (float& v : x) v = 0.5f + (float)(lcg(s) % 1000) / 1000.0f;

    std::vector<float> W(K * C), ref(C), got(C, -1.f);
    CHECK(dequant_row(type, w.data(), W.data(), K * C));
    ref_gemv(W.data(), K, C, x.data(), ref.data());
    CHECK(quant_gemv(type, w.data(), K, C, x.data(), got.data()));
    const double scale = max_abs_ref(ref);
    for (size_t o = 0; o < C; ++o) CHECK(close(got[o], ref[o], 1e-3, scale));
    std::cout << "PASSED (max rel err " << g_max_rel_err << ")\n";
}

// ---- carry / layout edge cases ---------------------------------------------

// C < block_weights: one 256-weight block spans many rows; the (k,o) carry
// must fire every few elements. Q8_0 with C=8, K=64 (512 weights = 16 blocks)
// and C=1, K=32 (one block, carry EVERY element).
void test_carry_edge_cases() {
    std::cout << "Test: block-carry edge cases (C=8, C=1)... ";
    for (const size_t C : {size_t(8), size_t(1)}) {
        const size_t K = (C == 8) ? 64 : 32;
        const size_t blocks = (K * C) / 32;
        std::vector<uint8_t> w(blocks * 34 + 34, 0);
        uint32_t s = 31337u + (uint32_t)C;
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t* blk = w.data() + b * 34;
            put_half(blk, 0.5f);
            for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)(lcg(s) & 0x7F);
        }
        std::vector<float> x(K);
        for (float& v : x) v = 0.5f + (float)(lcg(s) % 1000) / 1000.0f;

        std::vector<float> W(K * C), ref(C), got(C, -1.f);
        CHECK(dequant_row(8, w.data(), W.data(), K * C));
        ref_gemv(W.data(), K, C, x.data(), ref.data());
        CHECK(quant_gemv(8, w.data(), K, C, x.data(), got.data()));
        const double scale = max_abs_ref(ref);
        for (size_t o = 0; o < C; ++o) CHECK(close(got[o], ref[o], 1e-4, scale));
    }
    // Q4_K with C=128: each 256-weight block covers exactly 2 rows.
    {
        const int type = 12;
        const size_t K = 2, C = 128;
        std::vector<uint8_t> w(2 * 144 + 144, 0);
        uint32_t s = 777u;
        for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t)lcg(s);
        std::vector<float> x(K, 1.25f);
        std::vector<float> W(K * C), ref(C), got(C, -1.f);
        CHECK(dequant_row(type, w.data(), W.data(), K * C));
        ref_gemv(W.data(), K, C, x.data(), ref.data());
        CHECK(quant_gemv(type, w.data(), K, C, x.data(), got.data()));
        const double scale = max_abs_ref(ref);
        for (size_t o = 0; o < C; ++o) CHECK(close(got[o], ref[o], 1e-3, scale));
    }
    std::cout << "PASSED (max rel err " << g_max_rel_err << ")\n";
}

// ---- determinism + rejection paths ------------------------------------------

void test_determinism() {
    std::cout << "Test: determinism (two runs bitwise identical)... ";
    const size_t K = 4, C = 512;
    std::vector<uint8_t> w(8 * 144 + 144, 0);
    uint32_t s = 555u;
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t)lcg(s);
    std::vector<float> x(K);
    for (float& v : x) v = 0.5f + (float)(lcg(s) % 1000) / 1000.0f;
    std::vector<float> a(C, 0.f), b(C, 1.f);
    CHECK(quant_gemv(12, w.data(), K, C, x.data(), a.data()));
    CHECK(quant_gemv(12, w.data(), K, C, x.data(), b.data()));
    CHECK(std::memcmp(a.data(), b.data(), C * sizeof(float)) == 0);
    std::cout << "PASSED\n";
}

void test_rejections() {
    std::cout << "Test: rejection paths... ";
    std::vector<uint8_t> w(4096, 7);
    std::vector<float> x(64, 0.5f), out(64, 0.f);

    CHECK(!quant_gemv(99, w.data(), 4, 64, x.data(), out.data()));   // unknown type
    CHECK(!quant_gemv(0, w.data(), 4, 64, x.data(), out.data()));    // F32 -> fallback
    CHECK(!quant_gemv(1, w.data(), 4, 64, x.data(), out.data()));    // F16 -> fallback
    CHECK(!quant_gemv(8, w.data(), 1, 33, x.data(), out.data()));    // 33 % 32 != 0
    CHECK(!quant_gemv(12, w.data(), 1, 255, x.data(), out.data()));  // 255 % 256 != 0
    CHECK(!quant_gemv(23, w.data(), 3, 100, x.data(), out.data()));  // 300 % 256 != 0
    CHECK(!quant_gemv(8, nullptr, 4, 64, x.data(), out.data()));     // null w
    CHECK(!quant_gemv(8, w.data(), 4, 64, nullptr, out.data()));     // null x
    CHECK(!quant_gemv(8, w.data(), 4, 64, x.data(), nullptr));       // null out
    // K == 0: empty sum -> zeroes out, returns true.
    std::vector<float> out2(8, 42.f);
    CHECK(quant_gemv(8, w.data(), 0, 8, x.data(), out2.data()));
    for (float v : out2) CHECK(v == 0.f);
    CHECK(quant_gemv(8, w.data(), 4, 0, x.data(), out.data()));      // C == 0: no-op true
    std::cout << "PASSED\n";
}

} // namespace

int main() {
    std::cout << "\n=== Quantized-weight GEMV tests ===\n\n";
    test_q8_0_handcrafted_exact();
    test_q8_0_random_bytes(5, 96, 7919u);   // C > 32, multi-block
    test_q8_0_random_bytes(6, 16, 1234u);   // C < 32: each block spans 2 rows
    test_bf16_handcrafted();
    test_bf16_random_bytes();
    test_iq4_nl_handcrafted();
    test_iq4_nl_random_bytes();
    test_kquant_random_bytes(12, "Q4_K");
    test_kquant_random_bytes(13, "Q5_K");
    test_kquant_random_bytes(14, "Q6_K");
    test_kquant_random_bytes(23, "IQ4_XS");
    test_carry_edge_cases();
    test_determinism();
    test_rejections();
    std::cout << "\n=== All tests PASSED ===\n\n";
    return 0;
}