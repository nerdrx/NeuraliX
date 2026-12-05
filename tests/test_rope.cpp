// M3.4 RoPE tests: hand-computed + property-based, IMROPE section mapping.
#include "kernels/attention/rope_cpu.hpp"
#include <vector>
#include <cmath>
#include <random>
#include <iostream>
#include "test_common.hpp"

using namespace neuralix::kernels;

// Qwen4-35B-A3B verified config
static RoPEConfig qwen4_cfg() {
    RoPEConfig cfg;  // defaults: n_dims=64, sections={11,11,10,0}, base=1e7
    return cfg;
}

void test_cache_unit_magnitude() {
    std::cout << "Test: rope cache |cos^2+sin^2| = 1 (no yarn)... ";
    const RoPEConfig cfg = qwen4_cfg();
    std::vector<float> cache(cfg.n_dims);
    rope_cache_init(cfg, 5, 5, 5, 0, 0.0f, 1.0f, cache);
    for (int i0 = 0; i0 < cfg.n_dims; i0 += 2) {
        const float c = cache[i0], s = cache[i0 + 1];
        CHECK(std::abs(c * c + s * s - 1.0f) < 1e-5f);
    }
    std::cout << "PASSED\n";
}

void test_cache_position_monotonic() {
    std::cout << "Test: rope cache theta ordering (first pair = position)... ";
    const RoPEConfig cfg = qwen4_cfg();
    std::vector<float> c0(cfg.n_dims), c1(cfg.n_dims);
    rope_cache_init(cfg, 0, 0, 0, 0, 0.0f, 1.0f, c0);
    rope_cache_init(cfg, 1, 1, 1, 0, 0.0f, 1.0f, c1);
    // sector 0 uses theta_t and i0=0: theta = pos * 1.0 (theta_scale applied after)
    // cos(pos=0)=1, sin=0; cos(pos=1)=cos(1), sin=sin(1)
    CHECK(std::abs(c0[0] - 1.0f) < 1e-6f);
    CHECK(std::abs(c0[1] - 0.0f) < 1e-6f);
    CHECK(std::abs(c1[0] - std::cosf(1.0f)) < 1e-5f);
    CHECK(std::abs(c1[1] - std::sinf(1.0f)) < 1e-5f);
    std::cout << "PASSED\n";
}

void test_rotation_preserves_norm() {
    std::cout << "Test: rope rotation preserves per-pair norm... ";
    const RoPEConfig cfg = qwen4_cfg();
    std::mt19937 rng(42);
    std::normal_distribution<float> d(0, 1);
    const int heads = 16, hd = 256;
    std::vector<float> x((size_t)heads * hd), out((size_t)heads * hd);
    for (auto& v : x) v = d(rng);
    CHECK(rope_apply_token(cfg, x.data(), out.data(), heads, hd, 7, 7, 7, 7));
    // rotated pairs are (p, p + n_dims/2) for p in [0, n_dims/2)
    for (int h = 0; h < heads; ++h) {
        for (int p = 0; p < cfg.n_dims / 2; ++p) {
            const float a = x[(size_t)h * hd + p];
            const float b = x[(size_t)h * hd + p + cfg.n_dims / 2];
            const float na = a * a + b * b;
            const float oa = out[(size_t)h * hd + p];
            const float ob = out[(size_t)h * hd + p + cfg.n_dims / 2];
            // rotation preserves Euclidean norm; float32 error grows with the
            // norm (two products + sum), so use a norm-scaled tolerance
            const float tol = 2e-6f * std::max(1.0f, std::sqrt(na));
            CHECK(std::abs(std::sqrt(na) - std::sqrt(oa * oa + ob * ob)) < tol);
        }
        for (int i = cfg.n_dims; i < hd; ++i) {
            CHECK(x[(size_t)h * hd + i] == out[(size_t)h * hd + i]);  // passthrough
        }
    }
    std::cout << "PASSED\n";
}

void test_imrope_sections() {
    std::cout << "Test: IMROPE section mapping (t/h/w/e streams)... ";
    // sections = [11, 11, 10, 0], sect_dims = 32, sectors cycle every 32 pairs.
    // With positions (t=100, h=200, w=300, e=0) each stream must produce a
    // distinct rotation pattern; identical streams give identical pairs.
    const RoPEConfig cfg = qwen4_cfg();
    std::vector<float> c_diff(cfg.n_dims), c_th(cfg.n_dims), c_ht(cfg.n_dims);
    rope_cache_init(cfg, 100, 200, 300, 0, 0.0f, 1.0f, c_diff);
    rope_cache_init(cfg, 100, 100, 100, 0, 0.0f, 1.0f, c_th);   // all t
    rope_cache_init(cfg, 0, 200, 0, 0, 0.0f, 1.0f, c_ht);       // isolate h stream
    
    // Verify stream assignment matches the reference mapping:
    // sector%3==0 && sector<33 -> t; %3==1 && sector<33 -> h; %3==2 && sector<30 -> w
    const int sect_dims = 32;
    for (int i0 = 0; i0 < cfg.n_dims; i0 += 2) {
        const int sector = (i0 / 2) % sect_dims;
        int stream;  // 0=t,1=h,2=w,3=e
        if (sector % 3 == 1 && sector < 3 * 11) stream = 1;
        else if (sector % 3 == 2 && sector < 3 * 10) stream = 2;
        else if (sector % 3 == 0 && sector < 3 * 11) stream = 0;
        else stream = 3;
        // Rebuild expected cos/sin from the pure-stream cache:
        // theta for stream s at this sector = pos_s * theta_scale^step where
        // step = i0/2 (theta streams advance every i0 step).
        const float theta_scale = std::powf(1e7f, -2.0f / cfg.n_dims);
        const int step = i0 / 2;
        const float pos[4] = {100.0f, 200.0f, 300.0f, 0.0f};
        const float theta = pos[stream] * std::powf(theta_scale, (float)step);
        CHECK(std::abs(c_diff[i0] - std::cosf(theta)) < 2e-4f);
        CHECK(std::abs(c_diff[i0 + 1] - std::sinf(theta)) < 2e-4f);
    }
    // all-t cache must differ from mixed cache on h-stream sectors
    bool differs = false;
    for (int i0 = 0; i0 < cfg.n_dims && !differs; i0 += 2) {
        const int sector = (i0 / 2) % sect_dims;
        const bool h_stream = (sector % 3 == 1 && sector < 33);
        if (h_stream && c_th[i0] != c_diff[i0]) differs = true;
    }
    CHECK(differs);
    (void)c_ht;
    std::cout << "PASSED\n";
}

void test_invertibility() {
    std::cout << "Test: rope invertibility (rotate by -theta via transpose)... ";
    const RoPEConfig cfg = qwen4_cfg();
    std::mt19937 rng(43);
    std::normal_distribution<float> d(0, 1);
    const int heads = 4, hd = 256;
    std::vector<float> orig((size_t)heads * hd), x = orig, out((size_t)heads * hd);
    for (auto& v : x) v = d(rng);
    orig = x;
    CHECK(rope_apply_token(cfg, x.data(), out.data(), heads, hd, 13, 13, 13, 13));
    // inverse: swap sin sign — apply again with negated cache via manual math
    std::vector<float> cache(cfg.n_dims);
    rope_cache_init(cfg, 13, 13, 13, 13, 0.0f, 1.0f, cache);
    std::vector<float> back((size_t)heads * hd);
    for (int h = 0; h < heads; ++h) {
        for (int p = 0; p < cfg.n_dims / 2; ++p) {
            const float c = cache[2 * p], s = -cache[2 * p + 1];  // transpose
            const float y0 = out[(size_t)h * hd + p];
            const float y1 = out[(size_t)h * hd + p + cfg.n_dims / 2];
            back[(size_t)h * hd + p]        = y0 * c - y1 * s;
            back[(size_t)h * hd + p + cfg.n_dims / 2] = y0 * s + y1 * c;
        }
        for (int i = cfg.n_dims; i < hd; ++i)
            back[(size_t)h * hd + i] = out[(size_t)h * hd + i];
    }
    for (size_t i = 0; i < orig.size(); ++i) {
        CHECK(std::abs(back[i] - orig[i]) < 1e-4f);
    }
    std::cout << "PASSED\n";
}

void test_prefill_positions() {
    std::cout << "Test: prefill advances positions per token... ";
    const RoPEConfig cfg = qwen4_cfg();
    const int heads = 2, hd = 256, T = 4;
    std::vector<float> x((size_t)T * heads * hd, 1.0f);
    // Token t row with constant input must equal rope_apply_token at pos=t
    CHECK(rope_apply_prefill(cfg, x.data(), T, heads, hd, 0));
    for (int t = 0; t < T; ++t) {
        std::vector<float> ref((size_t)heads * hd, 1.0f), refout((size_t)heads * hd);
        CHECK(rope_apply_token(cfg, ref.data(), refout.data(), heads, hd, t, t, t, t));
        for (size_t i = 0; i < refout.size(); ++i) {
            CHECK(std::abs(x[(size_t)t * heads * hd + i] - refout[i]) < 1e-6f);
        }
    }
    std::cout << "PASSED\n";
}

void test_guards() {
    std::cout << "Test: rope input guards... ";
    RoPEConfig cfg = qwen4_cfg();
    std::vector<float> buf(64, 0.0f);
    CHECK(!rope_apply_token(cfg, nullptr, buf.data(), 1, 64, 0, 0, 0));
    CHECK(!rope_apply_token(cfg, buf.data(), buf.data(), 0, 64, 0, 0, 0));
    cfg.n_dims = 65;  // odd
    CHECK(!rope_apply_token(cfg, buf.data(), buf.data(), 1, 64, 0, 0, 0));
    cfg.n_dims = 128; // > head_dim
    CHECK(!rope_apply_token(cfg, buf.data(), buf.data(), 1, 64, 0, 0, 0));
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== RoPE Unit Tests (M3.4) ===\n\n";
    try {
        test_cache_unit_magnitude();
        test_cache_position_monotonic();
        test_rotation_preserves_norm();
        test_imrope_sections();
        test_invertibility();
        test_prefill_positions();
        test_guards();
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED: " << e.what() << "\n\n";
        return 1;
    }
}