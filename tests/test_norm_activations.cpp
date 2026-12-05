// M3 norm/activation tests: hand-computed reference values.
#include "kernels/norm/norm_activations.hpp"
#include <vector>
#include <cmath>
#include <iostream>
#include "test_common.hpp"

using namespace neuralix::kernels;

void test_rms_norm() {
    std::cout << "Test: RMSNorm... ";
    
    // Hand-computed: x = [1, 2, 3, 4], w = ones, eps = 0
    // mean(x^2) = (1+4+9+16)/4 = 7.5, rms = sqrt(7.5)
    std::vector<float> x = {1, 2, 3, 4};
    std::vector<float> w = {1, 1, 1, 1};
    CHECK(rms_norm(x.data(), w.data(), 0.0f, 4));
    const float rms = std::sqrt(7.5f);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::abs(x[i] - (i + 1) / rms) < 1e-5f);
    }
    
    // Weight scaling: w = [2, 1, 1, 1] scales only element 0
    std::vector<float> x2 = {1, 2, 3, 4};
    std::vector<float> w2 = {2, 1, 1, 1};
    CHECK(rms_norm(x2.data(), w2.data(), 0.0f, 4));
    CHECK(std::abs(x2[0] - 2.0f / rms) < 1e-5f);
    CHECK(std::abs(x2[1] - 2.0f / rms) < 1e-5f);
    
    // Epsilon damping: with huge eps the output shrinks toward 0
    std::vector<float> x3 = {100, 100, 100, 100};
    std::vector<float> w3 = {1, 1, 1, 1};
    CHECK(rms_norm(x3.data(), w3.data(), 1e6f, 4));
    for (float v : x3) CHECK(std::abs(v) < 0.2f);
    
    // Unit-norm property: RMS of output (w=1, eps=0) == 1
    std::vector<float> x4(256);
    for (size_t i = 0; i < 256; ++i) x4[i] = std::sin((float)i) * 3.0f;
    std::vector<float> w4(256, 1.0f);
    CHECK(rms_norm(x4.data(), w4.data(), 0.0f, 256));
    double ms = 0;
    for (float v : x4) ms += (double)v * v;
    CHECK(std::abs(std::sqrt(ms / 256.0) - 1.0) < 1e-5);
    
    CHECK(!rms_norm(x4.data(), w4.data(), 0.0f, 0));
    
    // Null weight = pure normalization (ggml_rms_norm semantics; used by
    // hc_grouped_rms_norm which applies gamma separately)
    std::vector<float> x5 = {1, 2, 3, 4};
    CHECK(rms_norm(x5.data(), nullptr, 0.0f, 4));
    for (int i = 0; i < 4; ++i) {
        CHECK(std::abs(x5[i] - (i + 1) / rms) < 1e-5f);
    }
    std::cout << "PASSED\n";
}

void test_silu() {
    std::cout << "Test: SiLU... ";
    
    std::vector<float> in = {0.0f, 1.0f, -1.0f, 2.0f, -2.0f, 10.0f, -10.0f, 100.0f, -100.0f};
    std::vector<float> out(in.size());
    CHECK(silu(out.data(), in.data(), in.size()));
    
    auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
    for (size_t i = 0; i < in.size(); ++i) {
        const float expect = in[i] * sigmoid(in[i]);
        CHECK(std::abs(out[i] - expect) < 1e-4f);   // loose: different exp impls
        CHECK(std::isfinite(out[i]));               // no overflow at ±100
    }
    
    // Exact: silu(0) = 0
    std::vector<float> z = {0.0f}, zo = {9.9f};
    CHECK(silu(zo.data(), z.data(), 1));
    CHECK(zo[0] == 0.0f);
    
    // Large positive: silu(x) -> x
    std::vector<float> big = {88.0f}, bo(1, 0.0f);
    CHECK(silu(bo.data(), big.data(), 1));
    CHECK(std::abs(bo[0] - 88.0f) < 1e-3f);
    
    // In-place allowed
    std::vector<float> ip = {1.0f, -1.0f};
    CHECK(silu(ip.data(), ip.data(), 2));
    CHECK(std::isfinite(ip[0]) && std::isfinite(ip[1]));
    
    CHECK(!silu(nullptr, nullptr, 4));
    std::cout << "PASSED\n";
}

void test_gelu() {
    std::cout << "Test: GELU tanh-approx... ";
    
    std::vector<float> in = {0.0f, 1.0f, -1.0f, 3.0f, -3.0f};
    std::vector<float> out(in.size());
    CHECK(gelu_tanh(out.data(), in.data(), in.size()));
    
    // Reference: 0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))
    const float beta = 0.7978845608028654f;  // sqrt(2/pi), runtime here so no constexpr constraint
    for (size_t i = 0; i < in.size(); ++i) {
        const float v = in[i];
        const float expect = 0.5f * v * (1.0f + std::tanh(beta * (v + 0.044715f * v * v * v)));
        CHECK(std::abs(out[i] - expect) < 1e-5f);
    }
    CHECK(out[0] == 0.0f);
    CHECK(std::isfinite(out[4]));
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== Norm/Activation Unit Tests (M3) ===\n\n";
    try {
        test_rms_norm();
        test_silu();
        test_gelu();
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED: " << e.what() << "\n\n";
        return 1;
    }
}