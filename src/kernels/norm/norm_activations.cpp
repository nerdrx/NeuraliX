#include "kernels/norm/norm_activations.hpp"
#include <cmath>
#include <cstring>

namespace neuralix::kernels {

bool rms_norm(float* x, const float* weight, float eps, size_t len) {
    if (len == 0) return false;
    
    // Double accumulation: bit-identical results across -O2/-O3/FMA choices
    double sum_sq = 0.0;
    for (size_t i = 0; i < len; ++i) {
        const double v = x[i];
        sum_sq += v * v;
    }
    const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(len)) + eps);
    const float inv = 1.0f / rms;
    if (weight == nullptr) {
        // ggml_rms_norm semantics: pure normalization, gamma applied by caller
        for (size_t i = 0; i < len; ++i) {
            x[i] = x[i] * inv;
        }
        return true;
    }
    for (size_t i = 0; i < len; ++i) {
        x[i] = x[i] * inv * weight[i];
    }
    return true;
}

bool silu(float* out, const float* x, size_t len) {
    if (out == nullptr || x == nullptr) return false;
    for (size_t i = 0; i < len; ++i) {
        const float v = x[i];
        // sigmoid stable for both signs: exp(-|v|) never overflows
        float sig;
        if (v >= 0.0f) {
            const float e = std::expf(-v);
            sig = 1.0f / (1.0f + e);
        } else {
            const float e = std::expf(v);
            sig = e / (1.0f + e);
        }
        out[i] = v * sig;
    }
    return true;
}

bool gelu_tanh(float* out, const float* x, size_t len) {
    if (out == nullptr || x == nullptr) return false;
    // sqrt(2/pi) as literal: std::sqrt(float) is not constexpr until C++23
    constexpr float kBeta = 0.7978845608028654f;
    for (size_t i = 0; i < len; ++i) {
        const float v = x[i];
        const float inner = kBeta * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + std::tanhf(inner));
    }
    return true;
}

} // namespace neuralix::kernels