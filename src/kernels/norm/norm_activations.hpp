#pragma once

#include <cstddef>
#include <cstdint>

namespace neuralix::kernels {

// Normalization + activation primitives (M3.5, CPU reference semantics;
// HIP ports must match exactly — same epsilon placement, same accumulation
// order class, deterministic).

// In-place RMSNorm: out = x / sqrt(mean(x^2) + eps) * w
// Accumulation in double for determinism across compilers.
// Returns false on len == 0.
bool rms_norm(float* x, const float* weight, float eps, size_t len);

// SiLU (swish): out = x * sigmoid(x) = x / (1 + exp(-x))
// Overflow-safe for large |x|. In-place allowed.
bool silu(float* out, const float* x, size_t len);

// GELU (tanh approximation, the common LLM variant):
// 0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))
bool gelu_tanh(float* out, const float* x, size_t len);

} // namespace neuralix::kernels