#pragma once

#include <cstddef>
#include <cstdint>

namespace neuralix::kernels {

// Quantized-weight GEMV: out[o] = sum_k x[k] * W[k*C + o], computed DIRECTLY
// on GGUF quantized weights (no FP32 materialization of W).
//
// `w` is the raw quantized tensor data: row-major [K,C] stored as quantized
// blocks in LINEAR order — block b covers linear weight indices
// [b*block_weights, (b+1)*block_weights), linear index = k*C + o.
//
// Supported type ids (ggml::GGUFType): 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K,
// 20=IQ4_NL, 23=IQ4_XS, 30=BF16.
//
// Contract:
//  - Each block is decoded ONCE into a stack buffer (<= 256 floats) and FMA'd
//    into the output columns it covers; no full FP32 copy of W is kept.
//  - Deterministic: fixed block order + fixed linear-index order, single
//    threaded, no atomics / no parallel_for.
//  - Returns false for unknown types (incl. F32/F16 — the caller serves those
//    via its FP32 fallback), null pointers, K*C overflow, or when K*C is not
//    a whole number of blocks for the type's layout.
//  - K == 0 zeroes out[0..C) and returns true (empty sum).
//
// Block layouts consumed are EXACTLY those of dequant_cpu.cpp (shared block
// decoders), so the quantized byte layout is the ground truth by construction.
bool quant_gemv(int type_id, const uint8_t* w, size_t K, size_t C,
                const float* x, float* out);

} // namespace neuralix::kernels