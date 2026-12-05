#pragma once

#include <cstdint>
#include <cstddef>
#include <span>

namespace neuralix::kernels {

// CPU reference dequantization for the quant types used by Qwen4-35B-A3B.
// Formulas transcribed VERBATIM 2026-12-05 from the local llama.cpp tree
// (~/.unsloth/llama.cpp, ggml/src/ggml-quants.c + ggml-common.h) — the same
// code path that serves the model on this machine, so this is ground truth.
//
// Block layouts (verified against the real model's offset continuity in M1):
//   Q8_0    {34 B, 32 w}:  half d; int8 qs[32]              -> y = qs * d
//   IQ4_NL  {18 B, 32 w}:  half d; uint8 qs[16]             -> y = d * codebook[nib]
//   IQ4_XS  {136 B, 256 w}: half d; u16 scales_h; u8 scales_l[4]; u8 qs[128]
//   Q4_K    {144 B, 256 w}: half d,dmin; u8 scales[12]; u8 qs[128]
//   Q5_K    {176 B, 256 w}: half d,dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]
//   Q6_K    {210 B, 256 w}: half d; u8 ql[128]; u8 qh[64]; i8 scales[16]
//   BF16/F16/F32: plain, 1 weight/block units

// 16-entry IQ4_NL codebook (ggml-common.h, int8, scaled by block delta)
extern const int8_t kIQ4NLCodebook[16];

// float16 (IEEE half) -> float32. Portable, exact.
float fp16_to_fp32(uint16_t h);

// ---- per-type row dequantizers: write n_weights floats from raw bytes ----
// All assert (runtime check) that n is a multiple of the block size and that
// the byte span is large enough. Return false on bad inputs, true on success.

bool dequant_q8_0(const uint8_t* src, float* dst, size_t n_weights);
bool dequant_iq4_nl(const uint8_t* src, float* dst, size_t n_weights);
bool dequant_iq4_xs(const uint8_t* src, float* dst, size_t n_weights);
bool dequant_q4_k(const uint8_t* src, float* dst, size_t n_weights);
bool dequant_q5_k(const uint8_t* src, float* dst, size_t n_weights);
bool dequant_q6_k(const uint8_t* src, float* dst, size_t n_weights);
bool dequant_bf16(const uint8_t* src, float* dst, size_t n_weights);
bool dequant_f16(const uint8_t* src, float* dst, size_t n_weights);
bool dequant_f32(const uint8_t* src, float* dst, size_t n_weights);

// Quant type ID (ggml enum) -> bytes per block / weights per block.
// 0 = unsupported. Kept in sync with gguf::GGUFParser::quantized_type_bytes_per_block.
struct QuantLayout { size_t block_bytes; size_t block_weights; };
[[nodiscard]] QuantLayout quant_layout(int type_id);

// Dispatch by GGUF type id (gguf::GGUFType underlying value).
bool dequant_row(int type_id, const uint8_t* src, float* dst, size_t n_weights);

} // namespace neuralix::kernels