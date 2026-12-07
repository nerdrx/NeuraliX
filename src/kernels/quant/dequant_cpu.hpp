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

// Dispatch by GGUF type id (ggml::GGUFType underlying value).
bool dequant_row(int type_id, const uint8_t* src, float* dst, size_t n_weights);

// M6.5: PARALLEL block-range dequant for the full-tensor path. Quant blocks
// are independent (each block decodes to its own 256 floats), so disjoint
// block ranges may run concurrently on the runtime pool — contents are
// bitwise identical to dequant_row for ANY split (same per-block decoder,
// disjoint writes). Same type support as dequant_row; n_weights must be a
// multiple of the type's block size. Returns false for unsupported types
// (caller falls back to the sequential dequant_row).
bool dequant_row_parallel(int type_id, const uint8_t* src, float* dst,
                          size_t n_weights);

// ---- M5.9 P0-a: single-block + expert-plane dequant -----------------------
// Single-block decoders: the full-tensor dequantizers are thin loops over
// these, so the expert-plane path shares the EXACT same block code —
// bit-exactness by construction (no second transcription to drift).
void dequant_iq4_xs_block(const uint8_t* blk, float* y); // 136 B -> 256 floats
void dequant_q4_k_block(const uint8_t* blk, float* y);   // 144 B -> 256 floats

// Dequantize ONE expert plane of an expert-innermost stacked tensor
// [d0, d1, d2] (element (i,f,e) at linear index (i*d1+f)*d2+e) into
// contiguous out[d0*d1]. Requires d2 == 256 (== QK_K) so every quant block
// is exactly one (i,f) row across all experts: plane[i*d1+f] = block(i*d1+f)[e].
// Supported: IQ4_XS (23), Q4_K (12) — the two expert-stack types in
// Qwen4-35B-A3B (gate/up = IQ4_XS, down = Q4_K, verified via dump_tensors).
// Returns false for other type ids / d2 != 256 (caller falls back to the
// full-tensor path). Bit-exact vs dequant_row on the same bytes.
bool dequant_expert_plane(int type_id, const uint8_t* src, size_t d0, size_t d1,
                          size_t d2, int expert, float* out);

// M5.9 P0-a4: GROUPED multi-expert plane decode — one scan of the quantized
// blocks fills ALL requested expert planes (8 experts in 1 pass instead of
// 8 passes over the same 145MB). Block b is independent of every other
// block, so callers MAY split [0, d0*d1) into disjoint block ranges and run
// them in parallel (see _range below) — plane CONTENTS are bitwise identical
// regardless of the split (each block's decode is self-contained; writes go
// to distinct planes). experts: expert indices, any order, duplicates
// allowed (decoded once, written to each listed plane). out_ptrs[j] must
// hold d0*d1 floats. Same type/d2 restrictions and return convention as
// dequant_expert_plane.
bool dequant_expert_planes(int type_id, const uint8_t* src, size_t d0, size_t d1,
                           size_t d2, const int* experts, int n_experts,
                           float** out_ptrs);

// Block-range variant: decodes ONLY quant blocks [block_begin, block_end).
// Parallel-safe: disjoint ranges write disjoint (block, expert) cells.
bool dequant_expert_planes_range(int type_id, const uint8_t* src,
                                 uint64_t block_begin, uint64_t block_end,
                                 size_t d2, const int* experts, int n_experts,
                                 float** out_ptrs);

} // namespace neuralix::kernels