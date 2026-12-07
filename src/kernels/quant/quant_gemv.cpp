// Quantized-weight GEMV (v1, single-threaded, deterministic).
//
// out[o] = sum_k x[k] * W[k*C + o] computed directly on GGUF quantized blocks:
// each block is decoded ONCE by the SHARED decoders from dequant_cpu.cpp into
// a small stack buffer, then FMAd into the output columns covered by that
// block's linear weight range. No FP32 materialization of W.
//
// Reduction order: blocks in storage order, within a block in linear order
// (k*C+o ascending) — fully deterministic, no atomics, single-threaded.
#include "kernels/quant/quant_gemv.hpp"
#include "kernels/quant/dequant_cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace neuralix::kernels {

namespace {

// Largest per-block decode buffer: K-quant types decode to QK_K = 256 floats;
// Q8_0/IQ4_NL to 32; BF16 chunks are capped at the same 256. Stack-only.
constexpr size_t kDecodeBufFloats = 256;

// Decode EXACTLY ONE block of a quant type into y (caller must provide room
// for quant_layout(type).block_weights floats). Shares dequant_cpu.cpp's
// decoders verbatim so the GEMV consumes the identical byte layout.
bool decode_one_block(int type_id, const uint8_t* blk, float* y) {
    switch (type_id) {
        case 8:  return dequant_q8_0(blk, y, 32);            // 34 B  -> 32 floats
        case 12: dequant_q4_k_block(blk, y); return true;    // 144 B -> 256 floats
        case 13: return dequant_q5_k(blk, y, 256);           // 176 B -> 256 floats
        case 14: return dequant_q6_k(blk, y, 256);           // 210 B -> 256 floats
        case 20: return dequant_iq4_nl(blk, y, 32);          // 18 B  -> 32 floats (kIQ4NLCodebook)
        case 23: dequant_iq4_xs_block(blk, y); return true;  // 136 B -> 256 floats
        default: return false;
    }
}

// Accumulate one decoded chunk: y[0..n) are the dequantized values of linear
// weights [pos, pos+n). (k,o) walk the row-major linear order with NO
// per-element division; the cursor is carried across chunks, so the whole
// reduction is one fixed ascending pass = deterministic.
inline void accumulate_chunk(float* out, size_t C, const float* x,
                             size_t& k, size_t& o,
                             const float* y, size_t n) {
    for (size_t j = 0; j < n; ++j) {
        out[o] += x[k] * y[j];
        if (++o == C) { o = 0; ++k; }
    }
}

} // namespace

bool quant_gemv(int type_id, const uint8_t* w, size_t K, size_t C,
                const float* x, float* out) {
    if (!x || !out) return false;
    if (C == 0) return true;
    if (K == 0) {
        std::memset(out, 0, C * sizeof(float));
        return true;
    }
    if (K > SIZE_MAX / C) return false;  // K*C overflow guard
    const size_t total = K * C;
    if (!w) return false;

    // Type whitelist: exactly the GEMV-supported types. Everything else
    // (unknown ids, F32/F16 which the caller serves from its FP32 fallback)
    // returns false.
    switch (type_id) {
        case 8: case 12: case 13: case 14: case 20: case 23: case 30: break;
        default: return false;
    }

    const QuantLayout lay = quant_layout(type_id);
    if (lay.block_bytes == 0 || lay.block_weights == 0) return false;
    if (total % lay.block_weights != 0) return false;  // partial blocks -> fallback
    if (lay.block_weights > kDecodeBufFloats) return false;  // defensive

    std::memset(out, 0, C * sizeof(float));

    float y[kDecodeBufFloats];

    if (type_id == 30) {
        // BF16: 1 weight per 2-byte block. Decode in 256-weight chunks.
        size_t k = 0, o = 0;
        for (size_t s = 0; s < total; s += kDecodeBufFloats) {
            const size_t n = std::min(kDecodeBufFloats, total - s);
            if (!dequant_bf16(w + s * 2, y, n)) return false;
            accumulate_chunk(out, C, x, k, o, y, n);
        }
        return true;
    }

    const size_t bw = lay.block_weights;
    const size_t blocks = total / bw;
    size_t k = 0, o = 0;
    for (size_t b = 0; b < blocks; ++b) {
        if (!decode_one_block(type_id, w + b * lay.block_bytes, y)) return false;
        accumulate_chunk(out, C, x, k, o, y, bw);
    }
    return true;
}

} // namespace neuralix::kernels