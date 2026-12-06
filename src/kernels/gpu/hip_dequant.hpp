// M6.3: HIP dequant kernels for the MoE expert planes — IQ4_XS (136 B/block)
// and Q4_K (144 B/block), transcribed from the CPU references in
// dequant_cpu.cpp (which are verbatim ggml-quants.c). One thread per
// 256-weight block; writes 256 floats. Bitwise-identical to the CPU block
// functions on the same bytes (pure arithmetic, no FMA contraction risk:
// every op is a single mul or a single mul-then-sub with explicit rounding
// points — but the test enforces exact equality anyway).
//
// Built by hipcc; guarded by __HIPCC__ so CPU builds never see it.
#pragma once

#ifdef __HIPCC__

#include <cstdint>
#include <cstring>

#ifdef __HIPCC__
#include <hip/hip_runtime.h> // __forceinline__, device memcpy overload
#endif

namespace neuralix {
namespace kernels {

// Little-endian u16 load (GGUF is LE). Avoids memcpy entirely: unqualified
// memcpy in mixed host/device TUs resolves to the HOST overload on AMD
// hipcc ("reference to __host__ function 'memcpy' in __device__ function").
__device__ __forceinline__ uint16_t dev_load_u16(const uint8_t* b) {
    return (uint16_t)((uint32_t)b[0] | ((uint32_t)b[1] << 8));
}

// fp16 -> fp32, BIT-IDENTICAL transcription of the CPU fp16_to_fp32
// (dequant_cpu.cpp) — integer-domain bit manipulation, no library calls.
// Using __half2float here was the first attempt; the hand-rolled version
// keeps host and device on exactly the same rounding path by construction
// (and avoids the cuda_fp16.h include entirely on the AMD toolchain).
__device__ __forceinline__ float dev_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exp  = (h >> 10) & 0x1F;
    const uint32_t man  = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;                     // ±0
        } else {
            // Subnormal: value = man * 2^-24. Shift man until the implicit-1
            // bit (0x400) appears: biased exponent field is 113 - k.
            int k = 0;
            uint32_t m = man;
            while (!(m & 0x400)) { m <<= 1; k++; }
            f = sign | ((uint32_t)(113 - k) << 23) | ((m & 0x3FF) << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (man << 13); // inf/nan
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    return __builtin_bit_cast(float, f); // C++20; no memcpy anywhere
}

__device__ __forceinline__ int8_t dev_codebook(int nib) {
    // kIQ4NLCodebook — same table as the CPU side (dequant_cpu.cpp).
    constexpr int8_t kIQ4NLCodebook[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
          1,   13,   25,   38,  53,   69,  89, 113,
    };
    return kIQ4NLCodebook[nib & 0xF];
}

// 136 B -> 256 floats. Transcription of dequant_iq4_xs_block.
__device__ __forceinline__ void dev_dequant_iq4_xs_block(const uint8_t* blk,
                                                         float* y) {
    const uint16_t d16 = dev_load_u16(blk);
    const uint16_t scales_h = dev_load_u16(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    const float d = dev_fp16_to_fp32(d16);
    for (int ib = 0; ib < 8; ++ib) { // QK_K/32 sub-blocks
        const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                       (((scales_h >> 2 * ib) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t* q = qs + ib * 16;
        float* yy = y + ib * 32;
        for (int j = 0; j < 16; ++j) {
            yy[j]      = dl * (float)dev_codebook(q[j] & 0xF);
            yy[j + 16] = dl * (float)dev_codebook(q[j] >> 4);
        }
    }
}

// 6-bit scale/min unpacking — verbatim get_scale_min_k4 (ggml-quants.c).
__device__ __forceinline__ void dev_get_scale_min_k4(int j, const uint8_t* q,
                                                      uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// 144 B -> 256 floats. Transcription of dequant_q4_k_block.
__device__ __forceinline__ void dev_dequant_q4_k_block(const uint8_t* blk,
                                                        float* y) {
    const uint16_t d16 = dev_load_u16(blk);
    const uint16_t dmin16 = dev_load_u16(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    const float d = dev_fp16_to_fp32(d16);
    const float min = dev_fp16_to_fp32(dmin16);
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        dev_get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = min * (float)m;
        dev_get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float)sc;
        const float m2 = min * (float)m;
        for (int l = 0; l < 32; ++l) y[l]      = d1 * (float)(q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) y[l + 32] = d2 * (float)(q[l] >> 4) - m2;
        q += 32;
        is += 2;
        y += 64;
    }
}

// Tensor-level entry: n_blocks blocks of `block_bytes`, each producing 256
// floats. Caller sizes out as n_blocks * 256.
__global__ void dequant_iq4_xs_kernel(const uint8_t* __restrict__ src,
                                      float* __restrict__ dst, int n_blocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    dev_dequant_iq4_xs_block(src + (size_t)b * 136, dst + (size_t)b * 256);
}

__global__ void dequant_q4_k_kernel(const uint8_t* __restrict__ src,
                                    float* __restrict__ dst, int n_blocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    dev_dequant_q4_k_block(src + (size_t)b * 144, dst + (size_t)b * 256);
}

// ---------------------------------------------------------------------------
// Single-lane decoders (M6.3): extract ONE expert's weight from an
// interleaved quantization block without materializing all 256 floats.
// Bit-identical to dequant_*_block(...)[lane] by construction (same ops,
// same order per element).
// ---------------------------------------------------------------------------

// lane in [0, 256). Reads only ~10 bytes of the 136/144-byte block.
__device__ __forceinline__ float dev_decode_iq4_xs_lane(const uint8_t* blk,
                                                        int lane) {
    const uint16_t d16 = dev_load_u16(blk);
    const uint16_t scales_h = dev_load_u16(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    const float d = dev_fp16_to_fp32(d16);
    const int ib = lane >> 5;      // sub-block 0..7 (32 weights each)
    const int jj = lane & 31;      // lane within sub-block
    const int ls = ((scales_l[ib >> 1] >> 4 * (ib & 1)) & 0xF) |
                   (((scales_h >> 2 * ib) & 3) << 4);
    const float dl = d * (float)(ls - 32);
    const uint8_t qbyte = qs[ib * 16 + (jj & 15)];
    const int code = (jj < 16) ? (qbyte & 0xF) : (qbyte >> 4);
    return dl * (float)dev_codebook(code);
}

__device__ __forceinline__ float dev_decode_q4_k_lane(const uint8_t* blk,
                                                      int lane) {
    const uint16_t d16 = dev_load_u16(blk);
    const uint16_t dmin16 = dev_load_u16(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    const float d = dev_fp16_to_fp32(d16);
    const float mn = dev_fp16_to_fp32(dmin16);
    const int c = lane >> 6;       // 64-weight chunk 0..3
    const int off = lane & 63;     // position within chunk
    uint8_t sc, m;
    dev_get_scale_min_k4(c * 2, scales, sc, m);
    const float d1 = d * (float)sc;
    const float m1 = mn * (float)m;
    dev_get_scale_min_k4(c * 2 + 1, scales, sc, m);
    const float d2 = d * (float)sc;
    const float m2 = mn * (float)m;
    if (off < 32) {
        return d1 * (float)(q[c * 32 + off] & 0xF) - m1;
    }
    return d2 * (float)(q[c * 32 + off - 32] >> 4) - m2;
}

} // namespace kernels
} // namespace neuralix

#endif // __HIPCC__