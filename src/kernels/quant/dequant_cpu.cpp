#include "kernels/quant/dequant_cpu.hpp"
#include "runtime/thread_pool.hpp"
#include <cstring>
#include <cmath>

namespace neuralix::kernels {

namespace {
constexpr size_t QK_K = 256;

inline int8_t codebook(int nib) { return kIQ4NLCodebook[nib & 0xF]; }

// 6-bit scale/min unpacking — verbatim from ggml-quants.c get_scale_min_k4
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
} // namespace

const int8_t kIQ4NLCodebook[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
      1,   13,   25,  38,  53,  69,  89, 113,
};

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exp  = (h >> 10) & 0x1F;
    const uint32_t man  = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;                     // ±0
        } else {
            // Subnormal: value = man * 2^-24. Shift man until the implicit-1
            // bit (0x400) appears: man = m_norm * 2^-k with m_norm in [2^10, 2^11),
            // so value = 1.xxx * 2^(10-k-24) and the biased exponent field is
            // 127 + (10-k) - 24 = 113 - k. Mantissa carries the low 10 bits.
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
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

QuantLayout quant_layout(int type_id) {
    switch (type_id) {
        case 0:  return {4, 1};      // F32
        case 1:  return {2, 1};      // F16
        case 8:  return {34, 32};    // Q8_0
        case 12: return {144, 256};  // Q4_K
        case 13: return {176, 256};  // Q5_K
        case 14: return {210, 256};  // Q6_K
        case 20: return {18, 32};    // IQ4_NL
        case 23: return {136, 256};  // IQ4_XS
        case 30: return {2, 1};      // BF16
        default: return {0, 0};
    }
}

bool dequant_q8_0(const uint8_t* src, float* dst, size_t n) {
    if (n == 0) return false;
    if (n % 32 != 0) return false;
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t d16;
        std::memcpy(&d16, blk, 2);
        const float d = fp16_to_fp32(d16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* y = dst + b * 32;
        for (int j = 0; j < 32; ++j) y[j] = (float)qs[j] * d;
    }
    return true;
}

bool dequant_iq4_nl(const uint8_t* src, float* dst, size_t n) {
    if (n == 0) return false;
    if (n % 32 != 0) return false;
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* blk = src + b * 18;
        uint16_t d16;
        std::memcpy(&d16, blk, 2);
        const float d = fp16_to_fp32(d16);
        const uint8_t* qs = blk + 2;
        float* y = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * (float)codebook(qs[j] & 0xF);
            y[j + 16] = d * (float)codebook(qs[j] >> 4);
        }
    }
    return true;
}

bool dequant_iq4_xs(const uint8_t* src, float* dst, size_t n) {
    if (n == 0) return false;
    if (n % QK_K != 0) return false;
    for (size_t b = 0; b < n / QK_K; ++b) {
        dequant_iq4_xs_block(src + b * 136, dst + b * QK_K);
    }
    return true;
}

// M5.9 P0-a: single-block IQ4_XS decode (extracted verbatim from the loop
// body so full-tensor and expert-plane paths share ONE code path —
// bit-exactness by construction).
void dequant_iq4_xs_block(const uint8_t* blk, float* y) {
    uint16_t d16, scales_h;
    std::memcpy(&d16, blk, 2);
    std::memcpy(&scales_h, blk + 2, 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    const float d = fp16_to_fp32(d16);
    for (int ib = 0; ib < 8; ++ib) {  // QK_K/32 sub-blocks
        const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xF) |
                       (((scales_h >> 2 * ib) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t* q = qs + ib * 16;
        float* yy = y + ib * 32;
        for (int j = 0; j < 16; ++j) {
            yy[j]      = dl * (float)codebook(q[j] & 0xF);
            yy[j + 16] = dl * (float)codebook(q[j] >> 4);
        }
    }
}

bool dequant_q4_k(const uint8_t* src, float* dst, size_t n) {
    if (n == 0) return false;
    if (n % QK_K != 0) return false;
    for (size_t b = 0; b < n / QK_K; ++b) {
        dequant_q4_k_block(src + b * 144, dst + b * QK_K);
    }
    return true;
}

// M5.9 P0-a: single-block Q4_K decode (verbatim extraction, same rationale
// as dequant_iq4_xs_block).
void dequant_q4_k_block(const uint8_t* blk, float* y) {
    uint16_t d16, dmin16;
    std::memcpy(&d16, blk, 2);
    std::memcpy(&dmin16, blk + 2, 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    const float d = fp16_to_fp32(d16);
    const float min = fp16_to_fp32(dmin16);
    int is = 0;
    for (size_t j = 0; j < QK_K; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = min * (float)m;
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * (float)sc;
        const float m2 = min * (float)m;
        for (int l = 0; l < 32; ++l) y[l]      = d1 * (float)(q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) y[l + 32] = d2 * (float)(q[l] >> 4) - m2;
        q += 32;
        is += 2;
        y += 64;
    }
}

bool dequant_q5_k(const uint8_t* src, float* dst, size_t n) {
    if (n == 0) return false;
    if (n % QK_K != 0) return false;
    for (size_t b = 0; b < n / QK_K; ++b) {
        const uint8_t* blk = src + b * 176;
        uint16_t d16, dmin16;
        std::memcpy(&d16, blk, 2);
        std::memcpy(&dmin16, blk + 2, 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const float d = fp16_to_fp32(d16);
        const float min = fp16_to_fp32(dmin16);
        float* y = dst + b * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (size_t j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, sc, m);
            const float d1 = d * (float)sc;
            const float m1 = min * (float)m;
            get_scale_min_k4(is + 1, scales, sc, m);
            const float d2 = d * (float)sc;
            const float m2 = min * (float)m;
            for (int l = 0; l < 32; ++l)
                y[l] = d1 * (float)((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l)
                y[l + 32] = d2 * (float)((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
            y += 64;
        }
    }
    return true;
}

bool dequant_q6_k(const uint8_t* src, float* dst, size_t n) {
    if (n == 0) return false;
    if (n % QK_K != 0) return false;
    for (size_t b = 0; b < n / QK_K; ++b) {
        const uint8_t* blk = src + b * 210;
        // Struct declaration order = memory/file order (ggml-common.h):
        // ql[128] @0, qh[64] @128, scales[16] @192, d @208
        const uint8_t* ql = blk + 0;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t d16;
        std::memcpy(&d16, blk + 208, 2);
        const float d = fp16_to_fp32(d16);
        float* y = dst + b * QK_K;
        for (size_t nblk = 0; nblk < QK_K; nblk += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l]      = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return true;
}

bool dequant_bf16(const uint8_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t f;
        std::memcpy(&f, src + i * 2, 2);
        f <<= 16;  // bf16 = top 16 bits of f32
        std::memcpy(dst + i, &f, 4);
    }
    return true;
}

bool dequant_f16(const uint8_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, src + i * 2, 2);
        dst[i] = fp16_to_fp32(h);
    }
    return true;
}

bool dequant_f32(const uint8_t* src, float* dst, size_t n) {
    std::memcpy(dst, src, n * 4);
    return true;
}

bool dequant_row(int type_id, const uint8_t* src, float* dst, size_t n_weights) {
    switch (type_id) {
        case 0:  return dequant_f32(src, dst, n_weights);
        case 1:  return dequant_f16(src, dst, n_weights);
        case 8:  return dequant_q8_0(src, dst, n_weights);
        case 12: return dequant_q4_k(src, dst, n_weights);
        case 13: return dequant_q5_k(src, dst, n_weights);
        case 14: return dequant_q6_k(src, dst, n_weights);
        case 20: return dequant_iq4_nl(src, dst, n_weights);
        case 23: return dequant_iq4_xs(src, dst, n_weights);
        case 30: return dequant_bf16(src, dst, n_weights);
        default: return false;
    }
}

// M6.5: parallel block-range dequant. Blocks are independent and write
// disjoint 256-float slices, so any static split is bitwise-identical to
// the sequential loop (same per-block decoder). f32 is a single memcpy —
// parallelizing it would only add chunk overhead, so it stays sequential.
bool dequant_row_parallel(int type_id, const uint8_t* src, float* dst,
                          size_t n_weights) {
    if (type_id == 0) return dequant_f32(src, dst, n_weights);
    const QuantLayout lay = quant_layout(type_id);
    if (lay.block_bytes == 0 || n_weights == 0 || n_weights % lay.block_weights != 0) {
        return false;
    }
    const uint64_t blocks = n_weights / lay.block_weights;
    // Chunk = blocks/(pool*4) rounded up to 256 blocks (amortizes the
    // per-chunk pool handshake); static split => deterministic contents.
    const uint32_t T = runtime::pool().size();
    uint64_t chunk = (blocks + T * 4 - 1) / (T * 4);
    chunk = ((chunk + 255) / 256) * 256;
    if (chunk == 0) chunk = 256;
    runtime::pool().parallel_for(0, blocks, chunk, [&](uint64_t b, uint64_t /*e*/) {
        const uint8_t* s = src + b * lay.block_bytes;
        float* d = dst + b * lay.block_weights;
        switch (type_id) {
            case 1:  dequant_f16(s, d, lay.block_weights); break;
            case 8:  dequant_q8_0(s, d, lay.block_weights); break;
            case 12: dequant_q4_k(s, d, lay.block_weights); break;
            case 13: dequant_q5_k(s, d, lay.block_weights); break;
            case 14: dequant_q6_k(s, d, lay.block_weights); break;
            case 20: dequant_iq4_nl(s, d, lay.block_weights); break;
            case 23: dequant_iq4_xs(s, d, lay.block_weights); break;
            case 30: dequant_bf16(s, d, lay.block_weights); break;
            default: break;
        }
    });
    return true;
}

// M5.9 P0-a: strided single-expert-plane dequant. Each quant block covers
// 256 consecutive linear weights == one (i,f) row across all d2=256 experts,
// so plane[i*d1+f] is just element `expert` of block (i*d1+f). We run the
// SHARED block decoders (bit-exact by construction) and keep 1 of 256 floats:
// reads ~140 MB of mmap per plane, writes 4 MB — vs the old path's 1 GB FP32
// materialization + LRU churn + swap.
bool dequant_expert_plane(int type_id, const uint8_t* src, size_t d0, size_t d1,
                          size_t d2, int expert, float* out) {
    if (d2 != QK_K) return false;                 // block-per-(i,f)-row mapping
    if (expert < 0 || static_cast<size_t>(expert) >= d2) return false;
    if (!out) return false;
    const size_t blocks = d0 * d1;
    float tmp[QK_K];
    if (type_id == 23) { // IQ4_XS
        for (size_t b = 0; b < blocks; ++b) {
            dequant_iq4_xs_block(src + b * 136, tmp);
            out[b] = tmp[static_cast<size_t>(expert)];
        }
        return true;
    }
    if (type_id == 12) { // Q4_K
        for (size_t b = 0; b < blocks; ++b) {
            dequant_q4_k_block(src + b * 144, tmp);
            out[b] = tmp[static_cast<size_t>(expert)];
        }
        return true;
    }
    return false; // unsupported type for the plane path
}

// M5.9 P0-a4: grouped multi-expert decode. One pass over the quant blocks,
// plucking element `e` for EVERY requested expert from each decoded block —
// 8 routed experts cost 1 scan of 145MB instead of 8. Block-range variant
// makes parallel execution trivially safe (disjoint blocks -> disjoint
// (block, expert) cells; contents bitwise identical for any split).
bool dequant_expert_planes_range(int type_id, const uint8_t* src,
                                 uint64_t block_begin, uint64_t block_end,
                                 size_t d2, const int* experts, int n_experts,
                                 float** out_ptrs) {
    if (d2 != QK_K) return false;                 // block-per-(i,f)-row mapping
    if (!src || !experts || !out_ptrs || n_experts <= 0) return false;
    for (int j = 0; j < n_experts; ++j) {
        if (experts[j] < 0 || static_cast<size_t>(experts[j]) >= d2 || !out_ptrs[j]) {
            return false;
        }
    }
    float tmp[QK_K];
    const size_t bb = (type_id == 23) ? 136 : (type_id == 12) ? 144 : 0;
    if (bb == 0) return false; // unsupported type for the plane path
    for (uint64_t b = block_begin; b < block_end; ++b) {
        const uint8_t* blk = src + b * bb;
        if (type_id == 23) dequant_iq4_xs_block(blk, tmp);
        else                dequant_q4_k_block(blk, tmp);
        for (int j = 0; j < n_experts; ++j) {
            out_ptrs[j][b] = tmp[static_cast<size_t>(experts[j])];
        }
    }
    return true;
}

bool dequant_expert_planes(int type_id, const uint8_t* src, size_t d0, size_t d1,
                           size_t d2, const int* experts, int n_experts,
                           float** out_ptrs) {
    return dequant_expert_planes_range(type_id, src, 0, (uint64_t)d0 * d1, d2,
                                       experts, n_experts, out_ptrs);
}

} // namespace neuralix::kernels