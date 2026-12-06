// M6.3: fused MoE kernel verification.
//  1. Lane decoders (iq4_xs/q4_k) BITWISE vs CPU block dequant, all 256
//     lanes, random + real-model blocks.
//  2. Fused MoE (gate/up -> silu -> down, weighted) vs a CPU reference
//     computed from the same quantized bytes — synthetic tiny geometry
//     (always) + real blk.0 expert tensors (NEURALIX_TEST_GGUF env-gated).
//     Relative tolerance (FMA contraction + __expf in silu); determinism
//     checked by repeat-launch bitwise equality.
// Built with hipcc (excluded from CMake).
#include "kernels/gpu/hip_moe.hpp"
#include "kernels/quant/dequant_cpu.hpp"
#include "gguf/gguf_parser.hpp"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

#define CHECK_HIP(call)                                                        \
    do {                                                                       \
        hipError_t err = (call);                                               \
        if (err != hipSuccess) {                                               \
            std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, \
                         hipGetErrorString(err));                              \
            return 1;                                                          \
        }                                                                      \
    } while (0)

namespace {

int g_fails = 0;

uint16_t finite_fp16(std::mt19937& rng) {
    for (int t = 0; t < 64; ++t) {
        uint32_t r = rng() & 0xFFFF;
        uint32_t e = (r >> 10) & 0x1F;
        if (e == 0 || e == 31) continue;
        return static_cast<uint16_t>(r);
    }
    return 0x3C00;
}

// ---- lane decoder tests ----------------------------------------------------

__global__ void lane_decode_kernel(const uint8_t* src, float* out, int nblocks,
                                   int is_iq4) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = nblocks * 256;
    if (idx >= total) return;
    const int b = idx >> 8;
    const int lane = idx & 255;
    const uint8_t* blk = src + (size_t)b * (is_iq4 ? 136 : 144);
    out[idx] = is_iq4 ? neuralix::kernels::dev_decode_iq4_xs_lane(blk, lane)
                      : neuralix::kernels::dev_decode_q4_k_lane(blk, lane);
}

template <int BLOCK_BYTES, bool IQ4>
int test_lane_dequant(const char* name, const uint8_t* real_src, size_t real_blocks) {
    std::printf("Test: %s lane decode (GPU vs CPU block, bitwise, all 256 lanes)... ",
                name);
    std::fflush(stdout);
    std::mt19937 rng(11);

    std::vector<uint8_t> blocks;
    if (real_src && real_blocks > 0) {
        size_t n = real_blocks < 4096 ? real_blocks : 4096;
        blocks.assign(real_src, real_src + n * BLOCK_BYTES);
    } else {
        const size_t n = 512;
        blocks.resize(n * BLOCK_BYTES);
        for (size_t b = 0; b < n; ++b) {
            for (int i = 0; i < BLOCK_BYTES; ++i)
                blocks[b * BLOCK_BYTES + i] = static_cast<uint8_t>(rng());
            uint16_t h = finite_fp16(rng);
            std::memcpy(&blocks[b * BLOCK_BYTES], &h, 2);
            if (BLOCK_BYTES >= 144) {
                h = finite_fp16(rng);
                std::memcpy(&blocks[b * BLOCK_BYTES + 2], &h, 2);
            }
        }
    }
    const size_t nblocks = blocks.size() / BLOCK_BYTES;

    std::vector<float> gpu(nblocks * 256, 1.0f);
    uint8_t* ds; float* dd;
    CHECK_HIP(hipMalloc((void**)&ds, blocks.size()));
    CHECK_HIP(hipMalloc((void**)&dd, nblocks * 256 * 4));
    CHECK_HIP(hipMemcpy(ds, blocks.data(), blocks.size(), hipMemcpyHostToDevice));
    lane_decode_kernel<<<(int)((nblocks * 256 + 255) / 256), 256>>>(
        ds, dd, (int)nblocks, IQ4 ? 1 : 0);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(gpu.data(), dd, nblocks * 256 * 4, hipMemcpyDeviceToHost));

    int bad = 0;
    std::vector<float> cpu_blk(256);
    for (size_t b = 0; b < nblocks; ++b) {
        const uint8_t* blk = blocks.data() + b * BLOCK_BYTES;
        if (IQ4) neuralix::kernels::dequant_iq4_xs_block(blk, cpu_blk.data());
        else     neuralix::kernels::dequant_q4_k_block(blk, cpu_blk.data());
        for (int lane = 0; lane < 256; ++lane) {
            if (gpu[b * 256 + lane] != cpu_blk[lane]) ++bad;
        }
    }
    CHECK_HIP(hipFree(ds)); CHECK_HIP(hipFree(dd));
    std::printf("%s (%zdB blocks, %d bad)\n", bad == 0 ? "PASSED" : "FAILED",
                nblocks, bad);
    g_fails += (bad != 0);
    return 0;
}

// ---- fused MoE tests -------------------------------------------------------

// CPU reference from the same quantized bytes. Each block is dequantized
// ONCE and all K expert lanes extracted from it (result identical to a
// per-(s,i,f) re-dequant; just Kx fewer block decodes).
void cpu_moe_reference(const float* x, const uint8_t* gate_q, const uint8_t* up_q,
                       const uint8_t* down_q, const int* sel, const float* sel_w,
                       float* out, int n_embd, int ffn, int K) {
    std::vector<float> g_acc(K * ffn, 0.0f), u_acc(K * ffn, 0.0f);
    std::vector<float> blk(512); // gate block | up block (each 256 floats)
    for (int i = 0; i < n_embd; ++i) {
        for (int f = 0; f < ffn; ++f) {
            const size_t p = (size_t)i * ffn + f;
            neuralix::kernels::dequant_iq4_xs_block(gate_q + p * 136, blk.data());
            neuralix::kernels::dequant_iq4_xs_block(up_q + p * 136, blk.data() + 256);
            for (int s = 0; s < K; ++s) {
                g_acc[(size_t)s * ffn + f] += x[i] * blk[sel[s]];
                u_acc[(size_t)s * ffn + f] += x[i] * blk[256 + sel[s]];
            }
        }
    }
    std::vector<float> h(K * ffn);
    for (size_t j = 0; j < h.size(); ++j) {
        const float g = g_acc[j], u = u_acc[j];
        h[j] = g / (1.0f + std::exp(-g)) * u;
    }
    for (int o = 0; o < n_embd; ++o) {
        float acc = 0.0f;
        for (int f = 0; f < ffn; ++f) {
            neuralix::kernels::dequant_q4_k_block(
                down_q + ((size_t)f * n_embd + o) * 144, blk.data());
            for (int s = 0; s < K; ++s) {
                acc += sel_w[s] * h[(size_t)s * ffn + f] * blk[sel[s]];
            }
        }
        out[o] = acc;
    }
}

int test_fused_moe(const char* name, int n_embd, int ffn, const uint8_t* real_gate,
                   const uint8_t* real_up, const uint8_t* real_down,
                   size_t real_blocks_needed) {
    std::printf("Test: fused MoE vs CPU reference (%s)... ", name);
    std::fflush(stdout);
    std::mt19937 rng(23);
    const int K = 3;
    const size_t nblocks = (size_t)n_embd * ffn;

    std::vector<uint8_t> gate_q, up_q, down_q;
    if (real_gate && real_blocks_needed >= nblocks) {
        gate_q.assign(real_gate, real_gate + nblocks * 136);
        up_q.assign(real_up, real_up + nblocks * 136);
        down_q.assign(real_down, real_down + nblocks * 144);
    } else {
        gate_q.resize(nblocks * 136);
        up_q.resize(nblocks * 136);
        down_q.resize(nblocks * 144);
        for (size_t i = 0; i < gate_q.size(); ++i) gate_q[i] = (uint8_t)rng();
        for (size_t i = 0; i < up_q.size(); ++i) up_q[i] = (uint8_t)rng();
        for (size_t i = 0; i < down_q.size(); ++i) down_q[i] = (uint8_t)rng();
        // finite fp16 headers per block
        for (size_t b = 0; b < nblocks; ++b) {
            uint16_t h = finite_fp16(rng);
            std::memcpy(&gate_q[b * 136], &h, 2);
            std::memcpy(&up_q[b * 136], &h, 2);
            h = finite_fp16(rng);
            std::memcpy(&down_q[b * 144], &h, 2);
            h = finite_fp16(rng);
            std::memcpy(&down_q[b * 144 + 2], &h, 2);
        }
    }

    std::vector<float> x(n_embd), sel_w(K);
    for (auto& v : x) v = (float)((int)(rng() % 2000) - 1000) / 500.0f;
    for (auto& v : sel_w) v = 0.2f + (float)(rng() % 100) / 500.0f;
    std::vector<int> sel(K);
    for (int s = 0; s < K; ++s) sel[s] = (int)(rng() % 256);

    // device buffers
    float *dx, *dout, *dh;
    uint8_t *dg, *du, *dd;
    int* dsel; float* dselw;
    CHECK_HIP(hipMalloc((void**)&dx, n_embd * 4));
    CHECK_HIP(hipMalloc((void**)&dout, n_embd * 4));
    CHECK_HIP(hipMalloc((void**)&dh, (size_t)K * ffn * 4));
    CHECK_HIP(hipMalloc((void**)&dg, gate_q.size()));
    CHECK_HIP(hipMalloc((void**)&du, up_q.size()));
    CHECK_HIP(hipMalloc((void**)&dd, down_q.size()));
    CHECK_HIP(hipMalloc((void**)&dsel, K * 4));
    CHECK_HIP(hipMalloc((void**)&dselw, K * 4));
    CHECK_HIP(hipMemcpy(dx, x.data(), n_embd * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dg, gate_q.data(), gate_q.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(du, up_q.data(), up_q.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dd, down_q.data(), down_q.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsel, sel.data(), K * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dselw, sel_w.data(), K * 4, hipMemcpyHostToDevice));

    neuralix::kernels::hip_moe_ffn(dx, dg, du, dd, dsel, dselw, dh, dout,
                                   n_embd, ffn, K);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> gpu_out(n_embd);
    CHECK_HIP(hipMemcpy(gpu_out.data(), dout, n_embd * 4, hipMemcpyDeviceToHost));

    // determinism: second launch bitwise-identical
    std::vector<float> gpu_out2(n_embd, 0.0f);
    CHECK_HIP(hipMemcpy(dout, gpu_out2.data(), n_embd * 4, hipMemcpyHostToDevice));
    neuralix::kernels::hip_moe_ffn(dx, dg, du, dd, dsel, dselw, dh, dout,
                                   n_embd, ffn, K);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(gpu_out2.data(), dout, n_embd * 4, hipMemcpyDeviceToHost));
    for (int o = 0; o < n_embd; ++o)
        if (gpu_out[o] != gpu_out2[o]) {
            std::printf("FAILED (nondeterministic at o=%d)\n", o);
            return 1;
        }

    std::vector<float> ref(n_embd);
    cpu_moe_reference(x.data(), gate_q.data(), up_q.data(), down_q.data(),
                      sel.data(), sel_w.data(), ref.data(), n_embd, ffn, K);

    // Error metric robust to cancellation: |diff| <= atol + rtol*|ref| with
    // atol tied to the OUTPUT SCALE (max|ref|), not to per-element |ref|.
    // Pure per-element relative error explodes on near-zero outputs where
    // FMA-contraction/silu-precision noise is unavoidable and meaningless.
    double max_abs_ref = 0.0, max_abs_diff = 0.0;
    for (int o = 0; o < n_embd; ++o) {
        max_abs_ref = std::max(max_abs_ref, std::fabs((double)ref[o]));
        max_abs_diff = std::max(max_abs_diff, std::fabs((double)gpu_out[o] - ref[o]));
    }
    const double scale = max_abs_ref > 0.0 ? max_abs_ref : 1.0;
    const double worst = max_abs_diff / scale; // normalized worst error
    int bad = 0;
    for (int o = 0; o < n_embd; ++o) {
        const double diff = std::fabs((double)gpu_out[o] - ref[o]);
        if (diff > 1e-4 * scale + 1e-3 * std::fabs((double)ref[o])) ++bad;
    }
    std::printf("[max|ref|=%.4g max|diff|=%.4g norm=%.3g] ", max_abs_ref,
                max_abs_diff, worst);
    CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dout)); CHECK_HIP(hipFree(dh));
    CHECK_HIP(hipFree(dg)); CHECK_HIP(hipFree(du)); CHECK_HIP(hipFree(dd));
    CHECK_HIP(hipFree(dsel)); CHECK_HIP(hipFree(dselw));
    std::printf("%s\n", bad == 0 ? "PASSED" : "FAILED");
    g_fails += (bad != 0);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== hip_moe verification ===\n");

    // Lane decoders: synthetic first.
    if (test_lane_dequant<136, true>("IQ4_XS", nullptr, 0)) return 1;
    if (test_lane_dequant<144, false>("Q4_K", nullptr, 0)) return 1;

    // Synthetic fused MoE (tiny: 64x32).
    if (test_fused_moe("synthetic 64x32", 64, 32, nullptr, nullptr, nullptr, 0))
        return 1;

    // Real-model sections.
    const char* env = std::getenv("NEURALIX_TEST_GGUF");
    const char* path = (argc > 1) ? argv[1] : env;
    if (path && *path) {
        auto r = neuralix::gguf::GGUFParser::parse_file(path);
        if (!r.has_value()) {
            std::printf("real model: parse failed — SKIPPED\n");
            return g_fails ? 1 : 0;
        }
        auto& file = r.value();
        const neuralix::gguf::TensorInfo* tg = nullptr;
        const neuralix::gguf::TensorInfo* tu = nullptr;
        const neuralix::gguf::TensorInfo* td = nullptr;
        for (const auto& t : file.tensors) {
            if (t.name == "blk.0.ffn_gate_exps.weight") tg = &t;
            if (t.name == "blk.0.ffn_up_exps.weight") tu = &t;
            if (t.name == "blk.0.ffn_down_exps.weight") td = &t;
        }
        if (tg && tu && td) {
            auto sg = file.get_tensor_data(*tg);
            auto su = file.get_tensor_data(*tu);
            auto sd = file.get_tensor_data(*td);
            size_t need = (size_t)2048 * 512; // full blk.0 geometry
            if (sg.size() >= need * 136 && su.size() >= need * 136 &&
                sd.size() >= need * 144) {
                // Lane decoders on real bytes (first 4096 blocks).
                if (test_lane_dequant<136, true>("IQ4_XS real", sg.data(), 4096))
                    return 1;
                if (test_lane_dequant<144, false>("Q4_K real", sd.data(), 4096))
                    return 1;
                // Full fused MoE on real blk.0 tensors (2048x512: ~1.7 GB of
                // host copies for the CPU reference — one-time, slow but OK).
                if (test_fused_moe("real blk.0 2048x512", 2048, 512,
                                   sg.data(), su.data(), sd.data(), need))
                    return 1;
            } else {
                std::printf("real model: expert tensors too small — SKIPPED\n");
            }
        } else {
            std::printf("real model: blk.0 expert tensors absent — SKIPPED\n");
        }
    } else {
        std::printf("real model sections... SKIPPED (set NEURALIX_TEST_GGUF)\n");
    }

    std::printf(g_fails ? "\n=== FAILED ===\n" : "\n=== ALL PASSED ===\n");
    return g_fails ? 1 : 0;
}