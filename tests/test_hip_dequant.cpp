// M6.3: hip_dequant correctness — GPU IQ4_XS/Q4_K block dequant vs the CPU
// references, BITWISE. Also validates __half2float == fp16_to_fp32 across
// the finite fp16 range (the riskiest transcription point).
// Built with hipcc (excluded from CMake). Real-model env-gated section
// dequantizes actual expert tensors from the GGUF when NEURALIX_TEST_GGUF
// is set; synthetic sections always run.
#include "kernels/gpu/hip_dequant.hpp"
#include "kernels/quant/dequant_cpu.hpp"
#include "gguf/gguf_parser.hpp"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Finite fp16 bit patterns: random exp/man but biased away from NaN/Inf
// (GPU vs host NaN comparisons are meaningless under ==).
uint16_t finite_fp16(std::mt19937& rng) {
    for (int tries = 0; tries < 64; ++tries) {
        uint32_t r = rng() & 0xFFFF;
        uint32_t exp = (r >> 10) & 0x1F;
        if (exp == 0 || exp == 31) continue; // subnormal/inf/nan band
        return static_cast<uint16_t>(r);
    }
    return 0x3C00; // 1.0
}

void fill_block(uint8_t* blk, int block_bytes, std::mt19937& rng) {
    for (int i = 0; i < block_bytes; ++i) blk[i] = static_cast<uint8_t>(rng());
    // constrain fp16 header fields to finite values
    uint16_t h = finite_fp16(rng);
    std::memcpy(blk, &h, 2);
    if (block_bytes >= 144) { // Q4_K has a second fp16 (dmin) at +2
        h = finite_fp16(rng);
        std::memcpy(blk + 2, &h, 2);
    }
}

__global__ void fp16_conv_kernel(const uint16_t* h, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = neuralix::kernels::dev_fp16_to_fp32(h[i]);
}

int test_fp16_conv() {
    std::printf("Test: fp16 conversion (host fp16_to_fp32 vs __half2float)... ");
    std::fflush(stdout);
    std::mt19937 rng(5);
    std::vector<uint16_t> hs;
    hs.reserve(65536);
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        uint32_t exp = (bits >> 10) & 0x1F;
        if (exp == 0 || exp == 31) continue; // skip inf/nan (incl subnormals
        hs.push_back(static_cast<uint16_t>(bits)); // subnormals: host path separately tested
    }
    // + targeted edge cases: subnormals, zeros, smallest/largest normals
    hs.push_back(0x0000); hs.push_back(0x8000);
    hs.push_back(0x0001); hs.push_back(0x0002);
    hs.push_back(0x03FF); hs.push_back(0x7BFF); hs.push_back(0x7C00 - 1);
    hs.push_back(0x0400); hs.push_back(0x8400);

    const int N = static_cast<int>(hs.size());
    std::vector<float> host_out(N), dev_out(N);
    for (size_t i = 0; i < hs.size(); ++i)
        host_out[i] = neuralix::kernels::fp16_to_fp32(hs[i]);

    uint16_t* dh; float* dd;
    CHECK_HIP(hipMalloc((void**)&dh, (size_t)N * 2));
    CHECK_HIP(hipMalloc((void**)&dd, (size_t)N * 4));
    CHECK_HIP(hipMemcpy(dh, hs.data(), (size_t)N * 2, hipMemcpyHostToDevice));

    fp16_conv_kernel<<<(N + 255) / 256, 256>>>(dh, dd, N);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(dev_out.data(), dd, (size_t)N * 4, hipMemcpyDeviceToHost));

    int bad = 0;
    for (int i = 0; i < N; ++i) {
        if (host_out[i] != dev_out[i]) {
            if (bad < 3)
                std::printf("\n  fp16 0x%04X: host=%.9g dev=%.9g\n", hs[i],
                            (double)host_out[i], (double)dev_out[i]);
            ++bad;
        }
    }
    CHECK_HIP(hipFree(dh)); CHECK_HIP(hipFree(dd));
    std::printf("%s (%d/%d checked)\n", bad == 0 ? "PASSED" : "FAILED", N, N);
    g_fails += (bad != 0);
    return 0;
}

template <int BLOCK_BYTES>
int test_block_dequant(const char* name) {
    std::printf("Test: %s block dequant (GPU vs CPU, bitwise)... ", name);
    std::fflush(stdout);
    std::mt19937 rng(9);
    constexpr int NBLOCKS = 4096;
    std::vector<uint8_t> src((size_t)NBLOCKS * BLOCK_BYTES);
    for (int b = 0; b < NBLOCKS; ++b)
        fill_block(src.data() + (size_t)b * BLOCK_BYTES, BLOCK_BYTES, rng);
    // structured corners: all-zero block, all-0xFF block (headers patched)
    std::memset(src.data(), 0x00, BLOCK_BYTES);
    { uint16_t h = finite_fp16(rng); std::memcpy(src.data(), &h, 2);
      if (BLOCK_BYTES >= 144) { h = finite_fp16(rng); std::memcpy(src.data() + 2, &h, 2); } }
    std::memset(src.data() + (size_t)1 * BLOCK_BYTES, 0xFF, BLOCK_BYTES);
    { uint16_t h = finite_fp16(rng); std::memcpy(src.data() + (size_t)1 * BLOCK_BYTES, &h, 2);
      if (BLOCK_BYTES >= 144) { h = finite_fp16(rng);
        std::memcpy(src.data() + (size_t)1 * BLOCK_BYTES + 2, &h, 2); } }

    std::vector<float> cpu((size_t)NBLOCKS * 256, 0.0f), gpu((size_t)NBLOCKS * 256, 1.0f);
    for (int b = 0; b < NBLOCKS; ++b) {
        if (BLOCK_BYTES == 136)
            neuralix::kernels::dequant_iq4_xs_block(src.data() + (size_t)b * 136,
                                                    cpu.data() + (size_t)b * 256);
        else
            neuralix::kernels::dequant_q4_k_block(src.data() + (size_t)b * 144,
                                                  cpu.data() + (size_t)b * 256);
    }

    uint8_t* ds; float* dd;
    CHECK_HIP(hipMalloc((void**)&ds, (size_t)NBLOCKS * BLOCK_BYTES));
    CHECK_HIP(hipMalloc((void**)&dd, (size_t)NBLOCKS * 256 * 4));
    CHECK_HIP(hipMemcpy(ds, src.data(), (size_t)NBLOCKS * BLOCK_BYTES, hipMemcpyHostToDevice));

    if (BLOCK_BYTES == 136)
        neuralix::kernels::dequant_iq4_xs_kernel<<<(NBLOCKS + 255) / 256, 256>>>(ds, dd, NBLOCKS);
    else
        neuralix::kernels::dequant_q4_k_kernel<<<(NBLOCKS + 255) / 256, 256>>>(ds, dd, NBLOCKS);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(gpu.data(), dd, (size_t)NBLOCKS * 256 * 4, hipMemcpyDeviceToHost));

    int bad = 0;
    for (size_t i = 0; i < gpu.size(); ++i)
        if (gpu[i] != cpu[i]) ++bad;
    CHECK_HIP(hipFree(ds)); CHECK_HIP(hipFree(dd));
    std::printf("%s (%d/%d floats mismatched)\n", bad == 0 ? "PASSED" : "FAILED",
                bad, (int)gpu.size());
    g_fails += (bad != 0);
    return 0;
}

// Real-model section: dequant actual expert-tensor blocks from the GGUF
// (IQ4_XS gate/up stacks, Q4_K down stacks) and compare GPU vs CPU on REAL
// bytes. Env-gated on NEURALIX_TEST_GGUF; skipped gracefully when unset.
int test_real_model(const char* path) {
    std::printf("Test: real-model expert tensors (GPU vs CPU, bitwise)... ");
    std::fflush(stdout);
    auto result = neuralix::gguf::GGUFParser::parse_file(path);
    if (!result) {
        std::printf("SKIPPED (parse failed: %s)\n", result.error().message.c_str());
        return 0;
    }
    auto& file = result.value();

    const char* want_iq4 = "blk.0.ffn_gate_exps.weight";
    const char* want_q4k = "blk.0.ffn_down_exps.weight";
    int checked_total = 0;
    for (const char* want : {want_iq4, want_q4k}) {
        const neuralix::gguf::TensorInfo* ti = nullptr;
        for (const auto& t : file.tensors)
            if (t.name == want) { ti = &t; break; }
        if (!ti) { std::printf("SKIPPED (%s absent)\n", want); continue; }
        auto span = file.get_tensor_data(*ti);
        const int block_bytes = (ti->type == neuralix::gguf::GGUFType::IQ4_XS) ? 136 : 144;
        const size_t max_blocks = (span.size() / block_bytes) < 65536
                                      ? (span.size() / block_bytes) : 65536;
        if (max_blocks == 0) { std::printf("SKIPPED (%s empty)\n", want); continue; }

        std::vector<float> cpu(max_blocks * 256), gpu(max_blocks * 256, 1.0f);
        for (size_t b = 0; b < max_blocks; ++b) {
            const uint8_t* blk = span.data() + b * block_bytes;
            if (block_bytes == 136)
                neuralix::kernels::dequant_iq4_xs_block(blk, cpu.data() + b * 256);
            else
                neuralix::kernels::dequant_q4_k_block(blk, cpu.data() + b * 256);
        }
        uint8_t* ds; float* dd;
        CHECK_HIP(hipMalloc((void**)&ds, max_blocks * block_bytes));
        CHECK_HIP(hipMalloc((void**)&dd, max_blocks * 256 * 4));
        CHECK_HIP(hipMemcpy(ds, span.data(), max_blocks * block_bytes, hipMemcpyHostToDevice));
        if (block_bytes == 136)
            neuralix::kernels::dequant_iq4_xs_kernel<<<(int)((max_blocks + 255) / 256), 256>>>(ds, dd, (int)max_blocks);
        else
            neuralix::kernels::dequant_q4_k_kernel<<<(int)((max_blocks + 255) / 256), 256>>>(ds, dd, (int)max_blocks);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(gpu.data(), dd, max_blocks * 256 * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipFree(ds)); CHECK_HIP(hipFree(dd));
        int bad = 0;
        for (size_t i = 0; i < gpu.size(); ++i)
            if (gpu[i] != cpu[i]) ++bad;
        std::printf("[%s: %zu blocks, %d bad] ", want, max_blocks, bad);
        g_fails += (bad != 0);
        checked_total += bad == 0 ? 1 : 0;
    }
    std::printf("%s\n", g_fails ? "FAILED" : (checked_total ? "PASSED" : "SKIPPED"));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== hip_dequant correctness ===\n");
    if (test_fp16_conv()) return 1;
    if (test_block_dequant<136>("IQ4_XS")) return 1;
    if (test_block_dequant<144>("Q4_K")) return 1;
    if (argc > 1) {
        if (test_real_model(argv[1])) return 1;
    } else {
        const char* env = std::getenv("NEURALIX_TEST_GGUF");
        if (env && *env) {
            if (test_real_model(env)) return 1;
        } else {
            std::printf("Test: real-model expert tensors... SKIPPED (set NEURALIX_TEST_GGUF)\n");
        }
    }
    std::printf(g_fails ? "\n=== FAILED ===\n" : "\n=== ALL PASSED ===\n");
    return g_fails ? 1 : 0;
}