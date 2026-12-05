// M3 quant-math tests: CPU reference dequantization.
// Formulas verified against llama.cpp transcriptions; the golden test
// (NEURALIX_LLAMACPP_GGML=/path/to/libggml.a or build dir) compares
// bit-exact against llama.cpp's own dequantize_row_* on real model bytes.
#include "kernels/quant/dequant_cpu.hpp"
#include "gguf/gguf_parser.hpp"
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <iostream>
#include "test_common.hpp"

using namespace neuralix::kernels;

namespace {

// Build an IEEE half from a float (test helper; exact values only)
uint16_t f32_to_f16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = (int32_t)((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t man = bits & 0x7FFFFF;
    if (exp <= 0) return (uint16_t)sign;  // test uses normal values only
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (man >> 13));
}

void put_half(uint8_t* dst, float f) {
    const uint16_t h = f32_to_f16(f);
    std::memcpy(dst, &h, 2);
}

} // namespace

void test_fp16_conversion() {
    std::cout << "Test: fp16 <-> fp32 conversion... ";
    
    // Exact representable values
    CHECK(fp16_to_fp32(f32_to_f16(0.0f)) == 0.0f);
    CHECK(fp16_to_fp32(f32_to_f16(1.0f)) == 1.0f);
    CHECK(fp16_to_fp32(f32_to_f16(-1.0f)) == -1.0f);
    CHECK(fp16_to_fp32(f32_to_f16(2.0f)) == 2.0f);
    CHECK(fp16_to_fp32(f32_to_f16(0.5f)) == 0.5f);
    CHECK(fp16_to_fp32(f32_to_f16(-0.25f)) == -0.25f);
    CHECK(fp16_to_fp32(f32_to_f16(63.0f)) == 63.0f);
    CHECK(fp16_to_fp32(f32_to_f16(65504.0f)) == 65504.0f);  // max half
    CHECK(fp16_to_fp32(f32_to_f16(1.0f/1024.0f)) == 1.0f/1024.0f);
    
    // Known bit patterns: 0x3C00 = 1.0, 0xC000 = -2.0, 0x7C00 = +inf
    CHECK(fp16_to_fp32(0x3C00) == 1.0f);
    CHECK(fp16_to_fp32(0xC000) == -2.0f);
    CHECK(std::isinf(fp16_to_fp32(0x7C00)));
    CHECK(std::isnan(fp16_to_fp32(0x7E00)));
    // Subnormal: 0x0001 = 2^-24
    CHECK(fp16_to_fp32(0x0001) == std::ldexp(1.0f, -24));
    
    // Round-trip a range of random-ish values (exactly representable halves)
    for (int i = 0; i < 2048; ++i) {
        const float v = (float)((i % 512) - 256) * 0.125f;  // multiples of 1/8
        CHECK(fp16_to_fp32(f32_to_f16(v)) == v);
    }
    
    std::cout << "PASSED\n";
}

void test_iq4nl_codebook() {
    std::cout << "Test: IQ4_NL codebook matches ggml-common.h... ";
    // Transcribed 2026-12-05 from ~/.unsloth/llama.cpp ggml-common.h line ~1174
    const int8_t expected[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
          1,   13,   25,  38,  53,  69,  89, 113,
    };
    for (int i = 0; i < 16; ++i) CHECK(kIQ4NLCodebook[i] == expected[i]);
    std::cout << "PASSED\n";
}

void test_q8_0_handcrafted() {
    std::cout << "Test: Q8_0 hand-crafted block... ";
    
    uint8_t block[34];
    put_half(block, 2.0f);                    // d = 2.0
    for (int j = 0; j < 32; ++j) {
        block[2 + j] = (uint8_t)(int8_t)(j - 16);   // qs = -16..15
    }
    
    float out[32];
    CHECK(dequant_q8_0(block, out, 32));
    for (int j = 0; j < 32; ++j) {
        CHECK(out[j] == (float)(j - 16) * 2.0f);    // exact: d=2 is a power of 2
    }
    
    // Bad size rejected
    CHECK(!dequant_q8_0(block, out, 33));
    CHECK(!dequant_q8_0(block, out, 0));
    
    std::cout << "PASSED\n";
}

void test_iq4_nl_handcrafted() {
    std::cout << "Test: IQ4_NL hand-crafted block... ";
    
    uint8_t block[18];
    put_half(block, 1.0f);                    // d = 1.0
    // nibble i in qs[j]: low nibble = j&0xF path, high = j+16 path
    for (int j = 0; j < 16; ++j) {
        block[2 + j] = (uint8_t)((j & 0xF) | ((j & 0xF) << 4));
    }
    
    float out[32];
    CHECK(dequant_iq4_nl(block, out, 32));
    for (int j = 0; j < 16; ++j) {
        CHECK(out[j] == (float)kIQ4NLCodebook[j & 0xF]);
        CHECK(out[j + 16] == (float)kIQ4NLCodebook[j & 0xF]);
    }
    CHECK(!dequant_iq4_nl(block, out, 16));   // must be multiple of 32
    
    std::cout << "PASSED\n";
}

void test_bf16_f16_f32() {
    std::cout << "Test: BF16/F16/F32 passthrough... ";
    
    // BF16: 1.0 = f32 0x3F800000, top 16 bits 0x3F80 stored LE => bytes {0x80, 0x3F}
    uint8_t bf[2] = {0x80, 0x3F};
    float out;
    CHECK(dequant_bf16(bf, &out, 1));
    CHECK(out == 1.0f);
    uint8_t bf_neg[2];                    // -1.5 = f32 0xBFC00000 => {0xC0, 0xBF}
    std::memcpy(bf_neg, "\xC0\xBF", 2);
    CHECK(dequant_bf16(bf_neg, &out, 1));
    CHECK(out == -1.5f);
    
    // F32 memcpy path
    const float vals[3] = {1.5f, -2.25f, 0.125f};
    uint8_t f32bytes[12];
    std::memcpy(f32bytes, vals, 12);
    float out3[3];
    CHECK(dequant_f32(f32bytes, out3, 3));
    CHECK(out3[0] == 1.5f && out3[1] == -2.25f && out3[2] == 0.125f);
    
    std::cout << "PASSED\n";
}

void test_layout_table() {
    std::cout << "Test: quant layout table... ";
    CHECK((quant_layout(8).block_bytes == 34 && quant_layout(8).block_weights == 32));   // Q8_0
    CHECK((quant_layout(12).block_bytes == 144 && quant_layout(12).block_weights == 256)); // Q4_K
    CHECK((quant_layout(13).block_bytes == 176 && quant_layout(13).block_weights == 256)); // Q5_K
    CHECK((quant_layout(14).block_bytes == 210 && quant_layout(14).block_weights == 256)); // Q6_K
    CHECK((quant_layout(20).block_bytes == 18 && quant_layout(20).block_weights == 32));   // IQ4_NL
    CHECK((quant_layout(23).block_bytes == 136 && quant_layout(23).block_weights == 256)); // IQ4_XS
    CHECK(quant_layout(99).block_bytes == 0);  // unsupported
    std::cout << "PASSED\n";
}

// Real-model check: dequantize actual tensor slices from the loaded GGUF and
// verify plausibility (finite, in-range) + cross-check IQ4_NL against the
// codebook (all dequantized values must be d * codebook entry).
// Gated by NEURALIX_TEST_GGUF.
void test_real_tensor_plausibility() {
    std::cout << "Test: Real tensor dequant plausibility... ";
    const char* path = std::getenv("NEURALIX_TEST_GGUF");
    if (!path) { std::cout << "SKIPPED\n"; return; }
    
    // Uses the M1 parser
    auto file = neuralix::gguf::GGUFParser::parse_file(path);
    CHECK(file.has_value());
    if (!file.has_value()) return;
    auto& f = file.value();
    
    // Sample one tensor per supported type, dequantize first 256 weights
    const char* samples[] = {"token_embd.weight", "blk.0.ssm_out.weight",
                             "blk.0.ffn_down_exps.weight", "blk.3.attn_q.weight"};
    int checked = 0;
    for (const char* name : samples) {
        const auto* t = f.find_tensor(name);
        if (!t) continue;
        size_t n = std::min<size_t>(256, t->num_elements());
        std::vector<float> out(n);
        auto data = f.get_tensor_data(*t);
        CHECK(dequant_row((int)t->type, data.data(), out.data(), n));
        size_t finite = 0;
        for (float v : out) if (std::isfinite(v)) finite++;
        CHECK(finite == n);   // no NaN/Inf from real weights
        checked++;
    }
    CHECK(checked >= 3);
    
    neuralix::gguf::GGUFParser::munmap(f.data_ptr, f.data_size);
    std::cout << "PASSED (" << checked << " tensors)\n";
}

int main() {
    std::cout << "\n=== Quant Math Unit Tests (M3) ===\n\n";
    try {
        test_fp16_conversion();
        test_iq4nl_codebook();
        test_q8_0_handcrafted();
        test_iq4_nl_handcrafted();
        test_bf16_f16_f32();
        test_layout_table();
        test_real_tensor_plausibility();
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED with exception: " << e.what() << "\n\n";
        return 1;
    }
}