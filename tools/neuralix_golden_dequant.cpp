// Golden dequant comparison: NeuraliX CPU dequant vs llama.cpp ggml's own
// dequantize_row_* on REAL model bytes — bit-exact float comparison.
// Standalone tool: compiled against the prebuilt libggml.a (not in CMake).
//
// Build (see repo docs): compile against prebuilt libggml.a from llama.cpp.
// Standalone tool: not part of the CMake build (see CMakeLists filter).
#include "kernels/quant/dequant_cpu.hpp"
#include "gguf/gguf_parser.hpp"
#include <iostream>
#include <vector>
#include <cstring>
#include <string>
#include <cmath>

using namespace neuralix;

// llama.cpp signatures (ggml-quants.c) — block types are void* here since
// we only need the ABI: (const void* blocks, float* out, int64_t k)
extern "C" {
void dequantize_row_q8_0(const void* x, float* y, int64_t k);
void dequantize_row_iq4_nl(const void* x, float* y, int64_t k);
void dequantize_row_iq4_xs(const void* x, float* y, int64_t k);
}
extern "C" {
void dequantize_row_q4_K(const void* x, float* y, int64_t k);
void dequantize_row_q5_K(const void* x, float* y, int64_t k);
void dequantize_row_q6_K(const void* x, float* y, int64_t k);
}
// Plain-type row converters (ggml.c, exported from libggml)
extern "C" {
void ggml_fp16_to_fp32_row(const void* x, float* y, int64_t k);
void ggml_bf16_to_fp32_row(const void* x, float* y, int64_t k);
}

// F32 needs no conversion; local identity reference
static void ref_f32_row(const void* x, float* y, int64_t k) {
    std::memcpy(y, x, (size_t)k * 4);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: golden_dequant <model.gguf> [weights_per_tensor=8192]\n";
        return 2;
    }
    const size_t k = argc > 2 ? std::stoull(argv[2]) : 8192;  // multiple of 256
    
    auto file = gguf::GGUFParser::parse_file(argv[1]);
    if (!file.has_value()) {
        std::cerr << "parse error: " << file.error().message << "\n";
        return 1;
    }
    auto& f = file.value();
    
    // One representative tensor per supported type, found by scanning
    struct Probe { int type; const char* name; void (*ref)(const void*, float*, int64_t); };
    const Probe probes[] = {
        {0,  "F32", ref_f32_row}, {1, "F16", ggml_fp16_to_fp32_row},
        {8, "Q8_0", dequantize_row_q8_0},
        {12, "Q4_K", dequantize_row_q4_K}, {13, "Q5_K", dequantize_row_q5_K},
        {14, "Q6_K", dequantize_row_q6_K}, {20, "IQ4_NL", dequantize_row_iq4_nl},
        {23, "IQ4_XS", dequantize_row_iq4_xs}, {30, "BF16", ggml_bf16_to_fp32_row},
    };
    
    int failures = 0, compared = 0;
    for (const auto& p : probes) {
        const gguf::TensorInfo* t = nullptr;
        for (const auto& ti : f.tensors) {
            if ((int)ti.type == p.type && ti.num_elements() >= k) { t = &ti; break; }
        }
        if (!t) { std::cout << p.name << ": no tensor found, SKIPPED\n"; continue; }
        if (!p.ref) { std::cout << p.name << " (" << t->name << "): plain type, no ggml ref — SKIPPED\n"; continue; }
        
        // Round k down to block multiple
        auto layout = kernels::quant_layout(p.type);
        const size_t kk = (k / layout.block_weights) * layout.block_weights;
        
        std::vector<float> mine(kk), ref(kk);
        std::memset(ref.data(), 0, kk * sizeof(float));
        
        auto data = f.get_tensor_data(*t);
        if (!kernels::dequant_row(p.type, data.data(), mine.data(), kk)) {
            std::cout << p.name << " (" << t->name << "): OUR DEQUANT FAILED\n";
            failures++;
            continue;
        }
        p.ref(data.data(), ref.data(), (int64_t)kk);
        
        // Bit-exact comparison (floats incl. signed zeros)
        size_t mismatches = 0;
        size_t first_bad = SIZE_MAX;
        for (size_t i = 0; i < kk; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &mine[i], 4);
            std::memcpy(&b, &ref[i], 4);
            if (a != b) { mismatches++; if (first_bad == SIZE_MAX) first_bad = i; }
        }
        compared++;
        if (mismatches) {
            failures++;
            std::cout << p.name << " (" << t->name << "): MISMATCH " << mismatches
                      << "/" << kk << " (first at " << first_bad << ": mine="
                      << mine[first_bad] << " ref=" << ref[first_bad] << ")\n";
        } else {
            std::cout << p.name << " (" << t->name << "): BIT-EXACT over " << kk << " weights\n";
        }
    }
    
    gguf::GGUFParser::munmap(f.data_ptr, f.data_size);
    std::cout << "\n" << (failures ? "GOLDEN COMPARISON FAILED" : "GOLDEN COMPARISON PASSED")
              << " (" << compared << " types compared, " << failures << " failed)\n";
    return failures ? 1 : 0;
}