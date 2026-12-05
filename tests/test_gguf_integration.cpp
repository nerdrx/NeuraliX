#include "gguf/gguf_parser.hpp"
#include "test_common.hpp"
#include <fstream>
#include <sstream>
#include <cstring>
#include <unistd.h>

using namespace neuralix::gguf;

// --- GGUF writer helpers (little-endian) ---

void write_u32(std::ostream& os, uint32_t v) {
    os.write(reinterpret_cast<const char*>(&v), 4);
}

void write_u64(std::ostream& os, uint64_t v) {
    os.write(reinterpret_cast<const char*>(&v), 8);
}

void write_i32(std::ostream& os, int32_t v) {
    os.write(reinterpret_cast<const char*>(&v), 4);
}

void write_string(std::ostream& os, const std::string& s) {
    write_u64(os, s.size());
    os.write(s.data(), s.size());
}

// Build a synthetic but format-valid GGUF v3 file with:
// - 2 metadata KVs (general.alignment=32, general.name string)
// - 3 tensors: F32, Q4_K, Q8_0 with distinct data patterns
std::string build_synthetic_gguf(uint64_t* out_f32_offset, uint64_t* out_q4k_offset) {
    std::ostringstream os;
    
    // Header
    write_u32(os, 0x46554747);  // magic "GGUF"
    write_u32(os, 3);           // version
    write_u64(os, 3);           // tensor_count
    write_u64(os, 2);           // metadata_kv_count
    
    // Metadata KV 1: general.alignment (uint32 = type 4)
    write_string(os, "general.alignment");
    write_u32(os, 4);
    write_u32(os, 32);
    
    // Metadata KV 2: general.name (string = type 8)
    write_string(os, "general.name");
    write_u32(os, 8);
    write_string(os, "synthetic-test");
    
    // Tensor infos (offsets are relative to tensor data section start, filled later)
    // Tensor 1: f32 tensor, 4x4 = 16 elements = 64 bytes
    write_string(os, "test.f32");
    write_u32(os, 2);
    write_u64(os, 4); write_u64(os, 4);
    write_i32(os, 0);   // F32
    write_u64(os, 0);   // offset placeholder
    
    // Tensor 2: Q4_K tensor, 256 elements = 1 block = 144 bytes
    write_string(os, "test.q4k");
    write_u32(os, 2);
    write_u64(os, 16); write_u64(os, 16);
    write_i32(os, 12);  // Q4_K
    write_u64(os, 64);  // right after f32 data
    
    // Tensor 3: Q8_0 tensor, 32 elements = 1 block = 34 bytes
    write_string(os, "test.q8_0");
    write_u32(os, 2);
    write_u64(os, 8); write_u64(os, 4);
    write_i32(os, 8);   // Q8_0
    write_u64(os, 64 + 144); // after q4k data
    
    // Pad to 32-byte alignment for tensor data section
    while (os.str().size() % 32 != 0) {
        os.put('\0');
    }
    uint64_t data_start = os.str().size();
    
    // Tensor data with recognizable patterns
    // F32: values 1.0f, 2.0f, ... 16.0f
    for (float f = 1.0f; f <= 16.0f; ++f) {
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        write_u32(os, bits);
    }
    // Q4_K: 144 bytes, fill with 0xAB
    for (int i = 0; i < 144; ++i) os.put(static_cast<char>(0xAB));
    // Q8_0: 34 bytes, fill with 0xCD
    for (int i = 0; i < 34; ++i) os.put(static_cast<char>(0xCD));
    
    if (out_f32_offset) *out_f32_offset = data_start;
    if (out_q4k_offset) *out_q4k_offset = data_start;
    
    return os.str();
}

void test_full_parse_from_file() {
    std::cout << "Test: Full GGUF parse from mmap'd file... ";
    
    uint64_t f32_data_start, q4k_data_start;
    auto contents = build_synthetic_gguf(&f32_data_start, &q4k_data_start);
    
    // Write to temp file
    const char* path = "/tmp/neuralix_test_synthetic.gguf";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(contents.data(), contents.size());
    }
    
    auto result = GGUFParser::parse_file(path);
    CHECK(result.has_value());
    
    auto& file = result.value();
    CHECK(file.version == 3);
    CHECK(file.tensor_count == 3);
    CHECK(file.metadata_kv_count == 2);
    CHECK(file.tensors.size() == 3);
    CHECK(file.data_ptr != nullptr);
    CHECK(file.data_size == contents.size());
    
    // Tensor 1: F32 4x4
    const TensorInfo* t0 = file.find_tensor("test.f32");
    CHECK(t0 != nullptr);
    CHECK(t0->dimensions.size() == 2);
    CHECK(t0->dimensions[0] == 4 && t0->dimensions[1] == 4);
    CHECK(t0->type == GGUFType::F32);
    CHECK(t0->size_bytes == 64);
    CHECK(t0->offset == 0);
    
    // Zero-copy span check: read first float, should be 1.0f
    auto span0 = file.get_tensor_data(*t0);
    CHECK(span0.size() == 64);
    float first_val;
    std::memcpy(&first_val, span0.data(), 4);
    CHECK(first_val == 1.0f);
    float last_val;
    std::memcpy(&last_val, span0.data() + 60, 4);
    CHECK(last_val == 16.0f);
    
    // Tensor 2: Q4_K 16x16 = 256 elements = 1 block of 144 bytes
    const TensorInfo* t1 = file.find_tensor("test.q4k");
    CHECK(t1 != nullptr);
    CHECK(t1->type == GGUFType::Q4_K);
    CHECK(t1->size_bytes == 144);
    CHECK(t1->offset == 64);
    
    auto span1 = file.get_tensor_data(*t1);
    CHECK(span1.size() == 144);
    CHECK(static_cast<uint8_t>(span1[0]) == 0xAB);
    CHECK(static_cast<uint8_t>(span1[143]) == 0xAB);
    
    // Tensor 3: Q8_0 8x4 = 32 elements = 1 block of 34 bytes
    const TensorInfo* t2 = file.find_tensor("test.q8_0");
    CHECK(t2 != nullptr);
    CHECK(t2->type == GGUFType::Q8_0);
    CHECK(t2->size_bytes == 34);
    
    auto span2 = file.get_tensor_data(*t2);
    CHECK(span2.size() == 34);
    CHECK(static_cast<uint8_t>(span2[0]) == 0xCD);
    
    // Verify tensor data offset alignment (32-byte)
    CHECK(file.tensor_data_offset == f32_data_start);
    CHECK(file.tensor_data_offset % 32 == 0);
    
    // Missing tensor lookup
    CHECK(file.find_tensor("nonexistent") == nullptr);
    
    // Cleanup
    GGUFParser::munmap(file.data_ptr, file.data_size);
    unlink(path);
    
    std::cout << "PASSED\n";
}

void test_truncated_tensor_info() {
    std::cout << "Test: Truncated tensor info rejection... ";
    
    std::ostringstream os;
    
    write_u32(os, 0x46554747);
    write_u32(os, 3);
    write_u64(os, 5);   // claims 5 tensors
    write_u64(os, 0);   // no metadata
    
    // Write one valid tensor then truncate mid-way through the second
    write_string(os, "blk.0.weight");
    write_u32(os, 2);
    write_u64(os, 8); write_u64(os, 8);
    write_i32(os, 0);
    write_u64(os, 0);
    
    write_string(os, "blk.1.weight");
    write_u32(os, 2);
    write_u64(os, 8);   // only one dim written, then EOF
    
    std::istringstream input(os.str());
    auto result = GGUFParser::parse_header(input);
    CHECK(!result.has_value());
    CHECK(result.error().code == GGUFError::CorruptedData);
    
    std::cout << "PASSED\n";
}

void test_corrupted_metadata() {
    std::cout << "Test: Corrupted metadata rejection... ";
    
    std::ostringstream os;
    
    write_u32(os, 0x46554747);
    write_u32(os, 3);
    write_u64(os, 0);
    write_u64(os, 1);   // 1 metadata KV
    
    write_string(os, "bad.key");
    write_u32(os, 99);  // invalid value type
    
    std::istringstream input(os.str());
    auto result = GGUFParser::parse_header(input);
    CHECK(!result.has_value());
    CHECK(result.error().code == GGUFError::CorruptedData);
    
    std::cout << "PASSED\n";
}

void test_quant_size_calculation() {
    std::cout << "Test: Quantized type size calculation... ";
    
    // Q4_K: 144 bytes per 256 weights
    // 512x512 = 262144 elements = 1024 blocks = 147456 bytes
    {
        size_t bw = 0;
        size_t bb = GGUFParser::quantized_type_bytes_per_block(GGUFType::Q4_K, bw);
        CHECK(bb == 144);
        CHECK(bw == 256);
        uint64_t elems = 512 * 512;
        uint64_t blocks = (elems + bw - 1) / bw;
        CHECK(blocks * bb == 147456);
    }
    
    // IQ4_XS: 136 bytes per 256 weights (verified vs ggml-common.h static_assert)
    {
        size_t bw = 0;
        size_t bb = GGUFParser::quantized_type_bytes_per_block(GGUFType::IQ4_XS, bw);
        CHECK(bb == 136);
        CHECK(bw == 256);
    }
    
    // Q8_0: 34 bytes per 32 weights
    {
        size_t bw = 0;
        size_t bb = GGUFParser::quantized_type_bytes_per_block(GGUFType::Q8_0, bw);
        CHECK(bb == 34);
        CHECK(bw == 32);
    }
    
    // F32: 4 bytes per element
    {
        size_t bw = 0;
        size_t bb = GGUFParser::quantized_type_bytes_per_block(GGUFType::F32, bw);
        CHECK(bb == 4);
        CHECK(bw == 1);
    }
    
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== GGUF Parser Integration Tests ===\n\n";
    
    try {
        test_full_parse_from_file();
        test_truncated_tensor_info();
        test_corrupted_metadata();
        test_quant_size_calculation();
        
        std::cout << "\n=== All integration tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED with exception: " << e.what() << "\n\n";
        return 1;
    }
}