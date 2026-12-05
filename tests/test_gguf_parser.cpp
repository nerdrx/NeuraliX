#include "gguf/gguf_parser.hpp"
#include <iostream>
#include "test_common.hpp"
#include <sstream>
#include <cstring>

using namespace neuralix::gguf;

// Helper to create a minimal valid GGUF header
std::vector<uint8_t> create_minimal_gguf() {
    std::vector<uint8_t> data;
    
    // Magic number (GGUF in little-endian)
    uint32_t magic = 0x46554747;
    data.insert(data.end(), reinterpret_cast<uint8_t*>(&magic), 
                reinterpret_cast<uint8_t*>(&magic) + sizeof(magic));
    
    // Version (3)
    uint32_t version = 3;
    data.insert(data.end(), reinterpret_cast<uint8_t*>(&version),
                reinterpret_cast<uint8_t*>(&version) + sizeof(version));
    
    // Tensor count (0 for minimal test)
    uint64_t tensor_count = 0;
    data.insert(data.end(), reinterpret_cast<uint8_t*>(&tensor_count),
                reinterpret_cast<uint8_t*>(&tensor_count) + sizeof(tensor_count));
    
    // Metadata KV count (0 for minimal test)
    uint64_t metadata_kv_count = 0;
    data.insert(data.end(), reinterpret_cast<uint8_t*>(&metadata_kv_count),
                reinterpret_cast<uint8_t*>(&metadata_kv_count) + sizeof(metadata_kv_count));
    
    return data;
}

void test_gguf_magic() {
    std::cout << "Test: GGUF magic number validation... ";
    
    auto data = create_minimal_gguf();
    std::istringstream input(std::string(reinterpret_cast<char*>(data.data()), data.size()));
    
    auto result = GGUFParser::parse_header(input);
    
    CHECK(result.has_value());
    CHECK(result.value().version == 3);
    CHECK(result.value().tensor_count == 0);
    CHECK(result.value().metadata_kv_count == 0);
    
    std::cout << "PASSED\n";
}

void test_invalid_magic() {
    std::cout << "Test: Invalid magic number rejection... ";
    
    std::vector<uint8_t> data(32, 0);  // 32 bytes of zeros = passes size check, invalid magic
    std::istringstream input(std::string(reinterpret_cast<char*>(data.data()), data.size()));
    
    auto result = GGUFParser::parse_header(input);
    
    CHECK(!result.has_value());
    CHECK(result.error().code == GGUFError::InvalidMagic);
    
    std::cout << "PASSED\n";
}

void test_invalid_version() {
    std::cout << "Test: Unsupported version rejection... ";
    
    std::vector<uint8_t> data;
    
    // Valid magic
    uint32_t magic = 0x46554747;
    data.insert(data.end(), reinterpret_cast<uint8_t*>(&magic),
                reinterpret_cast<uint8_t*>(&magic) + sizeof(magic));
    
    // Invalid version (99)
    uint32_t version = 99;
    data.insert(data.end(), reinterpret_cast<uint8_t*>(&version),
                reinterpret_cast<uint8_t*>(&version) + sizeof(version));
    
    // Fill rest
    data.resize(32, 0);
    
    std::istringstream input(std::string(reinterpret_cast<char*>(data.data()), data.size()));
    
    auto result = GGUFParser::parse_header(input);
    
    CHECK(!result.has_value());
    CHECK(result.error().code == GGUFError::UnsupportedVersion);
    
    std::cout << "PASSED\n";
}

void test_file_too_small() {
    std::cout << "Test: File too small detection... ";
    
    std::vector<uint8_t> data(4, 0);  // Too small for header
    std::istringstream input(std::string(reinterpret_cast<char*>(data.data()), data.size()));
    
    auto result = GGUFParser::parse_header(input);
    
    CHECK(!result.has_value());
    CHECK(result.error().code == GGUFError::FileTooSmall);
    
    std::cout << "PASSED\n";
}

void test_type_conversion() {
    std::cout << "Test: GGUF type conversion... ";
    
    CHECK(type_to_string(GGUFType::F32) == "F32");
    CHECK(type_to_string(GGUFType::Q4_K) == "Q4_K");
    CHECK(type_to_string(GGUFType::Q8_0) == "Q8_0");
    
    CHECK(string_to_type("F32") == GGUFType::F32);
    CHECK(string_to_type("Q4_K") == GGUFType::Q4_K);
    CHECK(string_to_type("INVALID") == std::nullopt);
    
    std::cout << "PASSED\n";
}

void test_tensor_info() {
    std::cout << "Test: TensorInfo element count... ";
    
    TensorInfo tensor;
    tensor.name = "test.tensor";
    tensor.dimensions = {1024, 512};
    tensor.type = GGUFType::F32;
    tensor.size_bytes = 1024 * 512 * 4;
    
    CHECK(tensor.num_elements() == 1024 * 512);
    CHECK(tensor.type_name() == "F32");
    
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== GGUF Parser Unit Tests ===\n\n";
    
    try {
        test_gguf_magic();
        test_invalid_magic();
        test_invalid_version();
        test_file_too_small();
        test_type_conversion();
        test_tensor_info();
        
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED with exception: " << e.what() << "\n\n";
        return 1;
    }
}