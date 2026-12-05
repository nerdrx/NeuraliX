#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <span>
#include <variant>
#include <optional>
#include <filesystem>
#include <iostream>

namespace neuralix::gguf {

// GGUF data types — values match ggml's enum ggml_type (llama.cpp master).
// Verified 2026-12-05 against real Qwen4-35B-A3B GGUF (orcarouter abliterated):
// type 30 tensors are exactly 2 B/elem => BF16 (numbering changed from old
// llama.cpp where BF16=25; I8/I16/I32/I64/F64 took 24-28, IQ1_M moved to 29).
enum class GGUFType : int {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7,
    Q8_0 = 8, Q8_1 = 9, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13,
    Q6_K = 14, Q8_K = 15, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18,
    IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
    I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29,
    BF16 = 30, TQ1_0 = 34, TQ2_0 = 35, MXFP4 = 39, NVFP4 = 40,
    Q1_0 = 41, Q2_0 = 42, F8_E4M3 = 43,
};

// Tensor information
struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dimensions;  // u64 per GGUF spec (v2+)
    GGUFType type = GGUFType::F32;
    uint64_t offset = 0;
    size_t size_bytes = 0;
    
    [[nodiscard]] size_t num_elements() const {
        if (dimensions.empty()) return 0;
        size_t count = 1;
        for (uint64_t dim : dimensions) count *= dim;
        return count;
    }
    
    [[nodiscard]] std::string type_name() const;
};

// Metadata KV entry (arrays store element count only; contents skipped)
struct MetadataEntry {
    std::string key;
    uint32_t type = 0;
    std::variant<std::monostate, bool, int32_t, uint32_t, int64_t, uint64_t,
                 float, double, std::string> value;
    uint64_t array_size = 0;  // nonzero if type == 9 (ARRAY)
};

// Main GGUF file structure
struct GGUFFile {
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_kv_count = 0;
    std::vector<TensorInfo> tensors;
    std::vector<MetadataEntry> metadata;
    void* data_ptr = nullptr;
    size_t data_size = 0;
    uint64_t tensor_data_offset = 0;
    
    [[nodiscard]] const TensorInfo* find_tensor(const std::string& name) const;
    [[nodiscard]] const MetadataEntry* find_metadata(const std::string& key) const;
    
    // Zero-copy access to tensor data (requires data_ptr from mmap)
    [[nodiscard]] std::span<uint8_t> get_tensor_data(const TensorInfo& tensor) const;
};

// Error types for GGUF parsing
enum class GGUFError {
    InvalidMagic, UnsupportedVersion, InvalidAlignment, FileTooSmall,
    MMapFailed, TensorNotFound, InvalidTensorType, CorruptedData,
    ValidationFailed,
};

struct ParseError {
    GGUFError code;
    std::string message;
};

// Simple Result type for C++20
template<typename T>
class Result {
public:
    Result(const T& value) : value_(value), has_value_(true) {}
    Result(T&& value) : value_(std::move(value)), has_value_(true) {}
    Result(ParseError error) : error_(error), has_value_(false) {}
    
    bool has_value() const { return has_value_; }
    const T& value() const& { return value_; }
    T&& value() && { return std::move(value_); }
    const ParseError& error() const& { return error_; }
    explicit operator bool() const { return has_value_; }
    
private:
    T value_{};
    ParseError error_{};
    bool has_value_;
};

template<>
class Result<void> {
public:
    Result() : has_value_(true) {}
    Result(ParseError error) : error_(error), has_value_(false) {}
    
    bool has_value() const { return has_value_; }
    const ParseError& error() const { return error_; }
    explicit operator bool() const { return has_value_; }
    
private:
    ParseError error_{};
    bool has_value_;
};

using ParseResult = Result<GGUFFile>;

// Main parser class
class GGUFParser {
public:
    // Parse full file structure: header + metadata KVs + tensor infos (zero-copy)
    [[nodiscard]] static ParseResult parse_header(std::istream& input);
    [[nodiscard]] static ParseResult parse_file(const std::filesystem::path& path);
    [[nodiscard]] static Result<void*> mmap_file(const std::filesystem::path& path);
    static void munmap(void* ptr, size_t size);
    
    // Quant block layout query: returns bytes-per-block, sets weights-per-block.
    // Returns 0 for types without a verified layout.
    [[nodiscard]] static size_t quantized_type_bytes_per_block(GGUFType type, size_t& block_weights);
    
private:
    [[nodiscard]] static ParseResult parse_header_internal(std::istream& input);
    [[nodiscard]] static ParseResult skip_metadata(std::istream& input, uint64_t kv_count);
    [[nodiscard]] static ParseResult parse_tensor_infos(std::istream& input, uint64_t count);
    [[nodiscard]] static std::optional<std::string> read_gguf_string(std::istream& input);
};

// Utility functions
[[nodiscard]] std::string type_to_string(GGUFType type);
[[nodiscard]] std::optional<GGUFType> string_to_type(std::string_view type_str);

} // namespace neuralix::gguf