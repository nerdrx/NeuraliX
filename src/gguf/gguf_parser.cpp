#include "gguf/gguf_parser.hpp"
#include <fstream>
#include <cstring>
#include <algorithm>

#ifdef __linux__
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace neuralix::gguf {

constexpr uint32_t GGUF_MAGIC = 0x46554747;
constexpr uint32_t GGUF_VERSION = 3;

// Alignment for the tensor data section, captured from general.alignment
// metadata during parse (single-threaded parse path).
static uint32_t g_tensor_data_alignment = 32;
static std::vector<MetadataEntry> g_metadata_entries;

namespace {
// GGUF string: u64 length prefix + raw bytes (no NUL)
std::optional<std::string> read_gguf_string_impl(std::istream& input) {
    uint64_t len;
    if (!input.read(reinterpret_cast<char*>(&len), sizeof(len))) {
        return std::nullopt;
    }
    // Guard against corrupted length fields
    if (len > (1ULL << 30)) {
        return std::nullopt;
    }
    std::string str(len, '\0');
    if (len > 0 && !input.read(str.data(), len)) {
        return std::nullopt;
    }
    return str;
}
} // namespace

std::string TensorInfo::type_name() const {
    return type_to_string(type);
}

const TensorInfo* GGUFFile::find_tensor(const std::string& name) const {
    auto it = std::find_if(tensors.begin(), tensors.end(),
        [&name](const TensorInfo& t) { return t.name == name; });
    return (it != tensors.end()) ? &(*it) : nullptr;
}

const MetadataEntry* GGUFFile::find_metadata(const std::string& key) const {
    auto it = std::find_if(metadata.begin(), metadata.end(),
        [&key](const MetadataEntry& m) { return m.key == key; });
    return (it != metadata.end()) ? &(*it) : nullptr;
}

std::string type_to_string(GGUFType type) {
    switch (type) {
        case GGUFType::F32: return "F32";
        case GGUFType::F16: return "F16";
        case GGUFType::Q4_0: return "Q4_0";
        case GGUFType::Q4_1: return "Q4_1";
        case GGUFType::Q5_0: return "Q5_0";
        case GGUFType::Q5_1: return "Q5_1";
        case GGUFType::Q8_0: return "Q8_0";
        case GGUFType::Q8_1: return "Q8_1";
        case GGUFType::Q2_K: return "Q2_K";
        case GGUFType::Q3_K: return "Q3_K";
        case GGUFType::Q4_K: return "Q4_K";
        case GGUFType::Q5_K: return "Q5_K";
        case GGUFType::Q6_K: return "Q6_K";
        case GGUFType::Q8_K: return "Q8_K";
        case GGUFType::IQ2_XXS: return "IQ2_XXS";
        case GGUFType::IQ2_XS: return "IQ2_XS";
        case GGUFType::IQ3_XXS: return "IQ3_XXS";
        case GGUFType::IQ1_S: return "IQ1_S";
        case GGUFType::IQ4_NL: return "IQ4_NL";
        case GGUFType::IQ3_S: return "IQ3_S";
        case GGUFType::IQ2_S: return "IQ2_S";
        case GGUFType::IQ4_XS: return "IQ4_XS";
        case GGUFType::I8: return "I8";
        case GGUFType::I16: return "I16";
        case GGUFType::I32: return "I32";
        case GGUFType::I64: return "I64";
        case GGUFType::F64: return "F64";
        case GGUFType::IQ1_M: return "IQ1_M";
        case GGUFType::BF16: return "BF16";
        case GGUFType::TQ1_0: return "TQ1_0";
        case GGUFType::TQ2_0: return "TQ2_0";
        case GGUFType::MXFP4: return "MXFP4";
        case GGUFType::NVFP4: return "NVFP4";
        case GGUFType::Q1_0: return "Q1_0";
        case GGUFType::Q2_0: return "Q2_0";
        case GGUFType::F8_E4M3: return "F8_E4M3";
        default: return "UNKNOWN";
    }
}

std::optional<GGUFType> string_to_type(std::string_view type_str) {
    static const std::pair<std::string_view, GGUFType> table[] = {
        {"F32", GGUFType::F32}, {"F16", GGUFType::F16},
        {"Q4_0", GGUFType::Q4_0}, {"Q4_1", GGUFType::Q4_1},
        {"Q5_0", GGUFType::Q5_0}, {"Q5_1", GGUFType::Q5_1},
        {"Q8_0", GGUFType::Q8_0}, {"Q8_1", GGUFType::Q8_1},
        {"Q2_K", GGUFType::Q2_K}, {"Q3_K", GGUFType::Q3_K},
        {"Q4_K", GGUFType::Q4_K}, {"Q5_K", GGUFType::Q5_K},
        {"Q6_K", GGUFType::Q6_K}, {"Q8_K", GGUFType::Q8_K},
        {"IQ2_XXS", GGUFType::IQ2_XXS}, {"IQ2_XS", GGUFType::IQ2_XS},
        {"IQ3_XXS", GGUFType::IQ3_XXS}, {"IQ1_S", GGUFType::IQ1_S},
        {"IQ4_NL", GGUFType::IQ4_NL}, {"IQ3_S", GGUFType::IQ3_S},
        {"IQ2_S", GGUFType::IQ2_S}, {"IQ4_XS", GGUFType::IQ4_XS},
        {"I8", GGUFType::I8}, {"I16", GGUFType::I16}, {"I32", GGUFType::I32},
        {"I64", GGUFType::I64}, {"F64", GGUFType::F64}, {"IQ1_M", GGUFType::IQ1_M},
        {"BF16", GGUFType::BF16}, {"TQ1_0", GGUFType::TQ1_0}, {"TQ2_0", GGUFType::TQ2_0},
        {"MXFP4", GGUFType::MXFP4}, {"NVFP4", GGUFType::NVFP4},
        {"Q1_0", GGUFType::Q1_0}, {"Q2_0", GGUFType::Q2_0}, {"F8_E4M3", GGUFType::F8_E4M3},
    };
    for (const auto& [name, type] : table) {
        if (type_str == name) return type;
    }
    return std::nullopt;
}

Result<void*> GGUFParser::mmap_file(const std::filesystem::path& path) {
#ifdef __linux__
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Result<void*>(ParseError{GGUFError::MMapFailed, "Failed to open file"});
    }
    
    struct stat sb;
    if (fstat(fd, &sb) < 0) {
        close(fd);
        return Result<void*>(ParseError{GGUFError::MMapFailed, "Failed to stat file"});
    }
    
    void* ptr = mmap(nullptr, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    
    if (ptr == MAP_FAILED) {
        return Result<void*>(ParseError{GGUFError::MMapFailed, "mmap failed"});
    }
    
    return ptr;
#else
    return Result<void*>(ParseError{GGUFError::MMapFailed, "mmap not supported"});
#endif
}

void GGUFParser::munmap(void* ptr, size_t size) {
#ifdef __linux__
    if (ptr && size > 0) {
        // NOTE: must qualify ::munmap — an unqualified call resolves to this
        // member function and recurses infinitely (tail-call optimized hang).
        ::munmap(ptr, size);
    }
#endif
}

ParseResult GGUFParser::parse_header_internal(std::istream& input) {
    // Check minimum header size first (magic 4 + version 4 + counts 16 = 24 bytes)
    input.seekg(0, std::ios::end);
    auto file_size = input.tellg();
    input.seekg(0, std::ios::beg);
    if (file_size < 24) {
        return ParseResult(ParseError{GGUFError::FileTooSmall, "File too small"});
    }
    
    uint32_t magic;
    input.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    
    if (!input) {
        return ParseResult(ParseError{GGUFError::FileTooSmall, "File too small"});
    }
    
    if (magic != GGUF_MAGIC) {
        return ParseResult(ParseError{GGUFError::InvalidMagic, "Invalid magic"});
    }
    
    uint32_t version;
    input.read(reinterpret_cast<char*>(&version), sizeof(version));
    
    if (version != GGUF_VERSION) {
        return ParseResult(ParseError{GGUFError::UnsupportedVersion, "Unsupported version"});
    }
    
    uint64_t tensor_count;
    input.read(reinterpret_cast<char*>(&tensor_count), sizeof(tensor_count));
    
    uint64_t metadata_kv_count;
    input.read(reinterpret_cast<char*>(&metadata_kv_count), sizeof(metadata_kv_count));
    
    if (!input) {
        return ParseResult(ParseError{GGUFError::FileTooSmall, "File too small for header"});
    }
    
    GGUFFile file;
    file.version = version;
    file.tensor_count = tensor_count;
    file.metadata_kv_count = metadata_kv_count;
    
    return file;
}

std::optional<std::string> GGUFParser::read_gguf_string(std::istream& input) {
    return read_gguf_string_impl(input);
}

// Read one metadata value of the given GGUF type into a MetadataEntry.
// Array contents are validated structurally but not materialized (count only)
// to keep parsing zero-copy and fast for large vocab arrays.
static bool read_n(std::istream& input, void* dest, size_t n) {
    return static_cast<bool>(input.read(reinterpret_cast<char*>(dest), n));
}

static bool read_metadata_value(std::istream& input, uint32_t type, MetadataEntry& entry, int depth = 0) {
    if (depth > 4) return false; // nesting guard
    
    switch (type) {
        case 0: { uint8_t v;  if (!read_n(input, &v, 1)) return false; entry.value = static_cast<uint32_t>(v); return true; }
        case 1: { int8_t v;   if (!read_n(input, &v, 1)) return false; entry.value = static_cast<int32_t>(v); return true; }
        case 2: { uint16_t v; if (!read_n(input, &v, 2)) return false; entry.value = static_cast<uint32_t>(v); return true; }
        case 3: { int16_t v;  if (!read_n(input, &v, 2)) return false; entry.value = static_cast<int32_t>(v); return true; }
        case 4: { uint32_t v; if (!read_n(input, &v, 4)) return false; entry.value = v; return true; }
        case 5: { int32_t v;  if (!read_n(input, &v, 4)) return false; entry.value = v; return true; }
        case 6: { float v;    if (!read_n(input, &v, 4)) return false; entry.value = v; return true; }
        case 7: { uint8_t v;  if (!read_n(input, &v, 1)) return false; entry.value = (v != 0); return true; }
        case 8: {
            auto s = read_gguf_string_impl(input);
            if (!s) return false;
            entry.value = std::move(*s);
            return true;
        }
        case 9: {
            // Array: u32 element type + u64 element count (spec v2+)
            uint32_t elem_type;
            uint64_t count;
            if (!read_n(input, &elem_type, 4)) return false;
            if (!read_n(input, &count, 8)) return false;
            if (count > (1ULL << 30)) return false;
            entry.type = 9;
            entry.array_size = count;
            // Validate structure by walking elements without storing them
            for (uint64_t i = 0; i < count; ++i) {
                MetadataEntry elem;
                if (!read_metadata_value(input, elem_type, elem, depth + 1)) return false;
            }
            return true;
        }
        case 10: { uint64_t v; if (!read_n(input, &v, 8)) return false; entry.value = v; return true; }
        case 11: { int64_t v;  if (!read_n(input, &v, 8)) return false; entry.value = v; return true; }
        case 12: { double v;   if (!read_n(input, &v, 8)) return false; entry.value = v; return true; }
        default:
            return false; // unknown type = corrupted stream
    }
}

ParseResult GGUFParser::skip_metadata(std::istream& input, uint64_t kv_count) {
    std::vector<MetadataEntry> entries;
    entries.reserve(std::min<uint64_t>(kv_count, 1ULL << 16));
    uint32_t alignment = 32; // GGUF default tensor data alignment
    
    for (uint64_t i = 0; i < kv_count; ++i) {
        MetadataEntry entry;
        auto key = read_gguf_string(input);
        if (!key) {
            return ParseResult(ParseError{GGUFError::CorruptedData, "Metadata key truncated"});
        }
        entry.key = std::move(*key);
        
        uint32_t type;
        if (!input.read(reinterpret_cast<char*>(&type), sizeof(type))) {
            return ParseResult(ParseError{GGUFError::CorruptedData, "Metadata type truncated"});
        }
        
        entry.type = type;
        if (!read_metadata_value(input, type, entry)) {
            return ParseResult(ParseError{GGUFError::CorruptedData,
                "Metadata value truncated or invalid type for key: " + entry.key});
        }
        
        // Capture general.alignment for tensor data padding
        if (entry.key == "general.alignment") {
            if (const uint32_t* align_val = std::get_if<uint32_t>(&entry.value)) {
                if (*align_val > 0 && (*align_val & (*align_val - 1)) == 0) {
                    alignment = *align_val;
                }
            }
        }
        
        entries.push_back(std::move(entry));
    }
    
    g_metadata_entries = std::move(entries);
    g_tensor_data_alignment = alignment;
    return GGUFFile{};
}

// Block layout table for quantized types: {block_bytes, weights_per_block}
// Verified against llama.cpp ggml-common.h static asserts (2026-12).
struct QuantBlockLayout {
    size_t block_bytes;
    size_t block_weights;
};

std::optional<QuantBlockLayout> quant_block_layout(GGUFType type) {
    switch (type) {
        // Legacy quants: 32 weights per block
        case GGUFType::Q4_0: return QuantBlockLayout{18, 32};
        case GGUFType::Q4_1: return QuantBlockLayout{20, 32};
        case GGUFType::Q5_0: return QuantBlockLayout{22, 32};
        case GGUFType::Q5_1: return QuantBlockLayout{24, 32};
        case GGUFType::Q8_0: return QuantBlockLayout{34, 32};
        // K-quants: 256 weights per block
        case GGUFType::Q2_K: return QuantBlockLayout{84, 256};
        case GGUFType::Q3_K: return QuantBlockLayout{110, 256};
        case GGUFType::Q4_K: return QuantBlockLayout{144, 256};
        case GGUFType::Q5_K: return QuantBlockLayout{176, 256};
        case GGUFType::Q6_K: return QuantBlockLayout{210, 256};
        // IQ4_XS: d(2) + scales_h(2) + scales_l[4] + qs[128] = 136 B / 256 weights
        case GGUFType::IQ4_XS: return QuantBlockLayout{136, 256};
        case GGUFType::IQ4_NL: return QuantBlockLayout{18, 32};
        // Plain types: element size, 1 weight per "block"
        case GGUFType::F32: return QuantBlockLayout{4, 1};
        case GGUFType::F16: return QuantBlockLayout{2, 1};
        case GGUFType::BF16: return QuantBlockLayout{2, 1};  // verified: type-30 tensors are 2 B/elem
        case GGUFType::F64: return QuantBlockLayout{8, 1};
        case GGUFType::I8: return QuantBlockLayout{1, 1};
        case GGUFType::I16: return QuantBlockLayout{2, 1};
        case GGUFType::I32: return QuantBlockLayout{4, 1};
        case GGUFType::I64: return QuantBlockLayout{8, 1};
        default: return std::nullopt; // types without a verified layout
    }
}

size_t GGUFParser::quantized_type_bytes_per_block(GGUFType type, size_t& block_weights) {
    auto layout = quant_block_layout(type);
    if (!layout) return 0;
    block_weights = layout->block_weights;
    return layout->block_bytes;
}

ParseResult GGUFParser::parse_tensor_infos(std::istream& input, uint64_t count) {
    std::vector<TensorInfo> tensors;
    tensors.reserve(std::min<uint64_t>(count, 1ULL << 20));
    
    for (uint64_t i = 0; i < count; ++i) {
        TensorInfo tensor;
        
        auto name = read_gguf_string(input);
        if (!name) {
            return ParseResult(ParseError{GGUFError::CorruptedData, "Tensor name truncated"});
        }
        tensor.name = std::move(*name);
        
        uint32_t n_dims;
        if (!input.read(reinterpret_cast<char*>(&n_dims), sizeof(n_dims))) {
            return ParseResult(ParseError{GGUFError::CorruptedData, "Tensor n_dims truncated"});
        }
        if (n_dims > 8) {
            return ParseResult(ParseError{GGUFError::CorruptedData, "Tensor has too many dims"});
        }
        
        // Dimensions are u64 per GGUF spec v2+ (verified against real Qwen4 file)
        tensor.dimensions.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!input.read(reinterpret_cast<char*>(&tensor.dimensions[d]), sizeof(uint64_t))) {
                return ParseResult(ParseError{GGUFError::CorruptedData, "Tensor dim truncated"});
            }
        }
        
        int32_t type_int;
        if (!input.read(reinterpret_cast<char*>(&type_int), sizeof(type_int))) {
            return ParseResult(ParseError{GGUFError::CorruptedData, "Tensor type truncated"});
        }
        tensor.type = static_cast<GGUFType>(type_int);
        
        uint64_t offset;
        if (!input.read(reinterpret_cast<char*>(&offset), sizeof(offset))) {
            return ParseResult(ParseError{GGUFError::CorruptedData, "Tensor offset truncated"});
        }
        tensor.offset = offset; // relative to tensor data section start
        
        // Compute size_bytes from the quant block layout
        size_t block_weights = 0;
        size_t block_bytes = quantized_type_bytes_per_block(tensor.type, block_weights);
        if (block_bytes == 0 || block_weights == 0) {
            tensor.size_bytes = 0; // unverified layout; loader must reject later
        } else {
            uint64_t num_elements = tensor.num_elements();
            uint64_t num_blocks = (num_elements + block_weights - 1) / block_weights;
            tensor.size_bytes = static_cast<size_t>(num_blocks * block_bytes);
        }
        
        tensors.push_back(std::move(tensor));
    }
    
    GGUFFile file;
    file.tensors = std::move(tensors);
    return file;
}

ParseResult GGUFParser::parse_header(std::istream& input) {
    auto result = parse_header_internal(input);
    if (!result.has_value()) {
        return result;
    }
    
    GGUFFile& file = const_cast<GGUFFile&>(result.value());
    
    // Skip metadata KV pairs (captures general.alignment)
    g_tensor_data_alignment = 32;
    auto meta = skip_metadata(input, file.metadata_kv_count);
    if (!meta.has_value()) {
        return ParseResult(meta.error());
    }
    
    // Parse tensor infos
    auto tensor_result = parse_tensor_infos(input, file.tensor_count);
    if (!tensor_result.has_value()) {
        return ParseResult(tensor_result.error());
    }
    file.tensors = std::move(tensor_result.value().tensors);
    
    // Attach parsed metadata entries
    file.metadata = std::move(g_metadata_entries);
    
    // Tensor data section starts at the current position, aligned up
    uint64_t pos = static_cast<uint64_t>(input.tellg());
    uint32_t alignment = g_tensor_data_alignment;
    file.tensor_data_offset = (pos + alignment - 1) & ~static_cast<uint64_t>(alignment - 1);
    
    return file;
}

std::span<uint8_t> GGUFFile::get_tensor_data(const TensorInfo& tensor) const {
    if (!data_ptr || tensor.size_bytes == 0) {
        return {};
    }
    auto* base = static_cast<uint8_t*>(data_ptr) + tensor_data_offset;
    return std::span<uint8_t>(base + tensor.offset, tensor.size_bytes);
}

// Zero-copy streambuf reading directly from an mmap'd region.
class MmapStreamBuf : public std::streambuf {
public:
    MmapStreamBuf(char* base, size_t size) {
        setg(base, base, base + size);
    }
private:
    std::streampos seekoff(std::streamoff off, std::ios_base::seekdir dir,
                           std::ios_base::openmode) override {
        char* cur = gptr() ? gptr() : eback();
        char* target = nullptr;
        switch (dir) {
            case std::ios_base::beg: target = eback() + off; break;
            case std::ios_base::cur: target = cur + off; break;
            case std::ios_base::end: target = egptr() + off; break;
            default: return std::streampos(-1);
        }
        if (target < eback() || target > egptr()) {
            return std::streampos(-1);
        }
        setg(eback(), target, egptr());
        return std::streampos(target - eback());
    }
};

ParseResult GGUFParser::parse_file(const std::filesystem::path& path) {
    auto mmap_result = mmap_file(path);
    if (!mmap_result.has_value()) {
        return ParseResult(mmap_result.error());
    }
    
    void* data_ptr = mmap_result.value();
    
    struct stat sb;
    if (stat(path.c_str(), &sb) < 0) {
        munmap(data_ptr, 0);
        return ParseResult(ParseError{GGUFError::MMapFailed, "Failed to stat"});
    }
    
    // Parse directly from the mmap'd region (zero-copy, no file buffer copy)
    MmapStreamBuf buf(static_cast<char*>(data_ptr), sb.st_size);
    std::istream input(&buf);
    
    auto result = parse_header(input);
    if (!result.has_value()) {
        munmap(data_ptr, sb.st_size);
        return ParseResult(result.error());
    }
    
    // Attach mmap'd data to file structure (use const_cast to modify const result)
    GGUFFile& file = const_cast<GGUFFile&>(result.value());
    file.data_ptr = data_ptr;
    file.data_size = sb.st_size;
    
    return result;
}

} // namespace neuralix::gguf