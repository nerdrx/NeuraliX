#pragma once

#include "gguf/gguf_parser.hpp"
#include <string>
#include <vector>
#include <optional>
#include <cstdint>

namespace neuralix::gguf {

// Qwen4-35B-A3B model configuration — values VERIFIED 2026-12-05 against the
// real orcarouter/Qwen4-35B-A3B-abliterated GGUF (33.1 GB, arch "qwen4exp").
// Only fields backed by file metadata / tensor shapes live here.
struct Qwen4Config {
    // From metadata: qwen4exp.block_count = 41 (40 trunk + 1 MTP/nextn block)
    uint32_t num_layers = 41;
    // From metadata: qwen4exp.embedding_length / expert_count / expert_used_count
    uint32_t hidden_dim = 2048;
    uint32_t vocab_size = 248320;
    uint32_t num_routed_experts = 256;
    uint32_t experts_per_token = 8;
    uint32_t expert_intermediate_dim = 512;
    // Hyper-connections: 8192 = 4 * 2048, bottleneck rank 256
    uint32_t hc_width = 8192;
    uint32_t hc_bottleneck = 256;
    // PLE (per-layer engram) block index — the only block with ple_* tensors
    uint32_t ple_layer = 1;
    // Engram table: per_layer_token_embd.weight [128, 160003584]
    uint32_t engram_dim = 128;
    uint64_t engram_vocab = 160003584;
    // MTP head lives in the final block (nextn.* tensors)
    [[nodiscard]] uint32_t mtp_layer() const { return num_layers - 1; }
};

enum class ValidationError {
    MissingTensor,
    UnexpectedTensor,
    IncorrectShape,
    IncorrectType,
    MetadataMismatch,
    UnverifiedSize,
    SchemaMismatch,
};

struct ValidationErrorDetail {
    ValidationError code;
    std::string tensor_name;
    std::string message;
    std::vector<uint64_t> expected_shape;
    std::vector<uint64_t> actual_shape;
};

// Structured validation outcome
struct ValidationReport {
    bool ok = true;
    std::vector<ValidationErrorDetail> errors;
    std::vector<ValidationErrorDetail> warnings;
    [[nodiscard]] std::string to_string() const;
};

using ValidationResult = Result<void>;

// One expected tensor family entry
struct TensorSchema {
    std::string name_pattern;              // e.g. "blk.*.ssm_out.weight"
    std::vector<uint64_t> expected_dims;
    std::vector<GGUFType> allowed_types;   // mixed-quant files vary per tensor
    bool required = true;
    std::string description;
};

// Validates a parsed GGUF against the proven Qwen4-35B-A3B layout.
// Tensor-name rules were derived by exact-set diff against the real file
// (912/912 tensors, zero missing, zero extra — 2026-12-05).
class Qwen4Validator {
public:
    // Full validation: name set, shapes, allowed types, metadata cross-checks,
    // byte-size consistency. Returns success iff report.ok.
    [[nodiscard]] static ValidationResult validate(
        const GGUFFile& file,
        const Qwen4Config& config = Qwen4Config{}
    );
    
    // Structured variant (for tests and the inspect tool)
    [[nodiscard]] static ValidationReport validate_detailed(
        const GGUFFile& file,
        const Qwen4Config& config = Qwen4Config{}
    );
    
    // Expected schema tables (top-level / common / recurrent / sparse / ple / mtp)
    [[nodiscard]] static std::vector<TensorSchema> get_expected_schema(
        const Qwen4Config& config
    );
    
    [[nodiscard]] static std::string format_validation_errors(
        const std::vector<ValidationErrorDetail>& errors
    );
};

} // namespace neuralix::gguf