#include "gguf/tensor_validator.hpp"
#include <sstream>
#include <algorithm>
#include <unordered_set>

namespace neuralix::gguf {

namespace {

// ---------------------------------------------------------------------------
// Verified Qwen4-35B-A3B tensor layout (orcarouter abliterated GGUF, 2026-12-05)
//
// Per-block structure:
//   - ALL blocks carry the MoE common family (stacked 3-D expert tensors) and
//     the hyper-connection (hc_*) family.
//   - Block style is detected from the file itself:
//       recurrent (DeltaNet/SSM): has ssm_out.weight
//       sparse attention:          has indexer.q_proj.weight
//     (the file's qwen4exp.attention.recurrent_layers metadata agrees:
//      pattern RRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFF)
//   - blk.1 additionally carries the PLE engram family (ple_*).
//   - The final block (blk.40) additionally carries the MTP head (nextn.*).
//
// Mixed-quant files (Mix-33G) vary the quant type per tensor within a family,
// so types are checked as allowed SETS, dims exactly.
// ---------------------------------------------------------------------------

struct FamilySpec {
    std::string suffix;                 // appended to "blk.N."
    std::vector<uint64_t> dims;         // exact expected dims
    std::vector<GGUFType> types;        // allowed quant types
};

using T = GGUFType;

std::vector<FamilySpec> common_family(const Qwen4Config& c) {
    const uint64_t H = c.hidden_dim, E = c.num_routed_experts, I = c.expert_intermediate_dim;
    const uint64_t W = c.hc_width, B = c.hc_bottleneck;
    return {
        // MoE — experts are stacked 3-D tensors [.., .., num_experts]
        {"ffn_down_exps.weight",      {I, H, E}, {T::Q4_K, T::Q5_K}},
        {"ffn_down_shexp.weight",     {I, H},    {T::Q8_0, T::Q5_K}},
        {"ffn_gate_exps.weight",      {H, I, E}, {T::Q4_K, T::Q5_K, T::IQ4_XS}},
        {"ffn_gate_inp.weight",       {H, E},    {T::F32}},
        {"ffn_gate_inp_shexp.weight", {H},       {T::F32}},
        {"ffn_gate_shexp.weight",     {H, I},    {T::Q8_0, T::Q5_K}},
        {"ffn_up_exps.weight",        {H, I, E}, {T::Q4_K, T::Q5_K, T::IQ4_XS}},
        {"ffn_up_shexp.weight",       {H, I},    {T::Q8_0, T::Q5_K}},
        // Hyper-connections (4 branches over hidden dim; inject col = B + 4)
        {"hc_attn_down_inject.weight", {W, B + 4}, {T::Q8_0, T::Q5_K}},
        {"hc_attn_norm.weight",        {W},        {T::F32}},
        {"hc_attn_up.weight",          {B, W},     {T::Q8_0, T::Q5_K}},
        {"hc_ffn_down_inject.weight",  {W, B + 4}, {T::Q8_0, T::Q5_K}},
        {"hc_ffn_norm.weight",         {W},        {T::F32}},
        {"hc_ffn_up.weight",           {B, W},     {T::Q8_0, T::Q5_K}},
    };
}

std::vector<FamilySpec> recurrent_family(const Qwen4Config& c) {
    const uint64_t H = c.hidden_dim, W = c.hc_width;
    return {
        {"attn_qkv_gate.weight",   {H, 6 * H}, {T::Q8_0}},  // 12288 = 6*2048
        {"ssm_a",                  {32},       {T::F32}},   // 32 DeltaNet V heads
        {"ssm_beta_alpha.weight",  {H, 64},    {T::Q8_0}},
        {"ssm_conv1d.weight",      {4, W},     {T::F32}},
        {"ssm_dt.bias",            {32},       {T::F32}},
        {"ssm_norm.weight",        {128},      {T::F32}},
        {"ssm_out.weight",         {4096, H},  {T::Q8_0}},  // 4096 = 32 heads * 128 dim
    };
}

std::vector<FamilySpec> sparse_family(const Qwen4Config& c) {
    const uint64_t H = c.hidden_dim;
    return {
        {"attn_q.weight",         {H, 8192}, {T::Q8_0, T::Q5_K}},  // as observed
        {"attn_k.weight",         {H, 512},  {T::Q8_0, T::Q5_K}},  // 2 KV heads * 256
        {"attn_v.weight",         {H, 512},  {T::Q8_0, T::Q5_K}},
        {"attn_output.weight",    {4096, H}, {T::Q8_0, T::Q5_K}},  // 16 Q heads * 256
        {"attn_q_norm.weight",    {256},     {T::F32}},
        {"attn_k_norm.weight",    {256},     {T::F32}},
        {"indexer.q_proj.weight", {H, 512},  {T::BF16}},           // 4 * 128
        {"indexer.k_proj.weight", {H, 128},  {T::BF16}},           // 1 * 128
        {"indexer.q_norm.weight", {128},     {T::F32}},
        {"indexer.k_norm.weight", {128},     {T::F32}},
    };
}

std::vector<FamilySpec> ple_family(const Qwen4Config& c) {
    const uint64_t H = c.hidden_dim, W = c.hc_width;
    return {
        {"ple_conv1d.weight",     {4, W}, {T::F16}},
        {"ple_key.weight",        {H, W}, {T::BF16}},
        {"ple_value.weight",      {H, H}, {T::BF16}},
        {"ple_norm_conv.weight",  {W},    {T::F32}},
        {"ple_norm_query.weight", {W},    {T::F32}},
        {"ple_norm_key.weight",   {W},    {T::F32}},
    };
}

std::vector<FamilySpec> mtp_family(const Qwen4Config& c) {
    const uint64_t H = c.hidden_dim, W = c.hc_width, B = c.hc_bottleneck;
    return {
        {"nextn.eh_proj.weight",      {4096, H}, {T::Q5_K}},
        {"nextn.enorm.weight",        {H},       {T::F32}},
        {"nextn.hc_head_down.weight", {W, B},    {T::Q5_K}},
        {"nextn.hc_head_norm.weight", {W},       {T::F32}},
        {"nextn.hc_head_up.weight",   {B, W},    {T::Q5_K}},
        {"nextn.hnorm.weight",        {W},       {T::F32}},
    };
}

std::vector<FamilySpec> top_level_family(const Qwen4Config& c) {
    const uint64_t H = c.hidden_dim, V = c.vocab_size, W = c.hc_width, B = c.hc_bottleneck;
    return {
        {"token_embd.weight",           {H, V},        {T::IQ4_NL}},
        {"output.weight",               {H, V},        {T::Q6_K}},
        {"per_layer_token_embd.weight", {c.engram_dim, c.engram_vocab}, {T::IQ4_NL}},
        {"output_hc_down.weight",       {W, B},        {T::Q8_0}},
        {"output_hc_norm.weight",       {W},           {T::F32}},
        {"output_hc_up.weight",         {B, W},        {T::Q8_0}},
    };
}

std::string fmt_dims(const std::vector<uint64_t>& dims) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i) oss << ", ";
        oss << dims[i];
    }
    oss << "]";
    return oss.str();
}

void add_error(ValidationReport& report, ValidationError code,
               const std::string& tensor, const std::string& msg,
               std::vector<uint64_t> expected = {}, std::vector<uint64_t> actual = {}) {
    report.ok = false;
    report.errors.push_back(ValidationErrorDetail{code, tensor, msg,
                                                   std::move(expected), std::move(actual)});
}

void check_tensor(const GGUFFile& file, const std::string& name,
                  const FamilySpec& spec, ValidationReport& report) {
    const TensorInfo* t = file.find_tensor(name);
    if (!t) {
        add_error(report, ValidationError::MissingTensor, name,
                  "required tensor missing (expected dims " + fmt_dims(spec.dims) + ")");
        return;
    }
    if (t->dimensions != spec.dims) {
        add_error(report, ValidationError::IncorrectShape, name,
                  "shape mismatch: expected " + fmt_dims(spec.dims),
                  spec.dims, t->dimensions);
    }
    if (std::find(spec.types.begin(), spec.types.end(), t->type) == spec.types.end()) {
        std::ostringstream oss;
        oss << "type " << t->type_name() << " not in allowed set";
        add_error(report, ValidationError::IncorrectType, name, oss.str());
    }
}

void check_metadata(const GGUFFile& file, const Qwen4Config& c, ValidationReport& report) {
    // Architecture must be qwen4exp
    if (const MetadataEntry* arch = file.find_metadata("general.architecture")) {
        if (const auto* s = std::get_if<std::string>(&arch->value)) {
            if (*s != "qwen4exp") {
                add_error(report, ValidationError::MetadataMismatch, "general.architecture",
                          "expected 'qwen4exp', got '" + *s + "'");
            }
        }
    }
    
    // Scalar metadata cross-checks (stored as uint32 in this file)
    struct ScalarCheck { const char* key; uint64_t expected; const char* what; };
    const ScalarCheck checks[] = {
        {"qwen4exp.block_count",       c.num_layers,            "block count"},
        {"qwen4exp.embedding_length",  c.hidden_dim,            "embedding length"},
        {"qwen4exp.expert_count",      c.num_routed_experts,    "expert count"},
        {"qwen4exp.expert_used_count", c.experts_per_token,     "experts used per token"},
    };
    for (const auto& chk : checks) {
        const MetadataEntry* md = file.find_metadata(chk.key);
        if (!md) continue;  // absent metadata: tolerated, shape checks still apply
        uint64_t actual = 0;
        if (const auto* u32 = std::get_if<uint32_t>(&md->value)) actual = *u32;
        else if (const auto* u64 = std::get_if<uint64_t>(&md->value)) actual = *u64;
        else continue;
        if (actual != chk.expected) {
            add_error(report, ValidationError::MetadataMismatch, chk.key,
                      std::string(chk.what) + ": expected " + std::to_string(chk.expected) +
                      ", got " + std::to_string(actual));
        }
    }
}

} // namespace

ValidationReport Qwen4Validator::validate_detailed(
    const GGUFFile& file, const Qwen4Config& config) {
    
    ValidationReport report;
    
    check_metadata(file, config, report);
    
    // Top-level tensors
    std::unordered_set<std::string> expected_names;
    for (const auto& spec : top_level_family(config)) {
        expected_names.insert(spec.suffix);
        check_tensor(file, spec.suffix, spec, report);
    }
    
    // Per-block families; attention style detected from tensor presence
    for (uint32_t b = 0; b < config.num_layers; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        const bool is_recurrent = file.find_tensor(p + "ssm_out.weight") != nullptr;
        const bool is_sparse = file.find_tensor(p + "indexer.q_proj.weight") != nullptr;
        
        if (is_recurrent == is_sparse) {
            add_error(report, ValidationError::SchemaMismatch, p + "*",
                      is_recurrent ? "block has both SSM and indexer markers"
                                   : "block has neither SSM nor indexer marker "
                                     "(cannot detect attention style)");
            continue;
        }
        
        std::vector<FamilySpec> fams = common_family(config);
        const auto& style_fams = is_recurrent ? recurrent_family(config)
                                              : sparse_family(config);
        fams.insert(fams.end(), style_fams.begin(), style_fams.end());
        if (b == config.ple_layer) {
            const auto ple = ple_family(config);
            fams.insert(fams.end(), ple.begin(), ple.end());
        }
        if (b == config.mtp_layer()) {
            const auto mtp = mtp_family(config);
            fams.insert(fams.end(), mtp.begin(), mtp.end());
        }
        
        for (const auto& spec : fams) {
            const std::string name = p + spec.suffix;
            expected_names.insert(name);
            check_tensor(file, name, spec, report);
        }
    }
    
    // Exact-set diff: flag unexpected tensors
    for (const auto& t : file.tensors) {
        if (!expected_names.count(t.name)) {
            add_error(report, ValidationError::UnexpectedTensor, t.name,
                      "tensor not part of the verified Qwen4 layout");
        }
    }
    
    // Byte-size consistency (uses the parser's verified block layouts)
    for (const auto& t : file.tensors) {
        if (t.size_bytes == 0) {
            report.warnings.push_back(ValidationErrorDetail{
                ValidationError::UnverifiedSize, t.name,
                "no verified block layout for type " + t.type_name() +
                "; loader must reject or compute size later", {}, {}});
            continue;
        }
        size_t block_weights = 0;
        const size_t block_bytes = GGUFParser::quantized_type_bytes_per_block(t.type, block_weights);
        if (block_bytes == 0) continue;  // already warned above
        const uint64_t n = t.num_elements();
        const uint64_t expected = ((n + block_weights - 1) / block_weights) * block_bytes;
        if (t.size_bytes != expected) {
            add_error(report, ValidationError::IncorrectShape, t.name,
                      "byte size mismatch: expected " + std::to_string(expected) +
                      ", file says " + std::to_string(t.size_bytes));
        }
    }
    
    return report;
}

ValidationResult Qwen4Validator::validate(const GGUFFile& file, const Qwen4Config& config) {
    ValidationReport report = validate_detailed(file, config);
    if (report.ok) return {};
    
    std::ostringstream oss;
    oss << report.errors.size() << " validation error(s)";
    if (!report.warnings.empty()) {
        oss << ", " << report.warnings.size() << " warning(s)";
    }
    return ValidationResult(ParseError{GGUFError::ValidationFailed, oss.str()});
}

std::vector<TensorSchema> Qwen4Validator::get_expected_schema(const Qwen4Config& config) {
    std::vector<TensorSchema> schema;
    
    auto expand = [&schema](const std::string& pattern, const std::vector<FamilySpec>& fams,
                            const std::string& desc) {
        for (const auto& f : fams) {
            schema.push_back(TensorSchema{pattern + f.suffix, f.dims, f.types, true, desc});
        }
    };
    
    expand("", top_level_family(config), "top-level tensor");
    expand("blk.*.", common_family(config), "MoE + hyper-connection common family");
    expand("blk.*.", recurrent_family(config), "recurrent (DeltaNet) block family");
    expand("blk.*.", sparse_family(config), "sparse attention block family");
    expand("blk.*.", ple_family(config), "PLE engram block family");
    expand("blk.*.", mtp_family(config), "MTP head family");
    
    return schema;
}

std::string ValidationReport::to_string() const {
    std::ostringstream oss;
    oss << (ok ? "VALID" : "INVALID") << " (" << errors.size() << " error(s), "
        << warnings.size() << " warning(s))\n";
    for (const auto& e : errors) {
        oss << "  ERROR   [" << e.tensor_name << "] " << e.message << "\n";
    }
    for (const auto& w : warnings) {
        oss << "  WARNING [" << w.tensor_name << "] " << w.message << "\n";
    }
    return oss.str();
}

std::string Qwen4Validator::format_validation_errors(
    const std::vector<ValidationErrorDetail>& errors) {
    std::ostringstream oss;
    oss << "Validation failed with " << errors.size() << " error(s):\n\n";
    for (size_t i = 0; i < errors.size(); ++i) {
        const auto& err = errors[i];
        oss << (i + 1) << ". [" << err.tensor_name << "] " << err.message << "\n";
    }
    return oss.str();
}

} // namespace neuralix::gguf