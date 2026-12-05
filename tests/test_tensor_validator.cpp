#include "gguf/tensor_validator.hpp"
#include "gguf/gguf_parser.hpp"
#include "memory/engram_streamer.hpp"
#include <iostream>
#include <cstdlib>
#include <cstring>
#include "test_common.hpp"

using namespace neuralix::gguf;

void test_qwen4_config_defaults() {
    std::cout << "Test: Qwen4Config verified defaults... ";
    
    Qwen4Config config;
    
    // Values verified against the real orcarouter Qwen4-35B-A3B GGUF (2026-12-05)
    CHECK(config.num_layers == 41);          // 40 trunk + 1 MTP block
    CHECK(config.hidden_dim == 2048);
    CHECK(config.vocab_size == 248320);
    CHECK(config.num_routed_experts == 256);
    CHECK(config.experts_per_token == 8);
    CHECK(config.expert_intermediate_dim == 512);
    CHECK(config.hc_width == 8192);
    CHECK(config.hc_bottleneck == 256);
    CHECK(config.ple_layer == 1);
    CHECK(config.mtp_layer() == 40);
    
    std::cout << "PASSED\n";
}

void test_empty_file_fails() {
    std::cout << "Test: Empty file rejected... ";
    
    GGUFFile file;
    file.version = 3;
    
    auto result = Qwen4Validator::validate(file);
    CHECK(!result.has_value());  // real validation now: empty file must FAIL
    
    auto report = Qwen4Validator::validate_detailed(file);
    CHECK(!report.ok);
    
    bool has_missing = false, has_style = false;
    for (const auto& e : report.errors) {
        if (e.code == ValidationError::MissingTensor) has_missing = true;
        if (e.code == ValidationError::SchemaMismatch) has_style = true;
    }
    CHECK(has_missing);  // top-level tensors missing
    CHECK(has_style);    // blocks without attention-style markers
    
    std::cout << "PASSED (" << report.errors.size() << " errors caught)\n";
}

void test_unexpected_tensor_detected() {
    std::cout << "Test: Unexpected tensor flagged... ";
    
    GGUFFile file;
    file.version = 3;
    TensorInfo bogus;
    bogus.name = "totally.bogus.weight";
    bogus.dimensions = {4, 4};
    bogus.type = GGUFType::F32;
    bogus.size_bytes = 64;
    file.tensors.push_back(bogus);
    
    auto report = Qwen4Validator::validate_detailed(file);
    CHECK(!report.ok);
    
    bool found = false;
    for (const auto& e : report.errors) {
        if (e.code == ValidationError::UnexpectedTensor && e.tensor_name == "totally.bogus.weight") {
            found = true;
        }
    }
    CHECK(found);
    
    std::cout << "PASSED\n";
}

void test_schema_generation() {
    std::cout << "Test: Expected schema generation... ";
    
    Qwen4Config config;
    auto schema = Qwen4Validator::get_expected_schema(config);
    
    CHECK(schema.size() == 49);  // 6 top + 14 common + 7 ssm + 10 attn + 6 ple + 6 mtp patterns
    
    auto has_pattern = [&schema](const std::string& p) {
        for (const auto& s : schema) {
            if (s.name_pattern == p) return true;
        }
        return false;
    };
    
    CHECK(has_pattern("token_embd.weight"));
    CHECK(has_pattern("per_layer_token_embd.weight"));
    CHECK(has_pattern("blk.*.ffn_gate_exps.weight"));
    CHECK(has_pattern("blk.*.ssm_out.weight"));
    CHECK(has_pattern("blk.*.indexer.q_proj.weight"));
    CHECK(has_pattern("blk.*.ple_key.weight"));
    CHECK(has_pattern("blk.*.nextn.hnorm.weight"));
    
    // Expert tensors must be the stacked 3-D form
    for (const auto& s : schema) {
        if (s.name_pattern == "blk.*.ffn_gate_exps.weight") {
            CHECK(s.expected_dims.size() == 3);
            CHECK(s.expected_dims[2] == config.num_routed_experts);
        }
    }
    
    std::cout << "PASSED\n";
}

void test_error_formatting() {
    std::cout << "Test: Validation error formatting... ";
    
    std::vector<ValidationErrorDetail> errors;
    errors.push_back(ValidationErrorDetail{
        ValidationError::MissingTensor,
        "test.tensor",
        "Test error message",
        {1024, 512},
        {2048, 256}
    });
    
    std::string formatted = Qwen4Validator::format_validation_errors(errors);
    CHECK(formatted.find("test.tensor") != std::string::npos);
    CHECK(formatted.find("Test error message") != std::string::npos);
    
    std::cout << "PASSED\n";
}

void test_validation_error_types() {
    std::cout << "Test: ValidationError enum values... ";
    
    CHECK(ValidationError::MissingTensor != ValidationError::IncorrectShape);
    CHECK(ValidationError::IncorrectShape != ValidationError::IncorrectType);
    CHECK(ValidationError::UnexpectedTensor != ValidationError::MetadataMismatch);
    CHECK(ValidationError::UnverifiedSize != ValidationError::SchemaMismatch);
    
    std::cout << "PASSED\n";
}

// End-to-end validation against a real Qwen4 GGUF.
// Set NEURALIX_TEST_GGUF=/path/to/model.gguf to enable; skipped otherwise.
void test_real_model_optional() {
    std::cout << "Test: Real model end-to-end validation... ";
    
    const char* path = std::getenv("NEURALIX_TEST_GGUF");
    if (!path) {
        std::cout << "SKIPPED (set NEURALIX_TEST_GGUF to enable)\n";
        return;
    }
    
    auto result = GGUFParser::parse_file(path);
    CHECK(result.has_value());
    if (!result.has_value()) {
        std::cerr << "  parse error: " << result.error().message << "\n";
        return;
    }
    
    auto& file = result.value();
    auto report = Qwen4Validator::validate_detailed(file);
    
    if (!report.ok) {
        std::cerr << report.to_string();
    }
    CHECK(report.ok);
    CHECK(report.errors.empty());
    CHECK(file.tensors.size() == 912);
    
    // Engram streamer end-to-end: page + fetch the real 11.26 GiB IQ4_NL
    // table (per_layer_token_embd.weight [128, 160003584]) through the LRU
    // staging path and verify byte-identical data vs the mmap source.
    {
        const TensorInfo* engram = file.find_tensor("per_layer_token_embd.weight");
        CHECK(engram != nullptr);
        if (engram) {
            CHECK(engram->dimensions.size() == 2);
            CHECK(engram->dimensions[0] == 128);
            CHECK(engram->dimensions[1] == 160003584);
            CHECK(engram->type == GGUFType::IQ4_NL);
            CHECK(engram->size_bytes == 160003584ULL * 72);  // 4 blocks * 18 B per row
            
            auto data = file.get_tensor_data(*engram);
            CHECK(!data.empty());
            
            ::neuralix::memory::EngramStreamer::Config ecfg;
            ecfg.page_rows = 4096;             // small pages for the test
            ecfg.row_bytes = 72;               // IQ4_NL: 128 weights * 18/32
            ecfg.max_pages = 2;                // force eviction
            
            ::neuralix::memory::EngramStreamer streamer(data.data(), engram->dimensions[1], ecfg);
            CHECK(streamer.page_count() == 39064);  // ceil(160003584/4096); last page partial (1536 rows)
            
            // Rows across three different pages + one in the last page
            const uint64_t test_rows[] = {0, 4095, 4096, 12345678, 160003583};
            for (uint64_t row : test_rows) {
                const uint8_t* got = streamer.fetch_row(row);
                CHECK(got != nullptr);
                CHECK(std::memcmp(got, data.data() + row * 72, 72) == 0);
            }
            
            // Eviction happened during the walk (5 rows span >= 3 distinct
            // pages with only 2 staging slots) and refetched data stays correct
            CHECK(streamer.telemetry().evictions >= 1);
            const uint8_t* again = streamer.fetch_row(12345678);
            CHECK(std::memcmp(again, data.data() + 12345678 * 72, 72) == 0);
        }
    }
    
    GGUFParser::munmap(file.data_ptr, file.data_size);
    std::cout << "PASSED (912 tensors + engram streaming, "
              << report.warnings.size() << " warnings)\n";
}

int main() {
    std::cout << "\n=== Tensor Validator Unit Tests ===\n\n";
    
    try {
        test_qwen4_config_defaults();
        test_empty_file_fails();
        test_unexpected_tensor_detected();
        test_schema_generation();
        test_error_formatting();
        test_validation_error_types();
        test_real_model_optional();
        
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED with exception: " << e.what() << "\n\n";
        return 1;
    }
}