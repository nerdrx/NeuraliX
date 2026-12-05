// neuralix_inspect: parse a GGUF file and dump metadata + tensor summary.
// M1 validation tool — proves the zero-copy loader works on a real model.
#include "gguf/gguf_parser.hpp"
#include "gguf/tensor_validator.hpp"
#include <iostream>
#include <iomanip>
#include <map>

using namespace neuralix::gguf;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: neuralix_inspect <file.gguf> [--validate]\n";
        return 1;
    }
    
    std::filesystem::path path = argv[1];
    bool validate = argc > 2 && std::string(argv[2]) == "--validate";
    
    auto result = GGUFParser::parse_file(path);
    if (!result.has_value()) {
        std::cerr << "Parse failed: [" << static_cast<int>(result.error().code)
                  << "] " << result.error().message << "\n";
        return 1;
    }
    
    auto& file = result.value();
    
    std::cout << "=== GGUF File Summary ===\n";
    std::cout << "Version:        " << file.version << "\n";
    std::cout << "Tensor count:   " << file.tensor_count << "\n";
    std::cout << "Metadata KV:    " << file.metadata_kv_count << "\n";
    std::cout << "Parsed tensors: " << file.tensors.size() << "\n";
    std::cout << "Data size:      " << file.data_size / (1024.0 * 1024 * 1024) << " GiB\n";
    std::cout << "Data offset:    " << file.tensor_data_offset << "\n\n";
    
    // Quant type histogram + total bytes per type
    std::map<std::string, std::pair<size_t, size_t>> type_stats; // {count, bytes}
    size_t total_bytes = 0;
    size_t zero_size_count = 0;
    for (const auto& t : file.tensors) {
        auto& stats = type_stats[t.type_name()];
        stats.first++;
        stats.second += t.size_bytes;
        total_bytes += t.size_bytes;
        if (t.size_bytes == 0) zero_size_count++;
    }
    
    std::cout << "=== Quant Type Histogram ===\n";
    for (const auto& [type, stats] : type_stats) {
        std::cout << std::left << std::setw(10) << type
                  << std::setw(8) << stats.first << " tensors"
                  << std::setw(12) << (stats.second / (1024.0 * 1024)) << " MiB\n";
    }
    std::cout << "Total weight bytes: " << total_bytes / (1024.0 * 1024 * 1024) << " GiB\n";
    if (zero_size_count > 0) {
        std::cout << "WARNING: " << zero_size_count << " tensors with unverified size (0)\n";
    }
    std::cout << "\n=== First 40 Tensors ===\n";
    for (size_t i = 0; i < std::min<size_t>(40, file.tensors.size()); ++i) {
        const auto& t = file.tensors[i];
        std::cout << std::left << std::setw(50) << t.name
                  << std::setw(8) << t.type_name();
        for (uint32_t d : t.dimensions) std::cout << " " << d;
        std::cout << "  [" << t.size_bytes << " B @ " << t.offset << "]\n";
    }
    
    // Search for interesting tensor name patterns
    std::cout << "\n=== Pattern Search ===\n";
    const char* patterns[] = {
        "token_embd", "output_norm", "rope", "attn_q", "attn_k", "attn_v",
        "ffn_gate_inp", "exps", "shared", "mtp", "engram", "deltanet",
        "sparse", "indexer", "residual", "ssm", "conv"
    };
    for (const char* p : patterns) {
        size_t count = 0;
        for (const auto& t : file.tensors) {
            if (t.name.find(p) != std::string::npos) count++;
        }
        if (count > 0) {
            std::cout << std::left << std::setw(20) << p << count << " tensors\n";
        }
    }
    
    // Show one full example of each unique tensor name "shape family"
    std::cout << "\n=== Sample Tensor Names (first match per prefix) ===\n";
    std::map<std::string, bool> seen_prefix;
    for (const auto& t : file.tensors) {
        // Extract prefix up to last dot-separated numeric component
        std::string prefix = t.name;
        size_t pos;
        while ((pos = prefix.find_last_of('.')) != std::string::npos) {
            prefix = prefix.substr(0, pos);
            // Check if last component is numeric
            size_t last_dot = prefix.find_last_of('.');
            std::string last = last_dot == std::string::npos ? prefix : prefix.substr(last_dot + 1);
            bool numeric = !last.empty();
            for (char c : last) if (!isdigit(c)) { numeric = false; break; }
            if (!numeric) break;
        }
        if (!seen_prefix.count(prefix)) {
            seen_prefix[prefix] = true;
            std::cout << t.name << "\n";
        }
    }
    
    if (validate) {
        std::cout << "\n=== Qwen4 Validation ===\n";
        auto report = Qwen4Validator::validate_detailed(file);
        std::cout << report.to_string();
        if (!report.ok) return 1;
    }
    
    GGUFParser::munmap(file.data_ptr, file.data_size);
    return 0;
}