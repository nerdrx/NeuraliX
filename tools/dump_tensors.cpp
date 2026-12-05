// dump_tensors: small GGUF utility — dumps every tensor (name, type, dims)
// as TSV, or with --plan builds a runtime::ModelPlan from the tensor
// inventory and prints the derived topology (pattern + geometry).
// Model path: argv[1] or $NEURALIX_TEST_GGUF when argv is omitted.
#include "gguf/gguf_parser.hpp"
#include "runtime/model_plan.hpp"
#include <cstdlib>
#include <iostream>
#include <filesystem>

int main(int argc, char** argv) {
    std::string path;
    bool show_plan = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--plan") show_plan = true;
        else if (path.empty()) path = a;
        else { std::cerr << "usage: dump_tensors [<gguf>] [--plan]\n"; return 1; }
    }
    if (path.empty()) {
        if (const char* env = std::getenv("NEURALIX_TEST_GGUF")) path = env;
    }
    if (path.empty()) {
        std::cerr << "usage: dump_tensors <gguf> [--plan]  (or set NEURALIX_TEST_GGUF)\n";
        return 1;
    }

    auto res = neuralix::gguf::GGUFParser::parse_file(std::filesystem::path(path));
    if (!res.has_value()) {
        std::cerr << "parse failed: " << res.error().message << "\n";
        return 1;
    }
    const auto& f = res.value();

    if (show_plan) {
        std::vector<neuralix::runtime::TensorSpec> inv;
        inv.reserve(f.tensors.size());
        for (const auto& t : f.tensors) {
            inv.push_back({t.name, t.dimensions});
        }
        try {
            const auto plan = neuralix::runtime::build_plan(inv);
            std::cout << "layers=" << plan.n_layers << " pattern=" << plan.pattern() << "\n";
            std::cout << "n_embd=" << plan.n_embd << " vocab=" << plan.vocab
                      << " hc=" << plan.hc << " low_rank=" << plan.low_rank << "\n";
            std::cout << "head_dim=" << plan.head_dim << " n_head_q=" << plan.n_head_q
                      << " n_head_kv=" << plan.n_head_kv << "\n";
            std::cout << "ssm_state=" << plan.ssm_state << " ssm_inner=" << plan.ssm_inner
                      << " ssm_k_heads=" << plan.ssm_k_heads
                      << " ssm_conv_kernel=" << plan.ssm_conv_kernel << "\n";
            std::cout << "idx_dim=" << plan.idx_dim << " n_idx_head=" << plan.n_idx_head
                      << " idx_top_k=" << plan.idx_top_k << " kpool=" << plan.kpool << "\n";
            std::cout << "ple: ngram=" << plan.ple_ngram
                      << " heads_per_ngram=" << plan.ple_heads_per_ngram
                      << " conv_kernel=" << plan.ple_conv_kernel
                      << " emb_dim=" << plan.ple_emb_dim << "\n";
            for (const auto& b : plan.blocks) {
                std::cout << "blk." << b.index << " "
                          << (b.kind == neuralix::runtime::LayerKind::Recurrent ? "R" : "F")
                          << (b.ple ? " +PLE" : "")
                          << " experts=" << b.n_experts << "/" << b.expert_used
                          << " ffn=" << b.expert_ffn
                          << (b.shared_expert ? " +shared" : "") << "\n";
            }
            std::cout << (plan.valid() ? "plan: VALID\n" : "plan: INVALID\n");
            return plan.valid() ? 0 : 1;
        } catch (const std::exception& e) {
            std::cerr << "build_plan failed: " << e.what() << "\n";
            return 1;
        }
    }

    for (const auto& t : f.tensors) {
        std::cout << t.name << "\t" << t.type_name() << "\t";
        for (auto d : t.dimensions) std::cout << d << "x";
        std::cout << "\n";
    }
    return 0;
}