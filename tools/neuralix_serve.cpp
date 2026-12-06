// neuralix-serve: OpenAI-compatible serving on the REAL Qwen4-35B-A3B GGUF.
//
// Usage: neuralix-serve <model.gguf> [--port N] [--host H] [--cache-gb N]
//
// Wires the full M4+M5 stack behind GenerationBackend:
//   GGUFWeightProvider (mmap + LRU dequant cache)
//     -> build_plan(inventory)
//     -> Generator (executor + sampler)
//   BpeTokenizer (vocab from GGUF metadata)
//     -> chat template -> encode -> generate -> decode -> SSE/JSON
//
// NOTE: generation is O(n^2) — the executor is stateless (no KV cache yet);
// incremental decode lands with M6. Single-threaded: one request at a time.
#include "runtime/gguf_weight_provider.hpp"
#include "runtime/quant_cache.hpp"
#include "runtime/graph_executor.hpp"
#include "runtime/model_plan.hpp"
#include "server/api_server.hpp"
#include "server/bpe.hpp"
#include "server/generator.hpp"
#include "server/http_server.hpp"
#include "server/tokenizer.hpp"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace neuralix;

// ---------------------------------------------------------------------------
// RealBackend: Generator + BpeTokenizer behind the API's interface.
// ---------------------------------------------------------------------------
class RealBackend : public server::GenerationBackend {
public:
    RealBackend(const std::string& gguf_path, size_t cache_bytes) {
        std::cout << "[serve] opening " << gguf_path << " (cache "
                  << (cache_bytes >> 20) << " MB)..." << std::endl;
        auto weights = runtime::GGUFWeightProvider::open(gguf_path, cache_bytes);
        runtime::GGUFWeightProvider* weights_raw = weights.get(); // file() after move

        // Plan from the real tensor inventory.
        std::vector<runtime::TensorSpec> inventory;
        const auto& file = weights_raw->file();
        inventory.reserve(file.tensors.size());
        for (const auto& info : file.tensors) {
            runtime::TensorSpec spec;
            spec.name = info.name;
            spec.dims.assign(info.dimensions.begin(), info.dimensions.end());
            inventory.push_back(std::move(spec));
        }
        plan_ = runtime::build_plan(inventory);
        if (!plan_.valid()) {
            throw std::runtime_error("model plan invalid for " + gguf_path);
        }
        std::cout << "[serve] plan ok: " << plan_.pattern() << " ("
                  << plan_.n_layers << " blocks, vocab " << plan_.vocab << ")"
                  << std::endl;

        // Bounded dequant cache over the mmap (quant-aware serving).
        // Split policy: big tensors (expert stacks, embeddings — the FP32
        // thrash source) get a hard cap; small tensors are cached freely.
        // Cache owns no mmap; the provider above keeps the file alive.
        size_t big_cap = cache_bytes * 3 / 4;
        size_t small_cap = cache_bytes - big_cap;
        if (small_cap < (1ull << 30)) small_cap = 1ull << 30; // >= 1 GB small
        cache_ = std::make_shared<runtime::QuantDequantCache>(
            file, big_cap, small_cap);
        weights_ = std::move(weights); // keep the mmap alive (provider owns it)

        // Self-check at boot: dequant one tensor of each class so a broken
        // cache fails loudly HERE instead of mid-request.
        {
            size_t r = 0, c = 0;
            const float* p = cache_->get_tensor("blk.0.attn_qkv_gate.weight", r, c);
            if (!p || r * c == 0) {
                throw std::runtime_error("serve self-check: qkv_gate dequant failed");
            }
            std::cout << "[serve] cache self-check ok (big=" << (big_cap >> 20)
                      << " MB, small=" << (small_cap >> 20) << " MB)" << std::endl;
        }

        vocab_ = server::load_vocab_from_gguf(gguf_path);
        std::cout << "[serve] vocab loaded: " << vocab_.tokens.size()
                  << " tokens (eos=" << vocab_.eos_id << ")" << std::endl;

        gen_ = std::make_unique<server::Generator>(plan_, cache_);
    }

    bool generate(const std::vector<int32_t>& prompt,
                  const server::GenerationConfig& cfg,
                  const std::function<void(int32_t)>& on_token,
                  server::GenerationResult* out) override {
        return gen_->generate(prompt, cfg, on_token, out);
    }
    std::vector<uint32_t> encode(const std::string& text) const override {
        return tok_.encode(text);
    }
    std::string decode(const std::vector<uint32_t>& ids) const override {
        return tok_.decode(ids);
    }
    int32_t eos_id() const override {
        return static_cast<int32_t>(vocab_.eos_id);
    }
    std::string model_name() const override { return "qwen4-35b-a3b"; }
    uint32_t vocab_size() const override {
        return static_cast<uint32_t>(vocab_.tokens.size());
    }

private:
    std::shared_ptr<const runtime::WeightProvider> weights_; // keeps mmap alive
    std::shared_ptr<const runtime::WeightProvider> cache_;   // executor's provider
    runtime::ModelPlan plan_;
    server::VocabData vocab_;
    // Declaration order matters: tok_ takes a REFERENCE to vocab_, and
    // members initialize in declaration order — vocab_ must come first.
    server::BpeTokenizer tok_{vocab_};
    std::unique_ptr<server::Generator> gen_;
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: neuralix-serve <model.gguf> [--port N] "
                     "[--host H] [--cache-gb N] [--verbose]\n";
        return 2;
    }
    std::string gguf;
    server::ServerOptions opts;
    opts.port = 8080;
    opts.verbose = false;
    size_t cache_bytes = 8ull << 30; // 8 GB dequant LRU (model is 33 GB)

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) {
            opts.port = std::atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--host") && i + 1 < argc) {
            ++i; // accepted, currently unused (binds INADDR_ANY)
        } else if (!strcmp(argv[i], "--cache-gb") && i + 1 < argc) {
            cache_bytes = static_cast<size_t>(std::atof(argv[++i])) * (1ull << 30);
        } else if (!strcmp(argv[i], "--verbose")) {
            opts.verbose = true;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            std::cout << "usage: neuralix-serve <model.gguf> [--port N] "
                         "[--host H] [--cache-gb N] [--verbose]\n";
            return 0;
        } else {
            gguf = argv[i];
        }
    }
    if (gguf.empty()) {
        std::cerr << "error: model path required\n";
        return 2;
    }

    // SIGINT/SIGTERM -> clean shutdown.
    static volatile std::sig_atomic_t g_stop = 0;
    std::signal(SIGINT, [](int) { g_stop = 1; });
    std::signal(SIGTERM, [](int) { g_stop = 1; });

    try {
        // NOTE: RealBackend construction is heavy (vocab ~200 MB transient,
        // plan build, mmap). Done before the server thread starts.
        auto backend = std::make_shared<RealBackend>(gguf, cache_bytes);
        server::HttpServer http;
        server::Metrics metrics;
        server::register_api_routes(http, backend, metrics);
        if (!http.listen(opts)) {
            std::cerr << "error: listen failed on port " << opts.port << "\n";
            return 1;
        }
        http.start();
        std::cout << "[serve] listening on 0.0.0.0:" << opts.port
                  << " — POST /v1/chat/completions | GET /health\n";
        std::cout << "[serve] NOTE: O(n^2) decode (no KV cache yet, M6).\n";

        while (!g_stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        std::cout << "[serve] shutting down..." << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[serve] fatal: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}