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
#include <chrono>
#include "runtime/gguf_weight_provider.hpp"
#include "runtime/quant_cache.hpp"
#include "runtime/graph_executor.hpp"
#ifdef NEURALIX_WITH_HIP
#include "runtime/hip_gemv_backend.hpp" // GPU build line only (hipcc)
#endif
#include "runtime/model_plan.hpp"
#include "server/api_server.hpp"
#include "server/bpe.hpp"
#include "server/generator.hpp"
#include "server/http_server.hpp"
#include "server/status.hpp"
#include "server/status_modules.hpp"
#include "server/tokenizer.hpp"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace neuralix;

// ---------------------------------------------------------------------------
// RealBackend: Generator + BpeTokenizer behind the API's interface.
// ---------------------------------------------------------------------------
class RealBackend : public server::GenerationBackend {
public:
    // gpu_backend (optional, caller-owned): attached to the internal
    // executor BEFORE construction-time generate() calls can race. Must
    // outlive the backend.
    RealBackend(const std::string& gguf_path, size_t cache_bytes,
                server::ServerStatus& status,
                runtime::GemvBackend* gpu_backend = nullptr)
        : status_(&status), gemv_backend_(gpu_backend) {
        // M6.5: boot-phase timing — load speed is a benchmark target
        // (llama.cpp: ~10 s). Print each phase so the slow one is named.
        auto t0 = std::chrono::steady_clock::now();
        auto lap = [&](const char* phase) {
            auto now = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(now - t0).count();
            std::cout << "[serve] boot: " << phase << " @" << (int)ms << "ms"
                      << std::endl;
            t0 = now;
        };
        std::cout << "[serve] opening " << gguf_path << " (cache "
                  << (cache_bytes >> 20) << " MB)..." << std::endl;
        auto weights = runtime::GGUFWeightProvider::open(gguf_path, cache_bytes);
        lap("mmap open");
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
        lap("plan build");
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
            lap("cache self-check");
        }

        vocab_ = server::load_vocab_from_gguf(gguf_path);
        lap("vocab load");
        std::cout << "[serve] vocab loaded: " << vocab_.tokens.size()
                  << " tokens (eos=" << vocab_.eos_id << ")" << std::endl;

        gen_ = std::make_unique<server::Generator>(plan_, cache_);
        // M6.2: optional GPU logits-head offload. Attached by the caller
        // when built with the HIP backend (see --gpu flag path in main);
        // plain CPU builds never attach and keep identical behavior.
        if (gemv_backend_) {
            gen_->set_gemv_backend(gemv_backend_);
            std::cout << "[serve] GPU gemv backend attached (logits-head offload)"
                      << std::endl;
        }

        // Publish boot facts for the dashboard modules.
        status_->model_name = model_name();
        status_->model_path = gguf_path;
        status_->cache_big_cap = big_cap;
        status_->cache_small_cap = small_cap;
    }

    bool generate(const std::vector<int32_t>& prompt,
                  const server::GenerationConfig& cfg,
                  const std::function<void(int32_t)>& on_token,
                  server::GenerationResult* out) override {
        // M5.7: the worker pool serves many connections concurrently, but
        // GraphExecutor keeps mutable scratch and the dequant caches are not
        // thread-safe — model executions are SERIALIZED here until M6 gives
        // us per-worker executors + a synchronized cache. I/O, dashboard
        // polls, and non-generation endpoints stay fully parallel.
        std::lock_guard<std::mutex> gen_lock(gen_mtx_);
        // M5.6: fill live request state, then generate with a progress hook
        // that publishes decode progress and observes client-cancel.
        server::RequestState& rq = status_->req;
        const uint64_t rid = rq.id.fetch_add(1) + 1;
        rq.prompt_tokens.store(prompt.size());
        rq.tokens_done.store(0);
        rq.tokens_requested.store(static_cast<uint64_t>(cfg.max_new_tokens));
        rq.tok_per_sec.store(0.0);
        rq.start = std::chrono::steady_clock::now();
        rq.phase.store(static_cast<int>(server::RequestPhase::Prefill));
        status_->requests_total.fetch_add(1, std::memory_order_relaxed);

        const auto t0 = std::chrono::steady_clock::now();
        // M5.8: prefill/decode time split — the first Decode hook firing
        // marks prefill completion (prompt processed + first token sampled).
        std::chrono::steady_clock::time_point t_prefill_end{};
        bool prefill_measured = false;
        // Per-request cancel: abort ONLY if the cancelled token is ours.
        const uint64_t my_token = cfg.cancel_token;
        auto hook = [this, &rq, t0, my_token, &t_prefill_end,
                     &prefill_measured](server::RequestPhase phase,
                                        uint64_t done, uint64_t) -> bool {
            rq.phase.store(static_cast<int>(phase));
            rq.tokens_done.store(done);
            if (phase == server::RequestPhase::Decode && !prefill_measured) {
                prefill_measured = true;
                t_prefill_end = std::chrono::steady_clock::now();
            }
            if (phase == server::RequestPhase::Decode && done > 0) {
                const double el = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
                if (el > 0.0) rq.tok_per_sec.store(static_cast<double>(done) / el);
            }
            // Client-cancel channel: only OUR token aborts us.
            return !server::cancel_targeted(rq.cancel_token.load(), my_token);
        };

        server::GenerationResult local;
        server::GenerationResult& res = out ? *out : local;
        const bool ok = gen_->generate(prompt, cfg, on_token, &res, hook);

        // Record the finished request (history ring + counters).
        const double lat = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        server::RequestRecord rec;
        rec.id = rid;
        rec.prompt_tokens = prompt.size();
        rec.completion_tokens = res.generated.size();
        rec.latency_sec = lat;
        rec.tok_per_sec = lat > 0 ? static_cast<double>(res.generated.size()) / lat : 0.0;
        rec.finish = res.finish == server::FinishReason::StopToken
                         ? "stop"
                         : res.finish == server::FinishReason::Aborted ? "abort" : "length";
        // M5.8: verbose request log fields (llama-swap style).
        rec.source = cfg.source;
        rec.task = cfg.task;
        if (prefill_measured) {
            rec.prefill_sec = std::chrono::duration<double>(t_prefill_end - t0).count();
            rec.decode_sec = lat > rec.prefill_sec ? lat - rec.prefill_sec : 0.0;
        }
        status_->record_request(rec);
        rq.phase.store(static_cast<int>(server::RequestPhase::Idle));
        // Owner clears a cancel that targeted us, so a stale token can't
        // affect a later request (tokens are monotonic, but be tidy).
        if (my_token != 0) {
            uint64_t expected = my_token;
            rq.cancel_token.compare_exchange_strong(expected, 0ULL);
        }
        return ok;
    }

    uint64_t reserve_cancel_token() override {
        return ++cancel_token_seq_; // 0 stays reserved as "no scope"
    }
    void request_cancel(uint64_t token) override {
        if (token != 0) status_->req.cancel_token.store(token);
    }

    // Live dequant cache (for the dashboard CacheModule, registered after
    // construction — the cache outlives RealBackend via shared_ptr).
    const runtime::QuantDequantCache* weight_cache() const {
        return static_cast<const runtime::QuantDequantCache*>(cache_.get());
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
    server::ServerStatus* status_;                            // dashboard core
    std::atomic<uint64_t> cancel_token_seq_{0};              // M5.6 cancel tokens
    std::mutex gen_mtx_;                                     // M5.7 serialize model runs
    runtime::GemvBackend* gemv_backend_ = nullptr;              // M6.2: caller-owned GPU offload
    std::shared_ptr<const runtime::WeightProvider> weights_; // keeps mmap alive
    std::shared_ptr<const runtime::WeightProvider> cache_;   // executor's provider
    runtime::ModelPlan plan_;
    server::VocabData vocab_;
    // Declaration order matters: tok_ takes a REFERENCE to vocab_, and
    // members initialize in declaration order — vocab_ must come first.
    server::BpeTokenizer tok_{vocab_};
    std::unique_ptr<server::Generator> gen_;
};

#ifdef NEURALIX_WITH_HIP
// M6.3: expose the GPU backend's counters on /status. SILENT CPU FALLBACK
// burned the M6.2b verification (OOMs invisible behind "attached" log
// lines) — every backend call/failure must be observable.
class BackendStatusModule : public server::StatusModule {
public:
    explicit BackendStatusModule(const runtime::HipGemvBackend* be) : be_(be) {}
    std::string name() const override { return "backend"; }
    std::string json() const override {
        char buf[640];
        std::snprintf(buf, sizeof(buf),
            "{\"gemv_cached_bytes\":%llu,\"gemv_cache_hits\":%llu,"
            "\"gemv_cache_misses\":%llu,\"moe_calls\":%llu,\"moe_hits\":%llu,"
            "\"moe_misses\":%llu,\"moe_failures\":%llu,\"moe_cached_bytes\":%llu}",
            (unsigned long long)be_->cached_bytes(),
            (unsigned long long)be_->cache_hits(),
            (unsigned long long)be_->cache_misses(),
            (unsigned long long)be_->moe_calls(),
            (unsigned long long)be_->moe_hits(),
            (unsigned long long)be_->moe_misses(),
            (unsigned long long)be_->moe_failures(),
            (unsigned long long)be_->moe_cached_bytes());
        return buf;
    }
    std::string html() const override {
        return "<div class=\"panel\"><h3>gpu backend</h3>"
               "<div class=\"dim\">live counters on /status (backend)</div></div>";
    }
private:
    const runtime::HipGemvBackend* be_;
};
#endif // NEURALIX_WITH_HIP

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: neuralix-serve <model.gguf> [--port N] "
                     "[--host H] [--cache-gb N] [--gpu-gb N] [--gpu-moe-gb N] [--verbose]\n";
        return 2;
    }
    std::string gguf;
    server::ServerOptions opts;
    opts.port = 8080;
    opts.verbose = false;
    size_t cache_bytes = 8ull << 30; // 8 GB dequant LRU (model is 33 GB)
    size_t gpu_cap_gb = 0;           // 0 = CPU only; >0 attaches the HIP backend
    double gpu_moe_cap_gb = 0.0;     // M6.3: device LRU budget for native-quant MoE stacks
                                     // (0 = MoE stays on CPU). DOUBLE: a
                                     // fractional budget like 0.8 is normal
                                     // here — one layer triple is ~0.42 GB.
                                     // (size_t cast would truncate it to 0
                                     // and silently disable the path.)

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) {
            opts.port = std::atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--host") && i + 1 < argc) {
            ++i; // accepted, currently unused (binds INADDR_ANY)
        } else if (!strcmp(argv[i], "--cache-gb") && i + 1 < argc) {
            cache_bytes = static_cast<size_t>(std::atof(argv[++i])) * (1ull << 30);
        } else if (!strcmp(argv[i], "--workers") && i + 1 < argc) {
            opts.workers = std::atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--gpu-gb") && i + 1 < argc) {
            gpu_cap_gb = static_cast<size_t>(std::atof(argv[++i]));
        } else if (!strcmp(argv[i], "--gpu-moe-gb") && i + 1 < argc) {
            gpu_moe_cap_gb = std::atof(argv[++i]); // keep the fraction!
        } else if (!strcmp(argv[i], "--verbose")) {
            opts.verbose = true;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            std::cout << "usage: neuralix-serve <model.gguf> [--port N] "
                         "[--host H] [--cache-gb N] [--gpu-gb N] [--gpu-moe-gb N] [--verbose]\n";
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
        // M5.6: dashboard state + module registry (before the backend so
        // RealBackend can publish boot facts into it).
        server::ServerStatus status;
        server::StatusRegistry registry;
        registry.add(server::make_request_module(status));
        registry.add(server::make_system_module(status));
        registry.add(server::make_history_module(status));
        registry.add(server::make_throughput_module(status));
        registry.add(server::make_error_module(status));
        registry.add(server::make_info_module(status));

        // M6.2: GPU logits-head offload — ONLY in the hipcc-built binary
        // (NEURALIX_WITH_HIP define set by the GPU build line; the plain
        // CMake build never defines it and keeps --gpu-gb a no-op with a
        // warning). Caller-owned backend must outlive the server.
        std::unique_ptr<runtime::GemvBackend> gpu_backend;
#ifdef NEURALIX_WITH_HIP
        // Backend exists when EITHER offload budget is set: --gpu-gb alone
        // (logits head), --gpu-moe-gb alone (MoE only; the 2 GB FP32 logits
        // W simply fails to cache and gemv() returns false => CPU path), or
        // both.
        if (gpu_cap_gb > 0 || gpu_moe_cap_gb > 0) {
            gpu_backend = std::make_unique<runtime::HipGemvBackend>(
                gpu_cap_gb * (1ull << 30),
                static_cast<size_t>(gpu_moe_cap_gb * (1ull << 30)));
            std::cout << "[serve] --gpu-gb " << gpu_cap_gb
                      << ": HIP gemv backend attached (device-weight LRU)";
            if (gpu_moe_cap_gb > 0)
                std::cout << ", --gpu-moe-gb " << gpu_moe_cap_gb
                          << " (fused native-quant MoE)";
            std::cout << std::endl;
            registry.add(std::make_unique<BackendStatusModule>(
                static_cast<runtime::HipGemvBackend*>(gpu_backend.get())));
        }
#else
        if (gpu_cap_gb > 0 || gpu_moe_cap_gb > 0) {
            std::cerr << "warning: --gpu-gb/--gpu-moe-gb ignored (binary "
                         "built without NEURALIX_WITH_HIP)\n";
        }
#endif

        // NOTE: RealBackend construction is heavy (vocab ~200 MB transient,
        // plan build, mmap). Done before the server thread starts.
        auto backend = std::make_shared<RealBackend>(
            gguf, cache_bytes, status, gpu_backend.get());
        // CacheModule reads the live cache's atomics (registered after the
        // backend exists; the shared_ptr keeps it alive for the server).
        registry.add(server::make_cache_module(*backend->weight_cache()));
        server::HttpServer http;
        server::Metrics metrics;
        server::register_api_routes(http, backend, metrics);

        // GET /status — aggregated module JSON (machines).
        http.route("GET", "/status",
                   [&registry](const server::HttpRequest&, server::HttpResponse& res,
                               server::SseStream&) {
                       registry.poll_all();
                       res.set("content-type", "application/json");
                       res.body = registry.json_all();
                       return 200;
                   });
        // GET / — the dashboard page itself (humans).
        http.route("GET", "/",
                   [&registry](const server::HttpRequest&, server::HttpResponse& res,
                               server::SseStream&) {
                       res.set("content-type", "text/html; charset=utf-8");
                       res.body = registry.html_all();
                       return 200;
                   });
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