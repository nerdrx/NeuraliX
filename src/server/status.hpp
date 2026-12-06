#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace neuralix::server {

// ---------------------------------------------------------------------------
// M5.6 live status framework (see PLAN_STATUS_DASHBOARD.md).
//
// Design: every dashboard panel is a StatusModule registered in a
// StatusRegistry. The server exposes GET /status (JSON, one object per
// module) and GET / (HTML page assembled from module html() fragments).
// Modules are independent: they read shared atomics, never each other.
// M6 panels (GPU, memory tier, speculative verifier) slot in the same way.
// ---------------------------------------------------------------------------

enum class RequestPhase : int {
    Idle = 0,    // no request in flight
    Prefill = 1, // processing the prompt
    Decode = 2,  // generating tokens
    Done = 3,    // finished (transient; request state resets to Idle after)
};

// Shared state for the ONE in-flight request (the M5 server is single-flight;
// a future batched executor extends this to a small ring — see plan).
struct RequestState {
    std::atomic<uint64_t> id{0};
    std::atomic<uint64_t> prompt_tokens{0};
    std::atomic<uint64_t> tokens_done{0};
    std::atomic<uint64_t> tokens_requested{0};
    std::atomic<int> phase{static_cast<int>(RequestPhase::Idle)};
    // Per-request cancel channel (M5.6): the token that was requested to be
    // cancelled. The generating request compares it against its own
    // GenerationConfig::cancel_token — cancelling request A never aborts
    // request B (M6-concurrency-safe; M5 is single-flight anyway).
    std::atomic<uint64_t> cancel_token{0};
    // Set by the handler when generation starts; modules compute elapsed/ETA.
    std::chrono::steady_clock::time_point start{};
    // Rolling decode throughput (tokens/sec), written by the progress hook.
    std::atomic<double> tok_per_sec{0.0};
};

// Progress hook the Generator fires: (phase, tokens_done, tokens_total).
// Fired once with Prefill before the first forward, then per sampled token
// with Decode. The hook also observes the cancel channel and may stop
// generation early by returning false.
using ProgressHook =
    std::function<bool(RequestPhase phase, uint64_t tokens_done, uint64_t tokens_total)>;

// Per-request cancel rule (shared by RealBackend and tests): a cancelled
// token aborts a generation only when the generation owns that exact token.
// token 0 means "no scope" — never aborts.
inline bool cancel_targeted(uint64_t cancelled_token, uint64_t my_token) {
    return my_token != 0 && cancelled_token == my_token;
}

// One finished request, kept in a bounded ring for the HistoryModule.
// M5.8: verbose llama-swap-style logging — timestamp, caller source,
// task label, and the prefill/decode time split.
struct RequestRecord {
    uint64_t id = 0;
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
    double latency_sec = 0.0;
    double tok_per_sec = 0.0;
    std::string finish; // "stop" | "length" | "abort" | "error"
    uint64_t at_ms = 0; // wall-clock ms of completion (0 = fill at record time)
    std::string source; // caller identity (peer ip:"port"), "" = unknown
    std::string task;   // "chat" | "completion" | ...
    double prefill_sec = 0.0; // prompt-processing time (0 = not measured)
    double decode_sec = 0.0;  // token-generation time (0 = not measured)
};

// Recent errors, bounded ring (ErrorModule).
struct ErrorRecord {
    uint64_t at_ms = 0; // ms since epoch
    uint64_t request_id = 0;
    std::string message;
};

// Process-wide status core. Owned by neuralix-serve; modules hold pointers.
// All mutable fields are atomics or guarded by the server thread (single
// handler thread), so /status reads are lock-free.
struct ServerStatus {
    // Boot facts (written once before the server starts).
    std::string model_name;
    std::string model_path;
    uint64_t cache_big_cap = 0;
    uint64_t cache_small_cap = 0;

    // Live cache counters (QuantDequantCache publishes into these, or the
    // CacheModule reads the cache directly — serve tool wires one or the other).
    std::atomic<uint64_t> cache_big_bytes{0};
    std::atomic<uint64_t> cache_small_bytes{0};
    std::atomic<uint64_t> cache_hits{0};
    std::atomic<uint64_t> cache_misses{0};
    std::atomic<uint64_t> cache_evictions{0};

    // Process counters.
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> tokens_total{0};        // generated tokens
    std::atomic<uint64_t> prompt_tokens_total{0}; // processed (prefill) tokens
    std::chrono::steady_clock::time_point boot = std::chrono::steady_clock::now();

    RequestState req;

    // Bounded rings (server-thread only; no locking needed — /status is
    // served by the same thread that mutates them).
    std::vector<RequestRecord> history; // oldest first, cap 20
    std::vector<ErrorRecord> errors;    // oldest first, cap 10
    static constexpr size_t kHistoryCap = 20;
    static constexpr size_t kErrorCap = 10;

    void record_request(const RequestRecord& r);
    void record_error(uint64_t request_id, const std::string& message);
};

// ---------------------------------------------------------------------------
// StatusModule: the pluggable panel interface.
// ---------------------------------------------------------------------------
class StatusModule {
public:
    virtual ~StatusModule() = default;

    // Unique panel name — becomes the JSON key under "modules".
    virtual std::string name() const = 0;

    // JSON fragment for GET /status (a JsonValue-serializable string is NOT
    // assumed; modules return already-dumped JSON objects via json.hpp).
    virtual std::string json() const = 0;

    // Optional HTML fragment for the GET / page (empty = JSON-only module).
    // Fragments must be self-contained markup using the page's CSS classes
    // (see page_shell); they may include a <script> that polls /status.
    virtual std::string html() const { return std::string(); }

    // Called once per dashboard poll — modules that sample time series
    // (sparklines) append here. Must be cheap and non-blocking.
    virtual void on_poll() {}
};

// Registry: owns modules, assembles /status and / responses.
class StatusRegistry {
public:
    void add(std::unique_ptr<StatusModule> mod);

    // {"ts": <ms>, "modules": {"<name>": <module json>, ...}}
    std::string json_all() const;

    // Full HTML page: shell + every module's html() fragment.
    std::string html_all() const;

    // Poll every module (sparkline sampling etc.).
    void poll_all();

    size_t size() const { return modules_.size(); }

private:
    std::vector<std::unique_ptr<StatusModule>> modules_;
};

// The page shell (HTML + CSS + polling JS) with a {{MODULES}} insertion
// point. Exposed for tests.
std::string page_shell();

} // namespace neuralix::server