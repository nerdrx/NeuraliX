# NeuraliX M5.6 — Live Status & Dashboard

**Status**: SHIPPED v2 (2026-12-06) — implemented, tested, live-verified.
Deviations: routes registered in the serve tool instead of api_server (less invasive;
api_server only gained the cancel channel); CacheModule reads the live cache's
atomics directly via RealBackend::weight_cache(). Plan committed before code, per user request.
v2 adds a modular provider architecture + the features a real serving dashboard needs
(cancel, history, throughput sparkline, system/error visibility).
**Motivation**: the first real-model request has no ETA, no progress %, and no way to see
inflight state while it grinds on CPU. A watcher needs *something to look at*.

## Goals

1. **Live progress**: every inflight request exposes phase (prefill/decode), tokens done,
   tokens requested, elapsed, tok/s, and an ETA estimate.
2. **Server state**: model loaded, cache fill (big/small pools, hits/misses/evictions),
   memory pressure (RSS), uptime, request counters.
3. **Human-readable web UI** at `GET /` — auto-refreshing page (no JS framework; a tiny
   fetch loop is enough). JSON for machines at `GET /status`.
4. **Modular**: every panel is a pluggable `StatusModule` — the M6 GPU panel, a
   speculative-decoding panel, etc. slot in without touching the server or the page.
5. **Operational usefulness**: request cancel on client disconnect, recent-request
   history, throughput sparkline, recent errors, build/config info.

## Non-goals (deferred)

- Batch display (the M5 server is single-flight; batches arrive with M6).
- Auth/multi-user. Localhost tool, not a product.
- Streaming the dashboard itself over SSE (polling at 1-2 s is fine and simpler).

## Design

### 1. Modular architecture: `StatusModule` (src/server/status.hpp)

Every dashboard panel is a module. The server owns a `StatusRegistry`; modules are
registered at boot and never need to know about each other:

```
class StatusModule {
public:
    virtual ~StatusModule() = default;
    virtual std::string name() const = 0;          // "cache", "request", "system", ...
    // JSON fragment for /status (merged under the module name).
    virtual std::string json() const = 0;
    // Optional HTML fragment for GET / (empty = JSON-only module).
    virtual std::string html() const { return ""; }
    // Optional: called once per dashboard poll for modules needing sampling
    // (e.g. sparkline history append). Default no-op.
    virtual void on_poll() {}
};

class StatusRegistry {
    void add(std::unique_ptr<StatusModule>);
    std::string json_all() const;   // {"modules": {name: {...}, ...}, "ts": ...}
    std::string html_all() const;   // concatenates module html() into the page shell
};
```

Shipped modules (each in its own translation unit, independently testable):

| Module | Shows | Source of truth |
|---|---|---|
| `RequestModule` | phase, tokens done/total, elapsed, tok/s, ETA (null until ≥1 token), cancel state | `ServerStatus` request state (filled by api_server + generator hook) |
| `CacheModule` | big/small pool fill vs caps, hits/misses/evictions, fill % bars | `QuantDequantCache` atomics |
| `SystemModule` | RSS (proc/self/statm), uptime, CPU load (proc/stat delta), model name/path | /proc reads, boot info |
| `HistoryModule` | ring buffer of last 20 finished requests: id, prompt/completion tokens, latency, tok/s, finish reason, error? | filled on request completion |
| `ThroughputModule` | tok/s sparkline (last 60 samples, ASCII bar in HTML) | `on_poll()` sampling of request module |
| `ErrorModule` | ring buffer of last 10 errors (message + time + request id) | api_server error paths |
| `InfoModule` | build version/commit (git describe at compile time via CMake), config echo (cache sizes, port) | compile-time defines |

Future modules slot in without server changes: GPU/MemoryTier (M6), SpeculativeVerifier
(M4.5/M6), SamplerStats. The page shell renders whatever modules register — zero
frontend changes needed for new panels (HTML fragments carry their own styling hooks).

### 2. Server state core (`src/server/status.hpp`)

A process-wide `ServerStatus` singleton-ish struct owned by `neuralix-serve`, filled by
the layers that know the truth:

```
struct RequestState {           // one per inflight request (there is at most 1)
    std::atomic<uint64_t> id;
    std::atomic<uint64_t> prompt_tokens;      // set at request start
    std::atomic<uint64_t> tokens_done;        // bumped per generated token
    std::atomic<uint64_t> tokens_requested;   // max_new_tokens
    std::atomic<int>      phase;              // 0=idle 1=prefill 2=decode 3=done
    std::chrono::steady_clock::time_point start;
    double tok_per_sec;                       // rolling, updated by generator hook
};
struct ServerStatus {
    // model + cache facts (set once at boot by RealBackend)
    std::string model_name; size_t cache_big_bytes, cache_small_bytes;
    std::atomic<uint64_t> cache_hits, cache_misses, cache_evictions;
    // request facts (updated by hooks below)
    RequestState req;
    uint64_t requests_total, tokens_total;
};
```

Wiring (all non-invasive, no behavior change):
- `RealBackend` fills model/cache fields at boot and re-reads `QuantDequantCache`
  stats per `/status` poll (atomics — already added in the working tree).
- `Generator::generate` gets an optional `ProgressHook` callback:
  `hook(phase, tokens_done, tokens_total)` — fired before prefill and after each
  sampled token. Default-null so existing tests/callers are untouched.
- `api_server` request handlers set `prompt_tokens`/`tokens_requested`/`phase=prefill`
  before `generate()` and clear on return.

### 3. Endpoints

- `GET /status` — JSON: everything above + RSS (read from `/proc/self/statm`) +
  cache fill % + ETA (`(tokens_requested - tokens_done) / tok_per_sec` when
  tok_per_sec > 0, else `null` — never fake an ETA from zero data).
- `GET /` — self-contained HTML page: progress bar (tokens_done/tokens_requested),
  phase label, tok/s, ETA, cache fill bars (big/small), hits/misses, request counters.
  Vanilla JS `fetch('/status')` every 1.5 s; ~100 lines, no dependencies.
  Served from a C++ raw-string literal (no asset pipeline; matches project style).
- `POST /v1/chat/completions` with `stream:true` — unchanged SSE contract, PLUS:
  the handler checks `sse.open()` per token; if the client disconnected, it sets
  `cancel_requested` and the generator's ProgressHook observes it and stops
  early (finish_reason "abort" recorded in HistoryModule). This is the cancel feature.

### 4. Request cancel (client disconnect) — SHIPPED as per-request tokens

Detection is via `sse.write_event()` returning false (chunk write failed =
client gone). The cancel channel is **per request**: each handler reserves a
monotonic token (`GenerationBackend::reserve_cancel_token()`), carries it in
`GenerationConfig::cancel_token`, and calls `request_cancel(token)` on write
failure. The backend's ProgressHook aborts only the generation owning that
exact token (`cancel_targeted()` in status.hpp) — cancelling request A never
aborts request B, so the design is already M6-concurrency-safe (the original
plan's global flag would have cancelled everyone). The owning request clears
its token after finishing (CAS), so stale tokens can't affect later requests.
Buffered (non-stream) requests cannot be cancelled mid-flight in M5 —
documented limitation; they still land in history on completion.

### 5. Quant cache stats

`QuantDequantCache` counters become `std::atomic` (started in the working tree) so
`/status` can read them while a request mutates the cache. No locks anywhere:
counters are relaxed atomics; map/LRU stay single-threaded (server thread only —
handlers run on it, and `/status` is served by the same thread, so there is
actually no contention at all; atomics are belt-and-braces for future worker pools).

## Files

| File | Change |
|---|---|
| `src/server/status.hpp` | NEW — `StatusModule`, `StatusRegistry`, `ServerStatus`/`RequestState`, phase enum, ProgressHook type |
| `src/server/status.cpp` | NEW — registry json/html assembly + page shell |
| `src/server/status_modules.cpp` | NEW — Request/Cache/System/History/Throughput/Error/Info modules (one TU per family keeps the diff reviewable; split further if it grows) |
| `src/server/generator.{hpp,cpp}` | optional `ProgressHook` param (default nullptr) + cancel check at token boundary |
| `src/server/api_server.{hpp,cpp}` | register `/status` + `/`; fill request state; record history + errors; cancel wiring |
| `src/runtime/quant_cache.hpp` | counters → atomics (done in working tree) |
| `tools/neuralix_serve.cpp` | own `StatusRegistry`, register modules, wire backend + cache stats; `--no-dashboard` flag to skip `/` page |
| `CMakeLists.txt` | git-describe version define (`NEURALIX_VERSION`) for InfoModule |
| `tests/test_status.cpp` | NEW — registry merges modules; hook fires in order; ETA null at 0 tok/s; history ring wraps; cancel flag observed |

## Acceptance criteria

1. Zero-warning build, all ctest suites pass (existing 23 + new status suite).
2. `curl /status` on a live server shows phase, tokens_done, cache fill, hits/misses
   as per-module JSON objects.
3. `curl /` returns HTML that renders the progress bar + cache bars (visual check);
   refresh loop does not stack requests; page works with JS disabled showing last
   static content (graceful degradation).
4. ETA appears only after ≥1 token sampled; never shows a fabricated value before.
5. Client disconnect during SSE stops generation within one token (cancel works);
   buffered requests still complete and land in history.
6. No regression: chat completion + SSE paths still pass their tests.
7. Adding a new module = one class + one `registry.add(...)` line (demonstrated by
   a test that registers a dummy module and sees it in json_all()).
8. Committed in logical steps with the plan commit first.

## Sequencing (this session, while the real-model request grinds)

1. [x] Commit plan v2 (this file) — BEFORE any code beyond the atomic-stats prep.
2. [x] `status.hpp` (StatusModule/StatusRegistry/ServerStatus/ProgressHook) +
       registry assembly + page shell; unit tests for registry merge + dummy module; commit.
3. [x] Modules TU (Request/Cache/System/History/Throughput/Error/Info); commit.
4. [x] Generator ProgressHook + cancel flag; api_server wiring (state fill, history,
       errors, `/status` + `/` routes); tests; commit.
5. [x] Serve-tool wiring + CMake version define; live check on a NEW port (don't
       touch the in-flight server); commit.
6. [ ] TODO.md M5.6 + tracker; push.

## Risks

- **Handler-thread blocking**: `/status` is served by the same thread that runs
  generations — during a long prefill the dashboard will stall (single-flight
  server). Acceptable for M5; the M6 worker pool fixes it. Documented, not hidden.
- **ETA honesty**: tok/s during cold dequant is dominated by I/O, not compute;
  ETA will be pessimistic early. Fine — it improves as the cache warms. Label it
  "est." in the UI.