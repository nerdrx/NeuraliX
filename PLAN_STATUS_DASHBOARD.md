# NeuraliX M5.6 — Live Status & Dashboard

**Status**: PLANNED (2026-12-06) — not started. Plan committed before code, per user request.
**Motivation**: the first real-model request has no ETA, no progress %, and no way to see
inflight state while it grinds on CPU. A watcher needs *something to look at*.

## Goals

1. **Live progress**: every inflight request exposes phase (prefill/decode), tokens done,
   tokens requested, elapsed, tok/s, and an ETA estimate.
2. **Server state**: model loaded, cache fill (big/small pools, hits/misses/evictions),
   memory pressure (RSS), uptime, request counters.
3. **Human-readable web UI** at `GET /` — auto-refreshing page (no JS framework; a tiny
   fetch loop is enough). JSON for machines at `GET /status`.

## Non-goals (deferred)

- Batch display (the M5 server is single-flight; batches arrive with M6).
- Auth/multi-user. Localhost tool, not a product.
- Streaming the dashboard itself over SSE (polling at 1-2 s is fine and simpler).

## Design

### 1. Shared telemetry state (`src/server/status.hpp`)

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

### 2. Endpoints

- `GET /status` — JSON: everything above + RSS (read from `/proc/self/statm`) +
  cache fill % + ETA (`(tokens_requested - tokens_done) / tok_per_sec` when
  tok_per_sec > 0, else `null` — never fake an ETA from zero data).
- `GET /` — self-contained HTML page: progress bar (tokens_done/tokens_requested),
  phase label, tok/s, ETA, cache fill bars (big/small), hits/misses, request counters.
  Vanilla JS `fetch('/status')` every 1.5 s; ~100 lines, no dependencies.
  Served from a C++ raw-string literal (no asset pipeline; matches project style).

### 3. Quant cache stats

`QuantDequantCache` counters become `std::atomic` (started in the working tree) so
`/status` can read them while a request mutates the cache. No locks anywhere:
counters are relaxed atomics; map/LRU stay single-threaded (server thread only —
handlers run on it, and `/status` is served by the same thread, so there is
actually no contention at all; atomics are belt-and-braces for future worker pools).

## Files

| File | Change |
|---|---|
| `src/server/status.hpp` | NEW — `ServerStatus`, `RequestState`, phase enum |
| `src/server/status.cpp` | NEW — JSON render + tiny HTML page render |
| `src/server/generator.{hpp,cpp}` | optional `ProgressHook` param (default nullptr) |
| `src/server/api_server.{hpp,cpp}` | register `/status` + `/`; fill request state |
| `src/runtime/quant_cache.hpp` | counters → atomics (in working tree) |
| `tools/neuralix_serve.cpp` | own `ServerStatus`, wire backend + cache stats |
| `tests/test_status.cpp` | NEW — hook fires in order; JSON well-formed; ETA null at 0 tok/s |

## Acceptance criteria

1. Zero-warning build, all ctest suites pass (existing 23 + new status suite).
2. `curl /status` on a live server shows phase, tokens_done, cache fill, hits/misses.
3. `curl /` returns HTML that renders the progress bar (visual check in browser or
   screenshot); refresh loop does not stack requests.
4. ETA appears only after ≥1 token sampled; never shows a fabricated value before.
5. No regression: chat completion + SSE paths still pass their tests.
6. Committed in logical steps with the plan commit first.

## Sequencing (this session, while the real-model request grinds)

1. [ ] Commit plan (this file) — BEFORE any code beyond the atomic-stats prep.
2. [ ] `status.hpp/cpp` + generator hook + api routes; unit tests; commit.
3. [ ] Serve-tool wiring + HTML page; live check on the running server (new port,
       don't touch the in-flight one); commit.
4. [ ] TODO.md M5.6 + tracker; push.

## Risks

- **Handler-thread blocking**: `/status` is served by the same thread that runs
  generations — during a long prefill the dashboard will stall (single-flight
  server). Acceptable for M5; the M6 worker pool fixes it. Documented, not hidden.
- **ETA honesty**: tok/s during cold dequant is dominated by I/O, not compute;
  ETA will be pessimistic early. Fine — it improves as the cache warms. Label it
  "est." in the UI.