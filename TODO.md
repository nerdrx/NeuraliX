# NeuraliX TODO & Milestones

**Target**: Qwen4-35B-A3B inference engine on RX 7900 XTX (gfx1100)  
**Constraint**: No live GPU execution during development (GPU occupied)  
**Verification**: Compilation + CPU unit tests + static inspection only

---

## Milestone 1: Foundation ✅ COMPLETE (2026-12-05)

**Goal**: Build system, GGUF loader, and Qwen4 tensor validation  
**Deliverable**: Clean compile + passing unit tests  
**Status**: DONE — zero-warning build, 3/3 ctest suites, real 33 GB model validates 912/912 tensors exactly (0 errors, 0 warnings)

### 1.1 Build System
- [x] Create top-level `CMakeLists.txt` (C++20, `-Werror -Wall -Wextra`, lib + tools + tests)
- [ ] ~~Configure HIP compilation flags~~ → **deferred to M3** (no HIP sources yet; CMake sets `CMAKE_HIP_COMPILER=/opt/rocm/bin/hipcc` groundwork; `enable_language(HIP)` re-added when first kernel lands)
- [x] Set up `ctest` integration for host-side tests (3 suites registered)
- [ ] ~~Add `rocwmma` include paths~~ → deferred to M3 (headers confirmed at `/opt/rocm/include/rocwmma/`)
- [ ] ~~Separate HIP/C++ source handling~~ → deferred to M3 (glob covers `src/*.cpp`; `.hip.cpp` wiring lands with first kernel)

### 1.2 GGUF v3 Parser
- [x] GGUF v3 header parsing (magic, version, counts, alignment)
- [x] Tensor metadata (name, dims **u64**, type, offset) — fixed against real file (spec says u64, not u32!)
- [x] Quantized types: `Q4_K`, `Q6_K`, `IQ4_XS`, `Q8_0` + `IQ4_NL`, `Q5_K`, `BF16`, `F16`, `F32` (all layouts verified; **type numbering updated to current ggml enum: BF16=30, IQ1_M=29**)
- [x] Memory-map GGUF files (single file; **split-file deferred** — target model is single 33 GB file)
- [x] Zero-copy tensor data pointers (`GGUFFile::get_tensor_data` → `std::span<uint8_t>` over mmap)
- [x] Alignment handling (`general.alignment` metadata honored; header parse = **15 ms** on real file)
- [x] Metadata KV store (65 KVs incl. arrays with u64 counts, bool arrays)

### 1.3 Qwen4 Tensor Layout Validator
- [x] Expected tensor schema: **49 family patterns**, derived by exact-set diff vs real file (912/912, zero missing, zero extra)
- [x] Layer counts: 41 blocks (metadata `block_count` cross-check) + per-block style detection (SSM vs indexer markers)
- [x] Attention head dimensions (verified from file, spec guesses corrected):
  - DeltaNet: `ssm_a[32]` → 32 heads, `ssm_out[4096,2048]` = 32×128 ✓
  - Sparse: `attn_q[2048,8192]`, `attn_k/v[2048,512]` = 2 KV × 256, `attn_output[4096,2048]` = 16 Q × 256 ✓
  - MQA Indexer: `indexer.q_proj[2048,512]` = 4×128, `indexer.k_proj[2048,128]` = 1×128 (BF16) ✓
- [x] MoE structure: 256 routed experts (**stacked 3-D tensors** `[2048,512,256]`, not per-expert!), 1 shared expert (`*_shexp`), intermediate dim 512 ✓
- [x] Hyper-connections (gated residual): `hc_*` family, width 8192 = 4×2048, bottleneck rank 256 ✓
- [x] Engram table: `per_layer_token_embd [128, 160003584]` = 20.48B params — **IQ4_NL, not Q8_0** (spec corrected) ✓
- [x] MTP head: `nextn.*` family in blk.40, vocab 248,320 shared with `output.weight` (Q6_K) ✓
- [x] Bonus: byte-size consistency check (computed vs stored size for every tensor)

### 1.4 Unit Tests (Host-Side)
- [x] `test_gguf_parser.cpp`: synthetic header, type conversion, error paths (6 tests)
- [x] `test_gguf_integration.cpp`: full synthetic file build+parse, truncation/corruption rejection, quant size math (4 tests)
- [x] `test_tensor_validator.cpp`: schema tests, empty-file rejection, unexpected-tensor detection, **env-gated real-model e2e** (`NEURALIX_TEST_GGUF=...`)
- [x] `test_common.hpp`: NDEBUG-proof `CHECK` macro (Release builds don't silently skip assertions)
- [x] Integrate with `ctest` (3/3 suites)
- [x] Bonus tool: `neuralix_inspect` — dumps any GGUF + validates Qwen4 layout

**Acceptance Criteria** — ALL MET:
- [x] `cmake --build .` succeeds with zero warnings (`-Werror -Wall -Wextra`)
- [x] All unit tests pass via `ctest` (3/3; validator e2e also verified manually against real model)
- [x] No GPU memory allocated (pure CPU-side parsing, mmap zero-copy)

---

## Milestone 2: Memory Tier — CORE COMPLETE (2026-12-05)

**Goal**: VRAM allocation, expert caching, async DMA  
**Deliverable**: Memory manager with CPU mock tests  
**Status**: Core done — allocators + expert cache + engram streamer implemented and verified (4/4 ctest suites, zero warnings, zero GPU allocation). 2.3/2.4 deferred to M3 (need hipStream + dequant kernels to be meaningful).

### 2.1 VRAM Slab Allocator ✅ (CPU mock; GPU backings swap in at M3/M6)
- [x] Partition config: fixed residency (bump) + dynamic pool (slab) — byte-span agnostic, base pointer may be host or device memory
- [x] `BumpAllocator`: O(1) bump allocation with alignment, capacity exhaustion → kInvalid, reset, stats (peak/failed counts)
- [x] `SlabAllocator`: fixed-slot pool, O(1) alloc/free via free-list + occupancy bitmap, double-free/invalid-free guards, slot recycling
- [x] `AllocatorStats` tracking on both

### 2.2 LRU/LFU Expert Cache ✅
- [x] Frequency-weighted eviction: score = accesses×weight − age×penalty (saturating), ties → oldest first; hot experts survive pressure (verified)
- [x] Refcounted acquire/release, capacity enforcement with victim eviction, flush
- [x] Hit/miss/eviction telemetry + hit_rate
- [x] Mutex-guarded for M2 correctness — lock-free sharded rewrite documented as M6 optimization (router serializes expert traffic anyway)
- [x] Keyed by (layer, expert) — supports 256 experts × 41 layers

### 2.3 Async PCIe DMA ⏸ deferred to M3
- [ ] Dedicated DMA stream (`hipStream_t`) — needs HIP runtime, lands with first kernel
- [ ] Overlap `hipMemcpyAsync` with shared-expert compute
- [ ] Batch multiple expert transfers + PCIe bandwidth monitoring
- NOTE: stacked-expert layout makes batching natural — one expert = contiguous innermost plane of `[2048,512,256]` tensor

### 2.4 CPU Fallback Threadpool ⏸ deferred to M3
- [ ] AVX-512/AVX2 worker pool — pointless without the dequant GEMM to run on it (M3)
- [ ] Cold expert execution in system RAM, async accumulation, workload balancing

### 2.5 Engram Streamer ✅
- [x] Hot-page staging tier over the mmap'd table: `EngramStreamer` copies pages into bounded staging buffers, LRU eviction, out-of-range guards
- [x] Row geometry from verified IQ4_NL layout: 128 weights × 18/32 = **72 B/row**, table = 160,003,584 rows = 11,520,258,048 B (matches parser's offset-continuous size exactly)
- [x] `prefetch_page()` for next-layer prefetch during current-layer compute
- [x] Hit/miss/eviction/direct-read telemetry
- [x] Real-model e2e (env-gated): streams 5 rows across 4 distinct pages of the actual 11.26 GiB table through 2-slot staging with evictions — byte-identical vs mmap source

**Acceptance Criteria** — MET:
- [x] Memory allocator passes CPU mock tests (`test_memory_tier`: 6/6)
- [x] LRU cache eviction logic verified (frequency weighting + recency tiebreak + refcount semantics)
- [x] Zero GPU allocation in tests (pure host memory)

---

## Milestone 3: Core Kernels

**Goal**: Quantized GEMM, MoE dispatch, attention kernels  
**Deliverable**: Compile-clean kernels + CPU reference implementations  
**ETA**: 3-4 sessions

### 3.1 Quantized Dequantization ✅ (CPU reference; HIP ports land at GPU unlock)
- [x] `Q4_K` dequant (transcribed from local llama.cpp tree, superblock scale/min unpacking)
- [x] `Q5_K` dequant (incl. 5th-bit high-plane qh handling)
- [x] `Q6_K` dequant (incl. correct field order: ql@0, qh@128, scales@192, d@208)
- [x] `IQ4_NL` + `IQ4_XS` dequant (codebook + 6-bit signed sub-scales)
- [x] `Q8_0` dequant + BF16/F16/F32 conversion (portable fp16 converter incl. subnormals/inf/nan)
- [x] CPU reference implementations for accuracy testing (`src/kernels/quant/dequant_cpu.*`)
- [x] **Golden verification**: built llama.cpp's own libggml.a from `~/.unsloth/llama.cpp` and compared bit-exact — ALL 9 types BIT-EXACT on real model tensors (`tools/neuralix_golden_dequant`, 8K–64K weights per type)
- [ ] HIP dequant kernels (gfx1100, Wave32) — compile-ready transcription base exists; execution waits for M6 GPU unlock

### 3.2 Fused Dequant + GEMM
- [ ] Wave32-optimized GEMV kernel (batch=1)
- [ ] Wave32-optimized GEMM kernel (batch>1)
- [ ] Fuse dequantization into GEMM (no intermediate FP16 writes)
- [ ] `rocwmma` integration for matrix operations
- [ ] Register pressure analysis (zero VGPR spilling)

### 3.3 MoE Router & Dispatch ✅ (CPU semantics locked; HIP port at M6)
- [x] Router softmax (max-subtraction, numerically stable) — `src/kernels/moe/moe_router.*`
- [x] Top-8 selection with deterministic tie-breaking (lower index wins) + weight renormalization
- [x] Token permutation: counting-sort dispatch plan (expert_offsets / permuted_token / permuted_slot), O(T·K+E)
- [x] Weighted expert reduction (scatter-add with router weights)
- [x] Cross-checked vs naive brute-force top-k (50 random tokens, exact index + weight match)
- [x] Real-model check: blk.N.ffn_gate_inp.weight F32 [2048,256] → softmax → top-8 sane distribution
- [ ] HIP Graph capture for decode step — deferred to M4/M6 (needs runtime)

### 3.5 Normalization & Activation ✅ (CPU reference)
- [x] RMSNorm (double accumulation for cross-compiler determinism, eps after mean)
- [x] SiLU overflow-safe both signs; GELU tanh-approx (sqrt(2/pi) literal — std::sqrt not constexpr until C++23)
- [x] Hand-computed reference tests incl. unit-norm property and ±100 overflow guards
- [ ] Fused-into-FFN variants land with the HIP FFN kernel

### 3.4 Attention Kernels
- [x] Gated DeltaNet state update — CPU reference `src/kernels/attention/deltanet_cpu.*`, **transcribed verbatim from llama.cpp ggml-cpu ops.cpp** (transposed state M[j][i]=S[i][j], scalar+KDA decay, delta rule, 1/sqrt(S_v) readout, GQA iq1=iv1%H_k); verified: write/read-back, beta=0 noop, KDA channel-kill, GQA sharing, independent brute-force cross-check (transpose-aware), real shapes 128/32/16
- [ ] Flash-Sparse-Attention kernel (block-sparse)
- [ ] Quantized KV cache (FP8/Q8_0)
- [ ] RoPE kernel (dim 64, fused into attention) — metadata captured: rope.dimension_sections [11,11,10,0], freq_base 1e7, dimension_count 64

**Acceptance Criteria**:
- [x] All kernels compile with `-Werror` (CPU references; HIP deferred)
- [x] CPU reference tests pass (quantized math vs FP32) — **plus bit-exact golden comparison vs llama.cpp ggml on real model bytes, 9/9 types**
- [ ] Static register inspection shows zero VGPR spilling — blocked on HIP kernels (M6)

---

## Milestone 4: Runtime

**Goal**: Graph execution, chunked prefill, speculative decoding  
**Deliverable**: End-to-end forward pass (CPU-simulated)  
**ETA**: 2-3 sessions

### 4.1 Graph Executor 🟡 (CPU mock verified; real-weight + GPU paths at M6)
- [x] Qwen4 computation graph — topology transcribed from llama.cpp qwen4exp.cpp graph() (lines 500-587): embed → hc_init → per-block (hc_mix → sublayer → hc_combine → hc_mix → MoE FFN → hc_combine) → output_hc mixer → logits
- [x] Runtime model plan (`src/runtime/model_plan.*`): 41 blocks, pattern (RRRF x9)+RR verified against real GGUF inventory; PLE on block 1; hc=4/low_rank=256
- [x] Hyper-connections CPU reference (`src/runtime/hc_cpu.*`): hc_init/hc_mix/hc_combine/hc_stream_mean grouped-RMSNorm, hand-computed golden tests + double-precision cross-check
- [x] WeightProvider interface (`src/runtime/graph_executor.*`): abstract tensor retrieval; SyntheticWeightProvider for tests (pre-generated in deterministic order — lazy generation broke determinism, see commit)
- [x] CPU-simulated execution verified: forward pass on synthetic FP32 tensors, 2-block topology (1R+1F), determinism check (same input → bitwise-same logits)
- [x] Real-weight path (GGUF dequant → executor): `src/runtime/gguf_weight_provider.*` — mmap + LRU dequant cache; full 41-block forward verified on real weights (`tests/test_real_forward`, env-gated, ~90s CPU cold). Found + fixed: ssm_norm is ONE shared [ssm_state] RMSNorm, not per-head
- [x] FSA sparse-attention path in executor: faithful `build_layer_attn` + `build_qsa_sel` transcription (fused q|gate de-interleave, q/k+indexer RMSNorm, IMROPE, lightning-indexer scoring, masked GQA attention, sigmoid output gate). Prefill = pool-of-one cells + causal mask (causally exact); incremental k-pool decode at M6
- [ ] Topological sort / dependency tracking — moot for this fixed topology (sequential graph); revisit if graph becomes data-dependent

### 4.2 HIP Graph Capture
- [ ] Capture decode step as HIP Graph
- [ ] Reduce kernel launch overhead
- [ ] Support dynamic expert loading within graph

### 4.3 Chunked Prefill Scheduler
- [ ] Configurable chunk size (2048-8192 tokens)
- [ ] Batch multiple chunks for prefill
- [ ] Interleave prefill with decode (for long contexts)

### 4.4 Radix Prefix Cache
- [ ] Radix tree for prefix storage
- [ ] Snapshot sparse KV blocks
- [ ] Snapshot DeltaNet recurrent states
- [ ] Cache hit detection for multi-turn conversations

### 4.5 MTP Speculative Verifier
- [ ] MTP head integration (draft K tokens)
- [ ] Batched verification pass
- [ ] DeltaNet state rollback on rejection
- [ ] KV pointer rollback
- [ ] Acceptance rate telemetry

**Acceptance Criteria**:
- Forward pass completes on CPU mock tensors
- Prefix cache hit/miss logic verified
- Speculative decoding rollback tested

---

## Milestone 5: Serving

**Goal**: HTTP server, tokenizer, Qwen4 parsers  
**Deliverable**: Production-ready API server  
**ETA**: 2 sessions

### 5.0 Decode Core ✅ (sampler + generation loop)
- [x] Sampler (`src/server/sampler.{hpp,cpp}`, commit 80ae346) — greedy / temperature / top-k / top-p / min-p / repetition-penalty; caller-owned RNG for reproducibility; 8 unit tests incl. determinism + filter-respect
- [x] Generation loop (`src/server/generator.{hpp,cpp}`, commit 928482a) — wires tokenizer-side token ids → executor forward → sampler → stop conditions (EOS/max, OpenAI semantics) + streaming `on_token` hook (SSE server's future source); full-prefix recompute per step (executor stateless; KV cache is M6); 5 unit tests on tiny synthetic model
- [ ] EOS/BOS injection at the API layer — stop_tokens plumbing exists; chat-endpoint wiring lands with 5.2

### 5.1 HTTP/SSE Server ✅ (commits cd2d07f, fb24c4c, + M5.7 worker pool)
- [x] `epoll`-based event loop — level-triggered, self-pipe stop, SIGPIPE-ignored (`src/server/http_server.{hpp,cpp}`)
- [x] **Worker pool (M5.7)** — handlers run on N worker threads (`--workers N`, default 4); the event loop never runs a handler, so a long generation can no longer block `/`, `/status`, or other requests. Handoff protocol: loop pauses the fd (epoll events=0), worker writes the response, wakes the loop (self-pipe byte 2) to re-arm EPOLLIN or close. Worker-side writes use poll(POLLOUT) retry (120 s) — EAGAIN is backpressure, only ERR/HUP/timeout cancels. Model executions stay serialized (RealBackend mutex) until M6 adds per-worker executors + thread-safe caches.
- [x] HTTP/1.1 parsing — incremental segment-safe parser (`src/server/http.{hpp,cpp}`); strict rejection of obs-fold/chunked-request/bad-version; keep-alive connection reuse
- [x] SSE streaming — `SseStream` writes chunked `text/event-stream` directly; **no Content-Length on chunked responses** (gotcha fixed)
- [x] Connection pooling (keep-alive) — verified by 3-request single-connection test + post-handoff re-arm test
- [ ] Optional `io_uring` backend (Linux 5.10+) — deferred; epoll path is proven
- Tests: 7 protocol unit tests (byte-by-byte + all-split-points feed) + 6 socket-level integration tests incl. the M5.7 regression (1.5 s handler doesn't block a concurrent connection)

### 5.2 API Endpoints ✅ core (commits 467a0c5, c1b521b)
- [x] `POST /v1/chat/completions` — buffered JSON + SSE stream (`stream:true`); chat template → BPE encode → Generator → StreamParser → delta chunks → `[DONE]`; usage counters; strict 400s
- [x] `POST /v1/completions` — raw text completion
- [x] `GET /v1/models` — model metadata
- [x] `GET /metrics` — requests/tokens/sse counters + uptime (cache-hit-rate + tok/s land with the real backend)
- [x] Minimal JSON module (`src/server/json.{hpp,cpp}`) — strict parser (rejects leading zeros etc.), round-trip stable, 6 test groups
- [x] `GenerationBackend` interface — API layer fully tested against a fake backend over real sockets (6 integration tests)
- [ ] `POST /v1/messages` (Anthropic-compatible) — deferred
- [ ] Real backend wiring (BpeTokenizer + GGUF loader + ModelExecutor) — the `neuralix-serve` tool; API layer is done and proven, this connects the 33 GB model

### 5.3 BPE Tokenizer ✅ (commit f0628a4)
- [x] Load Qwen4 vocab (248,320 tokens) — GGUF metadata walker (`src/server/tokenizer.cpp`), no mmap, streams the 33 GB file
- [x] BPE encoding/decoding — Qwen3.5 pre-tokenizer + GPT-2 byte_to_unicode + ignore_merges (llama.cpp transcription); **10/10 golden id-exact agreement with llama-server /tokenize** (`tools/tok_golden.cpp`)
- [ ] Special token handling (BOS, EOS, PAD) — ids loaded in VocabData (eos=248046, pad=248044); injection lands with the sampler/decode loop
- [ ] Streaming-safe incremental encoding — not needed for chat serving (decode is per-token); revisit if prompt streaming is added

### 5.4 Qwen4 Parsers ✅ (chat template + streaming parser, golden-verified)
- [x] Chat template renderer (`src/server/chat_template.{hpp,cpp}`) — native C++ transcription of the GGUF-embedded Jinja template; **byte-exact vs jinja2** on 10 cases (reasoning/thinking, tool calls + reordering, preserve_thinking, developer→system, unicode). Goldens frozen in `tests/golden/` (template + 10 cases), oracle in `tools/chat_golden.py`.
- [x] Thinking block parser — `StreamParser` splits `` regions incrementally.
- [x] Streaming parser (`src/server/stream_parser.{hpp,cpp}`) — incremental, chunk-boundary-safe (holds partial tags, never consumes a prefix before its terminator); tool calls parsed from the template's `<function=…><parameter=…>` format.
- [ ] Tool calling parser (grammar-constrained JSON) — grammar-constrained *decoding* deferred to M6/M7 (sampler work); the streaming parse side is done.

### 5.5 CLI Launcher ✅ core (commit c72501a)
- [x] `neuralix-serve` (`tools/neuralix_serve.cpp`) — RealBackend wires GGUFWeightProvider (mmap + LRU dequant cache) + build_plan + Generator + BpeTokenizer behind GenerationBackend; model path arg, `--port/--host/--cache-gb/--verbose`, clean SIGINT/SIGTERM shutdown
- [x] Boot verified on the real 33 GB model: plan `RRRF x9 + RRRFF` (41 blocks), vocab 248,320 (eos=248046), `/health` + `/v1/models` serving 200s
- [ ] VRAM budget tuning — deferred to M6 (GPU work; host-RAM cache sizing is `--cache-gb` for now)
- [ ] Chunk size configuration — deferred to M6 (chunked prefill)
- [ ] Telemetry display (status bar) — `/metrics` exists; terminal status bar is polish
- [ ] First real chat completion — in flight (CPU stateless executor: slow first token, KV cache is M6)

**Acceptance Criteria**:
- HTTP server handles concurrent requests
- SSE streaming works end-to-end
- Tokenizer round-trip accuracy verified

---

### 5.6 Live Status Dashboard ✅ (commits 356cb74 plan, bd7bb92+98566ed impl; c74af31 M5.8 fix+verbose)
- [x] Modular `StatusModule`/`StatusRegistry` architecture — every panel is a pluggable module (JSON + HTML fragments); M6 GPU/speculative panels slot in without server changes
- [x] `GET /status` (aggregated module JSON) + `GET /` (dependency-free dark-themed dashboard, 1.5s poll, graceful no-JS degradation)
- [x] Modules: request (phase/tokens/tok-s, **honest ETA** — null until a real rate exists), cache (pool fill, hits/misses/evictions), system (RSS/uptime), history ring (20), throughput sparkline, errors ring (10), info (git-describe version)
- [x] Client-cancel: SSE write failure -> `request_cancel()` -> ProgressHook aborts within one token (`finish=abort`)
- [x] Generator `ProgressHook` (prefill once, decode per token); quant-cache stats counters -> atomics
- [x] `tests/test_status.cpp`: registry merge + broken-module tolerance, ETA honesty, ring caps, hook order + cancel
- [x] **M5.8 renderer-registration fix (user-reported)**: shell initialized `window.__nx` AFTER module fragments → every renderer threw at parse time → panels stuck on placeholders (only server-rendered Build card showed data). Init moved to `<head>`; regression test encodes browser execution order. Lesson: "live-verified" must confirm data *populates*, not markup existence.
- [x] **M5.8 verbose request log (llama-swap style)**: RequestRecord gains at_ms/source(peer ip:port via getpeername)/task/prefill_sec/decode_sec; log panel columns ID·Time·Source·Task·Status·Prompt·Gen·Prefill·Decode·Dur; Server panel gains cumulative prompt-vs-generated counters. No fake "cached" column — prefix cache lands with M6.
- [ ] Polish: auth, batch display (needs M6 worker pool), dashboard-over-SSE push

**Acceptance Criteria**:
- Plan committed before code (PLAN_STATUS_DASHBOARD.md) ✓
- New module = one class + one registry.add() line (test-proven) ✓

---

### M5.8b/M5.9 — Dashboard Layout Containment + CPU Speed Hunt

**Context**: user-reported (1) "card content partially spills, layout is doodoo"
and (2) "2 hours is RIDICULOUSLY SLOW" for a 3B-active model on a 32-core box.

#### M5.8b — Layout containment ✅ (commit f73a2a1)
- [x] Root cause measured via CDP (`Emulation` + `getBoundingClientRect`): CSS grid
      children default to `min-width:auto`, so the request-log table (438 px), the
      60-char sparkline (512 px), and the 180-char model path (534 px) blew out their
      317 px cards *and* the page (`scrollWidth` 942 > viewport 780).
- [x] Fix = containment, not cosmetics: `minmax(320px,1fr)`→`minmax(0,1fr)` +
      `align-items:start`; `.panel{min-width:0;overflow:hidden}`; `.kv` label fixed /
      value ellipsized; tables wrapped in `.tablewrap{overflow-x:auto}`; sparkline
      clipped; `box-sizing:border-box`; single-column below 720 px.
- [x] Verified: 1920 px → no page scroll, 5 even columns; narrow → spill contained
      per panel. 24/24 ctest.

#### M5.9 — CPU speed hunt 🟡 (investigation + zero-risk layer landed; kernels next)
Measured facts (this box: Ryzen 9 9950X3D, 32 threads, 62 GB RAM, zram 120 G):
- [x] **Executor is SINGLE-THREADED.** Serve pinned 1 core (76–97 % CPU) while 31
      idle; `graph_executor.cpp` has zero `std::thread`/parallel usage. Biggest lever.
- [x] **MoE expert gather: 256× cache-line amplification.** 1 KB-strided reads pull a
      64 B line per 4 B useful byte (working-set analysis; `perf record` unusable —
      no PMU in this container — so quantified analytically + wall-clock A/B).
- [x] **Dequant cache thrash → swap.** Expert stacks dequantized to FP32 = ~132 GB
      across 41 blocks vs ~18.6 GB quantized; the 40 GB cache can't hold them.
      Measured `VmSwap` 27.7 GB on the serving process; `test_real_forward` reports
      **899 misses vs 861 hits** (~half of tensors re-dequantized every forward).
- [x] **O(n²) decode by design.** `forward()` recomputes the ENTIRE prefix every token
      (no KV/recurrent state until M6). 54-token prefill ≈ 40 min; token-1 ≈ 130 s.
- [x] **Build flags were bare** (`-O3 -DNDEBUG`). Landed `NX_NATIVE` (`-march=native`;
      objdump confirms Zen5 AVX-512 — ymm/zmm present, base build is scalar-only) +
      `NX_LTO` (IPO), ON by default for this local box, portable via `-DNX_*=OFF`
      (commit 14be178). Added `tests/bench_forward.cpp` timing harness (synthetic A/B
      + env-gated real-GGUF cold forward; excluded from ctest).

**Ranked speedup plan (gain/effort):**
- **P0-a — stop caching FP32 expert stacks; dequantize on-the-fly per token.** Only
  top-8 of 256 experts fire per token, yet ~132 GB is dequantized+cached+evicted+
  re-dequantized. Expected: kill the 27 GB swap + most of the 899 misses. Low risk.
- **P0-b — parallelize executor matmul/expert-gather across 32 cores** (thread pool;
  independent matmuls + per-expert gathers are embarrassingly parallel). Expected:
  large multiple on compute-bound layers. Medium risk (determinism must hold).
- **P1-a — fix expert-gather stride** (the 256× amplification): contiguous gather or
  repack expert planes. Medium risk.
- **P1-b — KV/recurrent-state cache (M6)** — removes O(n²) prefix recompute; big win
  on long contexts and multi-turn.
- **P2 — GPU (M6):** ROCm is *available* (`hipcc`, 2 GPUs, `rocm-smi` works) — the
  endgame is porting work, not hardware unlock.

**Acceptance for M5.9**: real-GGUF cold-forward benchmark recorded (bench_forward,
`NEURALIX_TEST_GGUF=...`); each P0/P1 fix lands with a before/after number + 24/24
ctest green; no regression in output quality (logit sanity vs golden).

**Recorded baseline (2026-12-06, build-m59, cold 4-token forward)**:
`525.082 s` (~8.75 min) — provider cache hits=4353 misses=899. Note the serving
path uses QuantDequantCache (not this provider LRU), so the 899-miss thrash here
UNDERSTATES the server's 27 GB VmSwap. The 899 misses are the expert-stack
dequantizations that don't fit — exactly what P0-a removes. This is the number
every P0/P1 fix must beat; target order: P0-a first (kill misses+swap), then P0-b.

---


## Milestone 6: Integration & Tuning

**Goal**: End-to-end inference, performance optimization  
**Deliverable**: Working Qwen4-35B-A3B inference  
**ETA**: 2-3 sessions (requires GPU unlock)

### 6.0 CPU Prefill Speed Hunt (M6.5) — 🟡 in progress (2026-12-07)
Goal: cut the 33 GB real-model cold request from ~878 s toward 20 s on CPU
(GPU = M6.6). Method: env-gated per-stage timers (`NEURALIX_PROF=1`) inside
`GraphExecutor::forward` — data, not speculation.
- [x] Quantized-weight GEMV kernels (`quant_gemv.{hpp,cpp}`, commit 9ec1108) —
      Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/BF16 straight from GGUF blocks,
      bit-exact vs dequant-then-GEMV (15 checks). NOT yet wired into executor.
- [x] Row-major GEMV rewrite (ba3c4a8): o-outer/i-inner strided loops ->
      contiguous i-outer. Contract change: FMA contraction => ULP divergence
      vs scalar references; offload-backend tests now 1e-3 rel tolerance.
- [x] Union-batched MoE plane fetch (66927cc): route all tokens -> expert
      union -> ONE grouped fetch per (block,tensor) per pass. Kills the
      plane-cache thrash (2.3 GB working set vs 2 GB cap): fetch 150 s -> 30 s.
- [x] Skip wasted final decode_cached pass (fe0dd18): 62 s per request.
- [x] FUSE prefill cache derivation into forward() (4f3714b): the second
      full re-derivation pass (~165 s) is gone; block runners capture conv
      rows / rotated keys / raw values during the single pass.
- [x] parallel_gemv for sparse-block + shared-expert projections (36e513e):
      the 6.3 s/call sublayer_sparse scalar triple loops.
- [ ] Wire quant_gemv into the executor's MoE path (skip FP32 materialization).
- [ ] Profile what remains in the 121 s prefill (next: per-fetch timers inside
      the plane cache; hc_mix at ~30 s/call aggregate is the next target).
- Measured: 878 s -> 403 s -> 178 s -> **121 s** cold prefill (54 tokens),
  all live-verified on the real model; 27/27 ctest green at every step.

### 6.1 End-to-End Integration
- [ ] Wire all components together
- [ ] Load real Qwen4-35B-A3B GGUF weights
- [ ] Verify output quality (perplexity, coherence)
- [ ] Test long-context scenarios (32K+ tokens)

### 6.2 Performance Tuning
- [ ] Profile kernel execution (rocprof)
- [ ] Optimize occupancy (target >75%)
- [ ] Tune chunk sizes for prefill/decode balance
- [ ] Optimize expert cache eviction policy
- [ ] Reduce PCIe transfers (better locality)

### 6.3 Speculative Decoding Tuning
- [ ] Tune draft length K (4-8 range)
- [ ] Measure acceptance rate
- [ ] Optimize rollback overhead
- [ ] Profile MTP head latency

### 6.4 Production Hardening
- [ ] Error handling (OOM, invalid inputs)
- [ ] Graceful degradation (CPU fallback)
- [ ] Logging and diagnostics
- [ ] Documentation and examples

**Acceptance Criteria**:
- Generates coherent text for Qwen4 prompts
- Decode throughput >80 tok/s
- Prefill throughput >500 tok/s
- Cache hit rate >85%

---

## Backlog (Post-M6)

- [ ] Multi-GPU support (tensor parallelism)
- [ ] LoRA fine-tuning integration
- [ ] Quantization-aware training support
- [ ] Batch inference (multiple sequences)
- [ ] Streaming ASR/TTS integration
- [ ] Function calling enhancements
- [ ] Vision-language model support

---

## Verification Strategy (All Milestones)

**No GPU execution allowed** until M6. All testing via:

1. **Compilation**: `hipcc --offload-arch=gfx1100 -O3 -std=c++20 -Werror`
2. **CPU unit tests**: Synthetic tensors, mock data, reference implementations
3. **Static analysis**: `llvm-objdump`, register pressure, occupancy estimates
4. **Mock execution**: CPU-simulated forward passes

**GPU unlock criteria**: Agent's own LLM backend migrated to different hardware or quantized to fit alongside NeuraliX.

---

## Progress Tracker

**Current Milestone**: M6 (Integration & Tuning)  
**Status**: M1-M5 complete ✅; first real completion LANDED (121 s cold prefill after M6.5 speed hunt, was 878 s) 🟢  
**Last Updated**: 2026-12-07

| Milestone | Status | Tests Passing | Notes |
|-----------|--------|---------------|-------|
| M1: Foundation | ✅ Complete | 3/3 suites (17 tests) | GGUF parser + validator verified on real 33 GB model, 912/912 tensors |
| M2: Memory Tier | 🟡 Core Complete | 4/4 suites | Allocators + expert cache + engram streamer verified (incl. real-table e2e); DMA/CPU-pool deferred to M3 |
| M3: Core Kernels | 🟡 CPU refs complete | 10/10 suites | Dequant bit-exact vs llama.cpp (9/9); MoE router + norms + DeltaNet + IMROPE RoPE + FSA/lightning-indexer verified (transcribed from llama.cpp ops.cpp/qwen4exp.cpp); HIP GPU ports pending (M6 gate) |
| M4: Runtime | 🟡 4.1 CPU verified | 14/14 suites | model_plan + hc_cpu + graph executor + REAL-weight 41-block forward verified; FSA-in-executor + 4.2-4.5 at M6 gate |
| M5: Serving | ✅ Layer complete + dashboard | 24/24 suites | 5.0-5.5 complete; 5.6 dashboard + M5.8 renderer fix & verbose request log (llama-swap style); first real completion in flight (CPU stateless)
| M6: Integration | 🟡 In Progress | 27/27 suites | 6.0-6.3 complete (hip_gemv 44x, GemvBackend, fused native-quant MoE) + 6.4 KV-cache decode + **6.5 CPU speed hunt: 878 s -> 121 s cold prefill** (row-major GEMV, union-batched MoE fetch, fused prefill cache, parallel sparse projections; quant_gemv kernels ready, executor wiring pending) |

---

## Notes

- **Zero-copy priority**: Every component should avoid unnecessary data movement
- **Wave32 optimization**: RDNA 3 uses 32-thread waves, not 64 like CDNA
- **Fused kernels**: Minimize global memory round-trips
- **Speculative by default**: MTP head always active
- **Production-grade**: OpenAI/Anthropic-compatible APIs from day one