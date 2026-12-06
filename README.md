# NeuraliX

A standalone C++20 inference + serving engine for **Qwen4-35B-A3B** (GGUF), built for **AMD RX 7900 XTX** (`gfx1100`, RDNA3). No llama.cpp dependency at runtime — every kernel is transcribed or designed from scratch, with the local llama.cpp tree as mathematical ground truth only.

> **Status**: M1–M5 complete (parser, memory tier, kernel library, CPU graph executor, real-weight forward, full serving layer — 25 test suites, first real chat completion in flight). **M6 integration in progress**: GPU GEMV backend (44× logits head) + fused native-quant MoE kernels live-verified on the real 33 GB model (every MoE call on GPU, zero fallbacks). KV-cache incremental decode next.

## Why

- **Zero-overhead serving**: single-process, no Python, no ggml graph indirection — direct HIP kernel dispatch.
- **Tiered MoE memory** (inspired by Strata): experts live in host RAM / NVMe, hot experts cached in VRAM, with a lightning-indexer-driven sparse attention path (QSA) for long contexts.
- **Correctness first**: every quantization path is bit-exact against llama.cpp's dequantizers (9/9 types verified); every kernel has hand-computed golden tests plus brute-force cross-checks.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  serving (M5)     HTTP/SSE, OpenAI-compatible API       │
├─────────────────────────────────────────────────────────┤
│  runtime (M4)     graph executor, chunked prefill,      │
│                   radix prefix cache, MTP verifier      │
├─────────────────────────────────────────────────────────┤
│  kernels (M3)     dequant · Gated DeltaNet · QSA/FSA    │
│                   lightning indexer · IMROPE RoPE ·     │
│                   MoE router · RMSNorm/SiLU/GELU        │
├─────────────────────────────────────────────────────────┤
│  memory (M2)      slab/bump allocators · expert cache   │
│                   (VRAM↔RAM tiering) · engram streamer  │
├─────────────────────────────────────────────────────────┤
│  gguf (M1)        v3 parser · tensor validator ·        │
│                   zero-copy mmap access                 │
└─────────────────────────────────────────────────────────┘
```

### Model topology (verified against the real 33 GB GGUF)

Qwen4-35B-A3B is a **hybrid recurrent + sparse-attention** model:

- **41 blocks**, pattern `(RRRF ×9) + RRRFF` — **R** = Gated DeltaNet (linear attention, constant memory), **F** = sparse attention with lightning-indexer QSA selection
- **Hyper-connections** (hc=4 streams, low-rank 256 mixes) instead of plain residuals
- **PLE** (persistent learnable embeddings) on block 1
- **MoE**: 256 experts, top-8 routed + 1 shared expert (sigmoid-gated), per-block FFN dim 512
- Embedding 2048-dim, vocab 248,320, GQA 16 query / 2 key-value heads, head dim 256
- Quant mix: IQ4_NL embeddings, IQ4_XS/Q4_K/Q8_0/Q6_K/BF16/F32 weights

### Graph execution (CPU reference, verified)

```
token → embedding (IQ4_NL) → hc_init (broadcast to 4 streams)
  → per block:  hc_mix → sublayer (DeltaNet | QSA attention) → hc_combine
                hc_mix → MoE FFN (router top-8 + shared expert) → hc_combine
  → output_hc mixer → lm_head (Q6_K) → logits
```

Verified end-to-end: **full 41-block forward on real dequantized weights** produces finite, non-degenerate logits on CPU (`tests/test_real_forward`, ~90 s cold).

### GPU execution (M6, gfx1100)

- **hip_gemv** — fused GEMV over dequantized weights; bitwise-exact vs an explicit-`fmaf` CPU reference, **4.8–44×** over the CPU twin. Routes the 248K×2048 logits head through a device-resident weight cache (`--gpu-gb`).
- **Fused MoE FFN on the native interleaved-quant layout** — the key finding: `E == QK_K == 256`, so one 256-weight quant block covers **all** experts of one `(i,f)` position, turning routed-expert GEMV into a single-lane decode (~10 B of a block instead of materializing a 1 GB FP32 plane). Gate/up → SiLU → weighted-down runs directly on IQ4_XS/Q4_K bytes (`--gpu-moe-gb`); lane decoders bit-exact vs full CPU dequant, fused kernel verified against a CPU reference on real block geometry (scale-normalized error ~2e-06).
- **Pluggable backend interface** — `GemvBackend` hook on the executor: CPU fallback is bitwise-identical by contract, and backend call/failure counters are exposed on `/status` so the fast path can never silently opt out.
- Verified live on the real model: `moe_calls=1458, moe_failures=0` — one 435 MB device upload per layer, every call on GPU. End-to-end wall time is still host-bound (KV-cache recompute is the remaining O(n²) term).

### Serving layer (M5)

The full request path exists and is tested end-to-end over real TCP sockets — only the 33 GB real-model wiring (`neuralix-serve`) is left:

```
HTTP request → incremental HTTP/1.1 parser → route dispatch
  → chat template render (Qwen4 Jinja transcription, byte-exact vs jinja2)
  → BPE encode (Qwen3.5 pre-tokenizer; 10/10 golden id-exact vs llama-server)
  → Generator loop (executor forward → sampler → stop conditions)
  → StreamParser (thinking / tool-call splitting) → SSE delta chunks → [DONE]
```

- **Sampler** (`src/server/sampler.*`) — greedy / temperature / top-k / top-p / min-p / repetition-penalty; caller-owned RNG so generations are reproducible from a seed.
- **HTTP server** (`src/server/http*.*`) — single-thread level-triggered `epoll` loop, segment-safe incremental parsing (holds without advancing), keep-alive connection reuse, strict rejection of malformed requests (obs-fold, chunked request bodies, bad versions). Buffered + chunked-SSE response paths.
- **JSON** (`src/server/json.*`) — minimal strict parser/serializer (rejects leading zeros, trailing commas, unterminated strings), round-trip stable, full `\uXXXX` + surrogate-pair handling.
- **OpenAI-compatible API** (`src/server/api_server.*`) — `POST /v1/chat/completions` (buffered JSON or `stream:true` SSE), `POST /v1/completions`, `GET /v1/models`, `GET /health`, `GET /metrics`. Strict 400s with OpenAI-style error objects; usage counters; `GenerationBackend` interface keeps the API layer fully testable against a fake backend.

Gotchas encoded in code + tests: chunked SSE responses must **not** carry `Content-Length`; stream-parser deltas are intentionally fragmented across chunks (partial-tag hold window) — clients concatenate, as OpenAI clients do.

## Build & test

Requires: C++20 compiler, CMake ≥ 3.20. GPU features (`--gpu-gb`, `--gpu-moe-gb`) need ROCm ≥ 7 and a gfx1100 GPU; the CMake build stays CPU-only and the GPU path is built by a split hipcc/g++ recipe (see `docs/M6_GPU_PLAN.md`).

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build          # 25 suites; fast path skips real-model tests

# Real-model verification (needs the 33 GB GGUF):
NEURALIX_TEST_GGUF=/path/to/model.gguf ctest --test-dir build

# Diagnostics:
./build/neuralix_inspect model.gguf            # tensor inventory + topology
NEURALIX_DEBUG_NAN=1 ./build/test_real_forward # per-block NaN/max-abs dump
```

Build flags: `-Werror -Wall -Wextra`, zero warnings policy.

## Kernel provenance

Every kernel documents its source line-by-line in its header:

| Kernel | Ground truth |
|---|---|
| Dequantization (IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, BF16/F16/F32) | `ggml/src/ggml-quants.c` — bit-exact, 9/9 types |
| Gated DeltaNet | `ggml-cpu/ops.cpp` + `models/qwen4exp.cpp` (KDA decay, delta rule, GQA) |
| QSA / lightning indexer / FSA | `build_qsa_sel` / `build_attn_qsa` + `ggml_compute_forward_lightning_indexer` |
| IMROPE RoPE | `ggml_compute_forward_rope_flt` + mrope cache init (dimension_sections [11,11,10,0], freq_base 1e7) |
| MoE router | softmax + deterministic top-k (lower index wins ties), counting-sort dispatch |
| Hyper-connections | `build_hc_mix` / `build_hc_combine` grouped-RMSNorm semantics |
| BPE tokenizer | Qwen3.5 pre-tokenizer + GPT-2 byte_to_unicode + ignore_merges (llama.cpp transcription; 10/10 golden id-exact vs llama-server `/tokenize`) |
| Chat template | Jinja template embedded in the GGUF, byte-exact vs jinja2 on 10 golden cases |

## Roadmap

- [x] **M1** — GGUF v3 parser, tensor validator (912/912 tensors on real model)
- [x] **M2** — memory tier: slab/bump allocators, expert cache, engram streamer
- [x] **M3** — kernel library (all CPU references verified; HIP ports pending)
- [x] **M4.1** — CPU graph executor + real-weight forward verification
- [ ] **M4.2–4.5** — HIP graph capture, chunked prefill, radix prefix cache, MTP speculative verifier
- [x] **M5** — serving layer: BPE tokenizer (golden-verified), chat template (byte-exact), sampler + generation loop, epoll HTTP/SSE server, OpenAI-compatible API (chat/completions + SSE streaming + completions + models + health + metrics)
- [x] **M5.5** — `neuralix-serve`: real 33 GB model wired into `GenerationBackend`, CLI launcher, verbose request log, modular status dashboard
- [ ] **M6** — HIP integration on gfx1100: ✅ readiness probe, ✅ hip_gemv + logits-head offload, ✅ fused native-quant MoE (live-verified), 🟡 KV-cache incremental decode, ⚪ TTFT/TPS benchmark matrix

## License

Personal project — see repo owner.