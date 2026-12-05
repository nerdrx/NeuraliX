# NeuraliX Architecture

**High-performance C++20/HIP inference engine for Qwen4-35B-A3B on AMD RX 7900 XTX**

---

## Hardware Target

- **GPU**: AMD Radeon RX 7900 XTX (`gfx1100`, RDNA 3)
- **VRAM**: 24 GB GDDR6
- **Bandwidth**: 960 GB/s
- **Infinity Cache**: 96 MB
- **Host**: Linux, NVMe storage for model weights

---

## Model Architecture: Qwen4-35B-A3B

> **VERIFIED 2026-12-05** against the real `orcarouter/Qwen4-35B-A3B-abliterated-Mix-33G.gguf`
> (33.1 GB, GGUF v3, arch `qwen4exp`, 912 tensors, 65 metadata KVs).
> Where this section differs from the original spec draft, the file is truth.

### Hybrid Attention Topology

Block styles alternate per the file's `qwen4exp.attention.recurrent_layers`
pattern `RRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFRRRFF` (30 recurrent / 11 sparse;
last two blocks are sparse):

**Gated DeltaNet (Recurrent / SSM)** — blocks with `ssm_*` tensors:
- `ssm_a [32]`, `ssm_dt.bias [32]` → 32 recurrent heads
- `ssm_conv1d [4, 8192]`, `ssm_beta_alpha [2048, 64]`, `ssm_out [4096, 2048]`
  (4096 = 32 heads × 128 head dim), `attn_qkv_gate [2048, 12288]`
- Recurrent state in VRAM (no quadratic KV growth)

**Sparse Attention** — blocks with `indexer.*` tensors:
- `attn_q [2048, 8192]`, `attn_k/attn_v [2048, 512]` (2 KV heads × 256),
  `attn_output [4096, 2048]` (16 Q heads × 256), q/k norms [256]
- **MQA Indexer**: `indexer.q_proj [2048, 512]` (4×128), `indexer.k_proj [2048, 128]`
  (1×128), both BF16; indexer norms [128]
- Block-sparse attention: top-512 blocks / 2048 token budget

### Fine-Grained Mixture-of-Experts

- **41 blocks** total (40 trunk + 1 MTP block), hidden dim **2048**
- **256 routed experts + 1 shared expert** per layer
- **Active per token**: 8 routed + 1 shared (`expert_used_count = 8`)
- **Expert intermediate dimension**: 512
- **Experts are STACKED 3-D tensors**, not per-expert files:
  `ffn_gate_exps [2048, 512, 256]`, `ffn_up_exps [2048, 512, 256]`,
  `ffn_down_exps [512, 2048, 256]` — one mmap slice per expert = innermost plane
- Router: `ffn_gate_inp [2048, 256]` F32 + shared-expert gate `ffn_gate_inp_shexp [2048]`
- **Hyper-connections** (gated residual): 4 branches (`hc_width 8192 = 4×2048`),
  bottleneck rank 256 — `hc_*_up [256, 8192]`, `hc_*_down_inject [8192, 260]`, norms [8192]
- Mixed quantization ("Mix-33G"): per-tensor types vary within allowed sets
  (Q4_K / Q5_K / IQ4_XS for routed experts; Q8_0 / Q5_K elsewhere)

### N-Gram Engram & Multi-Token Prediction

- **Engram table**: `per_layer_token_embd.weight [128, 160,003,584]` — 20.48B params,
  **IQ4_NL** (11.26 GiB), NOT Q8_0 as originally spec'd. Streamed via mmap on demand.
- **PLE block** (blk.1): `ple_key/value [2048, 8192/2048]` BF16 + conv/norm tensors
- **MTP head**: inside final block (blk.40) as `nextn.*` tensors
  (`eh_proj [4096, 2048]`, `hc_head_*`, `enorm`/`hnorm`), vocab shared with
  `output.weight [2048, 248320]` Q6_K — enables native speculative decoding

---

## Memory Architecture (Strata-Style Tiered MoE)

### VRAM Budget Partitioning (24 GB total)

```
┌─────────────────────────────────────────┐
│ Fixed Residency (8-10 GB)               │
│ - Shared experts (40 layers × 1)        │
│ - Attention/DeltaNet projections        │
│ - Norms, router weights                 │
│ - MTP head                              │
│ - Sparse KV cache (active sequences)    │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│ Dynamic Expert Pool (14-16 GB)          │
│ - Lock-free LRU/LFU cache               │
│ - Frequency-weighted eviction           │
│ - Stores hottest routed experts         │
│ - Async PCIe DMA from NVMe              │
└─────────────────────────────────────────┘
```

### Zero-Copy GGUF Loading

- **Memory-map** GGUF files directly into host RAM, parse headers in-place
  (verified: 912-tensor header + 65 KVs parsed in **15 ms**, zero copies)
- **Format support** (observed in target file): `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`,
  `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32` — all with verified block layouts
- **Split-file support deferred**: target model is a single 33 GB file
- **`hipHostRegister`** for zero-copy GPU access to host buffers (M3)
- **Engram streamer**: on-demand paging from NVMe for the 20.48B-param table (M2)

### Async PCIe DMA & CPU Fallback

**On cache miss during routing:**
1. **HIP async path**: overlap `hipMemcpyAsync` transfers over dedicated DMA stream
2. **CPU fallback path**: execute cold experts on AVX-512/AVX2 worker threads in system RAM
3. **Accumulation**: asynchronous reduction of CPU/GPU expert outputs

---

## Execution Model (Radiance-Style Low-Overhead HIP)

### Custom RDNA 3 (gfx1100) Kernels

**Wave32 Mode** — tuned for RDNA 3 architecture:
- 32 threads per wavefront (vs 64 on CDNA)
- Optimized for latency hiding, not raw throughput

**Fused Dequant + GEMV/GEMM:**
- Dequantize GGUF blocks (`Q4_K`, `Q6_K`, `IQ4_XS`, `Q8_0`) directly in registers/LDS
- No intermediate FP16 weight writes to global VRAM
- Maximizes L2/Infinity Cache hit rates

**rocwmma Integration:**
- `__builtin_amdgcn_wmma_f16_16x16x16_f16` intrinsics
- Wave32-optimized matrix operations
- Fused with dequantization for expert FFNs

**Fused MoE Top-K & Dispatch:**
- Single kernel: router softmax → Top-8 selection → token permutation → weighted reduction
- HIP Graph capture per decode step (eliminate launch latency)

**Flash-Sparse-Attention & DeltaNet:**
- Custom kernels for Gated DeltaNet state updates
- Block-sparse attention with FP8/Q8_0 quantized KV cache
- RoPE applied in-kernel (no separate pass)

### Kernel Organization

```
src/kernels/
├── quant/           # Q4_K, Q6_K, IQ4_XS, Q8_0 dequantization
├── gemm/            # GEMV/GEMM with fused dequant
├── moe/             # Router, Top-K, dispatch, reduction
├── attention/       # Flash-Sparse-Attention, DeltaNet scan
├── rope/            # RoPE (dim 64)
├── norm/            # RMSNorm, LayerNorm
└── wmma/            # rocwmma wrappers for Wave32
```

---

## Speculative Decoding & Long-Context Pipeline

### Native MTP Speculative Loop

1. **Draft phase**: MTP head generates K candidate tokens (K=4-8 typical)
2. **Verify phase**: single batched forward pass over all K drafts
3. **Rollback**: cleanly revert DeltaNet recurrent states and KV pointers on rejection

**Benefits:**
- 2-3× decode throughput on repetitive text
- No auxiliary draft model required (native to Qwen4)

### Chunked Prefill & Prefix Caching

- **Chunk size**: configurable (2048-8192 tokens)
- **Radix-tree prefix cache**: 
  - Snapshots sparse KV blocks
  - Snapshots DeltaNet recurrent states
  - Enables multi-turn conversations with cached context

---

## Production Serving Layer

### HTTP/SSE Server (epoll/io_uring)

**Endpoints:**
- `POST /v1/chat/completions` — OpenAI-compatible chat API
- `POST /v1/completions` — text completion API
- `POST /v1/messages` — Anthropic-compatible messages API
- `GET /v1/models` — model metadata
- `GET /metrics` — live telemetry (cache hit rate, PCIe bandwidth, tok/s, MTP acceptance)

**Zero heavy dependencies:**
- Pure C++20, no Python runtime
- `epoll` for event loop (or `io_uring` for Linux 5.10+)
- Native SSE streaming for token-by-token output

### Native Qwen4 Parsers

**Thinking block extraction:**
- Parse `` blocks separately from final content
- Streaming-safe incremental parser

**Tool calling:**
- Grammar-constrained JSON output
- Native Qwen4 tool schema parsing

**BPE Tokenizer:**
- Built-in tokenizer (no external dependencies)
- Supports Qwen4 vocab (248,320 tokens)

---

## Repository Structure

```
NeuraliX/
├── ARCHITECTURE.md          # This file
├── TODO.md                  # Milestone tracking
├── CMakeLists.txt           # Top-level build config (gfx1100 target)
├── src/
│   ├── gguf/                # GGUF v3 parser, tensor validator, mmap loader
│   │   ├── gguf_parser.hpp/cpp        # ✅ M1 complete, verified on real model
│   │   ├── tensor_validator.hpp/cpp   # ✅ M1 complete, 912/912 tensors exact
│   │   └── engram_streamer.hpp/cpp    # (M2, planned)
│   ├── kernels/             # RDNA 3 Wave32 HIP kernels
│   │   ├── quant/
│   │   ├── gemm/
│   │   ├── moe/
│   │   ├── attention/
│   │   ├── rope/
│   │   ├── norm/
│   │   └── wmma/
│   ├── memory/              # VRAM management, caching, async DMA
│   │   ├── slab_allocator.hpp/cpp
│   │   ├── lru_cache.hpp/cpp
│   │   ├── async_stream.hpp/cpp
│   │   └── cpu_fallback.hpp/cpp
│   ├── runtime/             # Graph execution, scheduling, speculative decoding
│   │   ├── graph_executor.hpp/cpp
│   │   ├── hip_graph.hpp/cpp
│   │   ├── chunked_prefill.hpp/cpp
│   │   ├── radix_cache.hpp/cpp
│   │   └── mtp_verifier.hpp/cpp
│   └── server/              # HTTP/SSE server, tokenizer, parsers
│       ├── http_server.hpp/cpp
│       ├── tokenizer.hpp/cpp
│       ├── qwen4_parser.hpp/cpp
│       └── cli.hpp/cpp
├── tools/                   # Standalone dev tools
│   └── neuralix_inspect.cpp # GGUF dump + Qwen4 validation on real files
└── tests/                   # Host-side unit tests (ctest)
    ├── test_common.hpp          # CHECK macro (NDEBUG-proof)
    ├── test_gguf_parser.cpp     # ✅ header/type/mmap unit tests
    ├── test_gguf_integration.cpp# ✅ synthetic full-file parse tests
    ├── test_tensor_validator.cpp# ✅ schema tests + env-gated real-model e2e
    ├── test_quant_math.cpp      # (M3, planned)
    ├── test_router.cpp          # (M3, planned)
    ├── test_prefix_cache.cpp    # (M4, planned)
    └── test_http_stream.cpp     # (M5, planned)
```

---

## Build & Verification Strategy

### Critical Constraint

**GPU is occupied** running the agent's own LLM backend. No live inference during development.

### Verification Loop

1. **Compilation**: `hipcc --offload-arch=gfx1100 -O3 -std=c++20 -Werror`
2. **CPU-side unit tests**:
   - GGUF parsing correctness
   - Quantized math accuracy (vs FP32 reference)
   - Router logic, Top-K selection
   - KV-cache indexing, prefix cache rollback
   - HTTP/SSE framing
3. **Static inspection**:
   - `llvm-objdump` for register usage
   - `hipcc --save-temps` for occupancy analysis
   - Verify zero VGPR spilling

### Performance Targets (post-GPU-unlock)

- **Prefill**: >500 tok/s (chunked, batched)
- **Decode**: >80 tok/s (speculative, MTP-verified)
- **Cache hit rate**: >85% (dynamic expert pool)
- **PCIe bandwidth**: >25 GB/s (async DMA overlap)

---

## Design Principles

1. **Zero-copy wherever possible**: mmap → pinned RAM → GPU access without copies
2. **Fused kernels**: minimize global memory round-trips
3. **Wave32 optimization**: tune for RDNA 3 latency hiding, not raw FLOPS
4. **Lock-free caching**: frequency-weighted LRU without mutex contention
5. **Speculative by default**: MTP head always active, rollback on rejection
6. **Production-grade serving**: OpenAI/Anthropic-compatible APIs out of the box

---

## Milestones (See TODO.md)

- **M1**: Foundation — CMake, GGUF parser, Qwen4 validator ✅ **COMPLETE**
  (zero-warning build, 3/3 ctest suites, real 33 GB model validates 912/912 tensors)
- **M2**: Memory tier — VRAM allocator, LRU cache, async DMA
- **M3**: Core kernels — dequant GEMM, MoE dispatch, attention
- **M4**: Runtime — graph executor, chunked prefill, MTP verifier
- **M5**: Serving — HTTP server, tokenizer, parsers
- **M6**: Integration — end-to-end inference, performance tuning

**Current**: M2 (Memory tier)