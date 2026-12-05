# NeuraliX

A standalone C++20 inference + serving engine for **Qwen4-35B-A3B** (GGUF), built for **AMD RX 7900 XTX** (`gfx1100`, RDNA3). No llama.cpp dependency at runtime — every kernel is transcribed or designed from scratch, with the local llama.cpp tree as mathematical ground truth only.

> **Status**: M1–M3 complete (parser, memory tier, kernel library), M4.1 complete (CPU graph executor with verified full 41-block forward pass on real dequantized weights). GPU (HIP) execution lands at M6.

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

## Build & test

Requires: C++20 compiler, CMake ≥ 3.20. (ROCm/HIP paths are configured but unused until M6.)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build          # 14 suites; fast path skips real-model tests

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

## Roadmap

- [x] **M1** — GGUF v3 parser, tensor validator (912/912 tensors on real model)
- [x] **M2** — memory tier: slab/bump allocators, expert cache, engram streamer
- [x] **M3** — kernel library (all CPU references verified; HIP ports pending)
- [x] **M4.1** — CPU graph executor + real-weight forward verification
- [ ] **M4.2–4.5** — HIP graph capture, chunked prefill, radix prefix cache, MTP speculative verifier
- [ ] **M5** — serving (OpenAI-compatible HTTP/SSE)
- [ ] **M6** — HIP integration on gfx1100 (the GPU unlock)

## License

Personal project — see repo owner.