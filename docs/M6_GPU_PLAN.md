# M6 GPU Path — Hardware Readiness & Plan (2026-12-06)

## Hardware (verified on-host)

| Device | Role | VRAM | Status |
|---|---|---|---|
| RX 7900 XTX (Navi 31, gfx1100) | primary compute | 24 GB | **25.1/24.0 GB used** — currently serving llama-server; ~free once stopped |
| Vega 10 (gfx900, 8 GB) | spare / offload | 8 GB | 5.8 GB used, older ISA — not worth targeting first |

- ROCm: **7.2** (`hipcc` HIP 7.2.53211, AMD clang 24) — OK.
- Host RAM: 62 GB (43 used, 8 free, 11 buff/cache). Tight — a 33 GB GGUF mmap
  + plane cache is fine, but do NOT load a second copy into RAM.

## Verdict

**33 GB GGUF does NOT fit in 24 GB VRAM.** Options, in order of preference:

1. **Partial offload (recommended)**: keep expert stacks in the mmap / plane
   cache on the host; move dense weights (embeddings, attention, router,
   output head — roughly the ~6 GB non-expert set) to the 7900 XTX. The
   biggest CPU costs (logits head GEMV, attention GEMVs) are dense and
   offload cleanly. Experts stay on the CPU path (P0-a4 grouped decode +
   parallel GEMV already optimized them).
2. **IQ2/IQ3 re-quant** of experts if full offload is ever required
   (quality loss; not recommended for this model).
3. **gfx900 spare GPU**: skip for now — wrong architecture for our kernels
   and only 8 GB.

## Kernel skeletons (first M6 PR)

All on gfx1100, FP32 accumulate, deterministic output order:

- `hip_gemv`: out[o] = sum_i x[i] * W[i*C + o] — one workgroup per 64
  output rows, x in LDS, W streamed. This replaces `parallel_gemv` for any
  tensor resident on GPU.
- `hip_dequant_iq4xs_plane` / `hip_dequant_q4_k_plane`: strided single-expert
  plane decode (port of `dequant_expert_plane`, bit-exact FP32 out). Enables
  offloading experts later without a CPU->GPU plane transfer of 4 MB.
- `hip_moe_gate_up_down`: fused per-expert gate/up/silu/mul/down for ONE
  token — the MoE hot loop as a single kernel launch per expert.
- Host-side dispatch: `GpuBackend` implementing the existing
  `WeightProvider`-adjacent interface; executor gains a `backend` selector
  so synthetic/CPU tests stay bit-identical (no GPU in tests).

## Determinism & testing

- Keep the CPU path as the reference: every HIP kernel gets a unit test
  comparing against its CPU twin on random data (tolerance: FP32 reordering
  -> relative 1e-4, or bitwise if accumulation order is preserved —
  preserve order where cheap).
- Executor-level: `forward_backend=cpu|gpu` producing logits within the
  tolerance above, on a small synthetic plan (CI without a GPU skips).

## Milestones

- M6.0 (this doc): readiness verified.
- **M6.1 DONE (d7c8d79)**: hip_gemv + bitwise-exact test + bench.
  Results vs CPU twin (XTX, gfx1100, under concurrent llama-server):
  expert gate 4.8x, expert down 13x, logits head **44.1x** (777 GB/s).
  Gotcha: pin fmaf on both sides of any CPU/GPU comparison — compiler
  contraction policies differ (details in commit message + bench log).
- **M6.2 DONE (04b6a8a)**: GemvBackend hook in the executor header +
  HipGemvBackend (device-resident weight LRU, 0.28 ms hit-path). 20/20
  integration checks on the XTX beside the live server (~150 MB peak).
  Bug of the day: implicit move ctor on a raw-pointer RAII wrapper
  double-owns the buffer — needs source-nulling move (skill updated).
- M6.3: expert planes on GPU (dequant kernels) + hip_moe_gate_up_down
  + attach HipGemvBackend inside GraphExecutor for real forwards.
- **M6.3 (1/3) DONE (cb6557e)**: GPU IQ4_XS/Q4_K block dequant, bitwise vs
  CPU on synthetic + 131k real expert blocks.
- **M6.3 (2/3) DONE (832b16d)**: fused MoE kernels over NATIVE interleaved
  quant (layout fact: E==QK_K==256 => one block == all experts of one
  (i,f) position). Single-lane decoders bitwise vs CPU; fused gate/up->silu
  ->down verified vs CPU reference on real blk.0 full geometry (norm err
  2.1e-06, deterministic). Remaining: (3/3) executor integration — route
  run_moe_ffn through a quant-aware backend + the stateful KV/DeltaNet fix.
- **M6.2b DONE (914fa18)**: executor routing (decode-shaped logits GEMV
  -> backend, false = CPU fallback) + `--gpu-gb` serve flag + real-model
  completion verified on port 8095 beside the live llama-server. Remaining
  wall-time is O(n^2) CPU recompute + cache thrash — M6.3 scope.
  Gotchas: non-const virtual needs non-const `this` (const-pointer call
  is a real C++ error); hipcc/lld won't link a g++ archive — split
  compile (hipcc) from link (g++ -lamdhip64); buffered requests outlive
  their client's timeout (use stream:true for long generations).
- **M6.3 DONE (cb6557e, 832b16d, 1de777b, 890508f, 0a590d4)**: fused MoE on
  the native interleaved-quant layout. KEY FINDING: E == QK_K == 256, so one
  256-weight quant block covers ALL experts of one (i,f) position — routed
  GEMV becomes a single-lane decode (~10 B of a block instead of a 1 GB FP32
  plane). Lane decoders (IQ4_XS + Q4_K) bit-exact vs full CPU dequant on all
  256 lanes; fused gate/up->silu->weighted-down kernel verified against a
  CPU reference from the same bytes on real blk.0 geometry (scale-normalized
  err 2.1e-06). Executor integration (890508f): `moe_ffn` virtual on
  GemvBackend (default false), `get_tensor_raw` zero-copy span on
  WeightProvider, per-token routing in run_moe_ffn with re-zero-on-fallback
  (CPU down-stage accumulates). LOGITS FIX: the old n_tokens==1 gate never
  fired in serving (generator sends full sequences) — now per-token.
  Live verification (0a590d4, port 8096, --gpu-moe-gb 0.8):
  moe_calls=324 moe_failures=0 — every MoE call on the GPU, real model.
  Gotchas found live: (1) flag parsing through static_cast<size_t> truncated
  0.8 GB budgets to 0 -> backend silently never attached (keep budgets
  double-typed); (2) QuantDequantCache lacked the get_tensor_raw override ->
  hook saw empty spans and silently stayed on CPU (EVERY WeightProvider
  subclass must override raw access or the fast path dies invisibly);
  (3) verification metric must be scale-normalized — per-element rel-err
  explodes on catastrophic cancellation near zero; (4) added BackendStatusModule
  (/status) exposing moe/gemv calls+failures so silent fallback is impossible.
  Honest perf status: MoE offload works, but end-to-end is still CPU-bound
  (attention/hc/router GEMVs + FP32 dequant thrash + O(n^2) recompute
  re-uploading 41x435 MB per step). KV-cache (P1-b) is what converts this
  into wall-clock wins; interleaved layout also means expert bytes can't be
  sliced per selected expert — full triples move (device LRU thrashes at
  <1 GB budgets; needs on-device repack or resident-epoch caching later).
- M6.4: TTFT/TPS benchmark matrix (CPU-only / partial / full) + docs.

## Risks / gotchas

- llama-server occupying the XTX — partial offload needs ~6-8 GB; coordinate
  with whatever is running (currently the user's live model server).
- Host RAM headroom for page cache is thin (8 GB free); the mmap relies on
  the kernel reclaiming pages — measure, don't assume.
- IQ4_XS block decode on GPU: 136-byte blocks, awkward vectorization; port
  carefully from the scalar CPU reference, verify bit-exact first, optimize
  second.