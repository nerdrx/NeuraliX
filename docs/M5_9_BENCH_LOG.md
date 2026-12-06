# NeuraliX M5.9 — CPU Inference Optimization Log

## Results (RX 7900 XTX host, 62 GB RAM, 32c Zen 5)

Model: Qwen4-35B-A3B-abliterated-Mix-33G.gguf, cold forward, 4 tokens, 1 pass.

| Stage | Time | Notes |
|---|---|---|
| Pre-P0 baseline | 525 s+ | full-tensor FP32 dequant LRU; 132 GB stack materialization -> 27 GB swap thrash |
| P0-a (8527ec1) | 525-639 s | strided single-expert plane dequant; plane LRU (measured under llama-server load) |
| P0-a+P0-b+P0-a4 | **58.9 / 72.5 s** | all-core GEMV + grouped parallel plane decode; two consecutive clean runs under load avg ~9-13 => **~7-9x vs baseline** |

Caveat: llama-server runs on this host concurrently — absolute numbers skew
with load; relative A/B on the same load is what matters.

## What each P0 did

- **P0-a**: expert stacks are [d0, d1, 256] with expert as the FASTEST dim,
  so one 256-element quant block IS one (i,f) row across all experts.
  `dequant_expert_plane` decodes just element `e` of every block straight
  from the mmap — ~145 MB read / 4 MB write per plane instead of materializing
  the full 1 GB FP32 stack. Bit-exact unit test in tests/.
- **P0-b**: deterministic ThreadPool (fac9aa6). Contiguous static chunks,
  disjoint output writes, fixed inner-loop order => bitwise-identical to
  sequential. Wired into logits head, MoE experts, recurrent-block GEMVs.
  Weight provider LRU made mutex-safe (workers fetch concurrently).
- **P0-a4**: grouped multi-expert decode — ONE pass over the quant blocks
  fills all 8 routed experts' planes, parallelized over disjoint block
  ranges (bitwise-identical for any split). 8 experts = 1 scan, not 8.

## Gotchas (do not re-learn these the hard way)

1. **ThreadPool single-slot design**: workers see the job via a generation
   flip on a shared slot, NOT a queue (queue = only the popping worker sees
   it, `done >= threads_` never fires). And the done-increment + cv notify
   MUST happen under the same mutex the submitter's wait predicate holds,
   or the wakeup race hangs ctest at test_generator.
2. **Plane pointer lifetime**: cache misses evict LRU entries and invalidate
   previously returned pointers. The executor MUST fetch -> consume -> fetch
   per stage. Holding gate+up+down pointer sets across three grouped fetches
   segfaulted the real-model bench ~30 s in (960 planes needed > 512-plane
   cap). Synthetic tests don't catch it (no eviction at test scale).
3. **pkill -f patterns match the wrapper shell's own command line** —
   killed my own terminal session that way. Use pgrep first, or exact
   binary paths.
4. `dequantize()` under the provider lock is safe (pure read of mmap);
   don't "optimize" it out from under mu_ without re-checking the race.
5. Bench with `stdbuf -oL` or direct-to-file logging: piping through
   `tail` loses all output when the process segfaults (block buffering).
6. **parallel_gemv K != C**: W is row-major [K, C] — K = reduction length
   (usually n_embd), C = row stride (often >> K, e.g. vocab). One param
   for both = OOB reads (logits head segfault) or silently-truncated
   sums (MoE planes summed 512 of 2048 inputs). Synthetic determinism
   tests CANNOT catch this — parallel-vs-parallel compares the same wrong
   answer twice. Only real-dimension runs or an independent reference do.
7. **The model MIXES quant types across blocks** ("Mix-33G"): blk.24's
   ffn_down_exps is neither IQ4_XS nor Q4_K. Any type-specialized fast
   path MUST have the full-dequant + strided-copy fallback or it throws
   mid-forward (~25 blocks in).

## Next: M6 (GPU)

See docs/M6_GPU_PLAN.md — partial dense-weight offload to the 7900 XTX
(33 GB GGUF doesn't fit 24 GB VRAM); experts stay on the optimized CPU path.