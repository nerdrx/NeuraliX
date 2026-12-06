// Per-tensor dequant cache (M6 prep): quantized-weight serving for CPU.
//
// WHY: the graph executor consumes FP32 tensors, but the real model stores
// ~26B weights as IQ4/Q4_K/Q8_0 mixes — full FP32 materialization is ~104 GB
// and thrashes any host LRU (measured: 50 GB swap churn on a 62 GB machine).
//
// STRATEGY: dequantize each tensor ONCE into a bounded host cache, in a
// policy split by tensor size:
//   - BIG (>= kBigBytes, i.e. the expert stacks + embeddings, ~10-11 GB each):
//     evicted FIFO-style by LRU with a hard cap. These dominate the model;
//     touching them repeatedly is what killed the FP32 LRU.
//   - SMALL (< kBigBytes): cached freely (norms, biases, small matmuls).
//
// The cache holds the DEQUANTIZED FP32 tensors; the quantized source stays
// in the mmap (page-cache backed, evictable by the kernel without swap).
// Net effect: steady-state RSS is bounded by the cache cap + small tensors,
// NOT by the FP32 working set.
//
// NOTE: this is the CPU-serving compromise until the M6 quantized GEMM
// (matmul directly on IQ4/Q4_K blocks, no FP32 materialization at all).
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <string>
#include <mutex>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf/gguf_parser.hpp"
#include "runtime/graph_executor.hpp"

namespace neuralix::runtime {

// Sizing policy (tuned for a 62 GB host serving a 33 GB GGUF):
//   tensors with num_elements >= kBigElem are "big" (expert stacks,
//   embeddings, per-head projections): the cache holds at most
//   big_cap_bytes of them, LRU-evicted. Everything else is "small".
//   8M elements = 32 MB FP32 — catches attn_qkv_gate (25M), expert stacks
//   (268M), embeddings (508M); per-block smalls (norms, ssm_out 8.4M...)
//   stay in the small pool.
inline constexpr size_t kBigElem = 8ull * 1024 * 1024;
inline constexpr size_t kBigCapBytes = 6ull << 30;      // 6 GB of big tensors
inline constexpr size_t kSmallCapBytes = 2ull << 30;    // 2 GB of small tensors
inline constexpr size_t kDefaultCapBytes = 8ull << 30;  // fallback total cap
// M5.9 P0-a: expert-PLANE cache cap. A plane is [n_embd*expert_ffn] FP32
// = 2048*512*4 = 4 MB for Qwen4-35B-A3B. 512 planes = 2 GB — bounded, and
// shared across ALL blocks/tensors (the router only fires 8 of 256 experts
// per token, so the working set is small and hot).
inline constexpr size_t kPlaneCapBytes = 2ull << 30;

class QuantDequantCache : public WeightProvider {
public:
    QuantDequantCache(const gguf::GGUFFile& file, size_t big_cap = kBigCapBytes,
                      size_t small_cap = kSmallCapBytes);

    const float* get_tensor(const std::string& name, size_t& rows, size_t& cols) const override;

    // M5.9 P0-a: dequantize ONE expert plane [d0, d1, d2] -> contiguous
    // [d0*d1] FP32 straight from the mmap. The plane buffer is reused per
    // (name, expert) so the hot path (same expert repeatedly across
    // requests) avoids re-dequant without ever materializing the full
    // 1 GB stack. Bounded LRU of plane buffers; big-tensor cap shared with
    // the full-tensor pool (planes are ~1/256th of a stack: ~4 MB each).
    const float* get_expert_plane(const std::string& name, int expert,
                                  size_t& rows, size_t& cols) const override;

    // Stats for diagnostics / /metrics.
    size_t hits() const { return hits_.load(); }
    size_t misses() const { return misses_.load(); }
    size_t evictions() const { return evictions_.load(); }
    size_t big_bytes() const { return big_bytes_.load(); }
    size_t small_bytes() const { return small_bytes_.load(); }
    size_t capacity_bytes() const { return big_cap_ + small_cap_; }

    // Byte counters are updated from get_tensor (const) — atomics keep the
    // status endpoint lock-free reads safe. (ticks_ likewise.)
    mutable std::atomic<uint64_t> big_bytes_{0};
    mutable std::atomic<uint64_t> small_bytes_{0};
    mutable std::atomic<uint64_t> hits_{0};
    mutable std::atomic<uint64_t> misses_{0};
    mutable std::atomic<uint64_t> evictions_{0};

private:
    struct Entry {
        std::vector<float> data; // FP32 dequantized, row-major
        size_t rows = 0, cols = 0;
        bool big = false;
        uint64_t tick = 0;
    };

    // M5.9 P0-a: one dequantized expert plane per (tensor, expert) key.
    struct PlaneEntry {
        std::vector<float> data; // FP32 [d0*d1], contiguous
        size_t rows = 0;         // d0*d1
        uint64_t tick = 0;
    };

    void evict_big_if_needed() const;
    void evict_small_if_needed() const;
    void evict_planes_if_needed() const;

    const gguf::GGUFFile& file_;
    mutable std::unordered_map<std::string, Entry> cache_;
    mutable std::vector<std::string> lru_; // front = LRU, back = MRU (all entries)
    // Plane cache: key = name + "#" + expert. Separate from the full-tensor
    // LRU so expert traffic can never evict norms/biases and vice versa.
    mutable std::unordered_map<std::string, PlaneEntry> planes_;
    mutable std::vector<std::string> plane_lru_;
    mutable std::atomic<uint64_t> plane_bytes_{0};
    mutable std::atomic<size_t> plane_hits_{0};
    mutable std::atomic<size_t> plane_misses_{0};
    // Guards plane_lru_/planes_ mutation; the executor calls get_expert_plane
    // sequentially today, but the worker pool (M5.7+) may not stay that way.
    mutable std::mutex plane_mu_;
    mutable std::atomic<uint64_t> tick_{0};
    size_t big_cap_, small_cap_;
};

} // namespace neuralix::runtime