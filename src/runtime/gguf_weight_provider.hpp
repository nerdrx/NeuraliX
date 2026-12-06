#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf/gguf_parser.hpp"
#include "runtime/expert_plane_cache.hpp"
#include "runtime/graph_executor.hpp"

namespace neuralix::runtime {

// GGUFWeightProvider: serves FP32 tensors dequantized from a real GGUF file.
//
// Memory strategy:
//   - The GGUF file is mmap'd (MAP_PRIVATE, PROT_READ): the 33 GB file lives in
//     page cache, not in our heap. Touched pages are evicted under pressure.
//   - Dequantized tensors are cached in an LRU of configurable capacity.
//     Each cache entry holds FP32 data (4 bytes/weight) sized to the tensor.
//   - The cache is a simple linked-list + hash map; no background threads.
//
// Tensor layout:
//   - 2-D tensors are returned as row-major [rows, cols] FP32.
//   - 1-D tensors (norms, biases) are returned as [1, len].
//   - The executor's fetch_matrix / get_tensor_1d call sites expect this layout.
//
// Thread safety: the LRU bookkeeping (cache_/lru_order_/tick_/counters) is
// guarded by a mutex so the P0-b worker pool can call get_tensor from
// several threads during the first forward. Misses dequantize under the
// lock (correctness over throughput; steady state is all hits). The mmap
// itself is PROT_READ and shared safely.
class GGUFWeightProvider : public WeightProvider {
public:
    // Open + parse the GGUF header (mmap is lazy; data pages fault on first touch).
    // max_cache_bytes: LRU cap for dequantized tensors (default 4 GB).
    static std::unique_ptr<GGUFWeightProvider> open(const std::string& path,
                                                     size_t max_cache_bytes = 4ull << 30);
    ~GGUFWeightProvider();

    const float* get_tensor(const std::string& name, size_t& rows, size_t& cols) const override;

    // M5.9 P0-a: strided single-expert planes via the shared plane cache —
    // never materializes the 1 GB FP32 stack for expert GEMVs.
    const float* get_expert_plane(const std::string& name, int expert,
                                  size_t& rows, size_t& cols) const override;

    // Access to the underlying parsed file (for inventory / tests).
    const gguf::GGUFFile& file() const { return file_; }

    // M6.3: zero-copy raw file bytes for native-quant backends (MoE expert
    // stacks). index_ is built once at open() and read-only afterwards, so
    // this needs no lock; get_tensor_data is pure offset math on the mmap.
    std::span<const uint8_t> get_tensor_raw(const std::string& name) const override {
        auto it = index_.find(name);
        if (it == index_.end()) return {};
        return file_.get_tensor_data(*it->second);
    }

    // Stats (for tests / diagnostics).
    size_t cache_hits() const { return cache_hits_; }
    size_t cache_misses() const { return cache_misses_; }
    size_t cache_bytes() const { return cache_bytes_; }
    size_t cache_capacity() const { return cache_capacity_; }

    // M5.9 P0-a4: grouped multi-expert fetch — delegates to the shared plane
    // cache's grouped decode (ONE parallel scan fills all missing planes).
    std::vector<const float*> get_expert_planes(
            const std::string& name, const std::vector<int>& experts) const override {
        return plane_cache_.get_planes(file_, name, experts);
    }

private:
    struct CacheEntry {
        std::string name;
        std::vector<float> data;   // FP32, row-major
        size_t rows, cols;
        uint64_t lru_tick = 0;     // bumped on each access
    };

    // Dequantize one tensor from the mmap into a fresh FP32 vector.
    // Throws on unknown tensor / unsupported type / shape mismatch.
    std::vector<float> dequantize(const gguf::TensorInfo& info) const;

    // LRU bookkeeping.
    void touch(const std::string& name) const;
    void evict_if_needed() const;

    gguf::GGUFFile file_;                          // owns the mmap (munmap in dtor)
    std::unordered_map<std::string, const gguf::TensorInfo*> index_;  // name -> info
    mutable std::unordered_map<std::string, CacheEntry> cache_;
    mutable std::vector<std::string> lru_order_;  // front = LRU, back = MRU
    mutable std::mutex mu_;                       // guards everything mutable
    mutable uint64_t tick_ = 0;
    mutable size_t cache_bytes_ = 0;
    mutable size_t cache_hits_ = 0;
    mutable size_t cache_misses_ = 0;
    size_t cache_capacity_;
    // M5.9 P0-a: expert-plane LRU (separate from the full-tensor LRU so
    // expert traffic never evicts norms/projections and vice versa).
    mutable ExpertPlaneCache plane_cache_;
};

} // namespace neuralix::runtime