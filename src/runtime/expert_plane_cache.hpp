// Shared expert-plane cache (M5.9 P0-a): one home for the strided
// single-expert dequant + bounded plane LRU used by BOTH weight providers
// (QuantDequantCache serving path and GGUFWeightProvider bench path).
//
// Layout contract: expert stacks are [d0, d1, d2] with d2 == 256 == QK_K and
// element (i,f,e) at linear index (i*d1+f)*d2+e — so one quant block IS one
// (i,f) row across all experts and a plane is just element `e` of each block.
// kernels::dequant_expert_plane implements the strided decode bit-exactly
// (shared block decoders); this class adds the caching policy:
//   - key = tensor name + "#" + expert, value = contiguous FP32 [d0*d1]
//   - bounded byte cap (default 2 GB ~ 512 Qwen4 planes), LRU evicted
//   - mutex-guarded (the executor is single-threaded today; the pool work
//     in P0-b and multi-request serving must not corrupt the LRU)
//   - fallback for quant types the plane kernel doesn't cover: full
//     dequant into a thread-local scratch + strided copy (never cached as
//     a full stack)
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf/gguf_parser.hpp"

namespace neuralix::runtime {

class ExpertPlaneCache {
public:
    explicit ExpertPlaneCache(size_t cap_bytes = 2ull << 30) : cap_bytes_(cap_bytes) {}

    // Dequantized plane [d0*d1] FP32 for tensor `name` (3-D stack), expert
    // `expert`. Pointer valid until the next call on THIS cache instance
    // (eviction may invalidate earlier pointers). Throws on unknown tensor /
    // rank != 3 / expert out of range.
    const float* get(const gguf::GGUFFile& file, const std::string& name,
                     int expert, size_t& rows, size_t& cols) const;

    // M5.9 P0-a4: grouped fetch — returns one pointer per requested expert.
    // Cached experts are hits; ALL missing planes are decoded in ONE grouped
    // pass over the quant blocks (8 experts = 1 scan of ~145MB, not 8),
    // parallelized across the runtime pool over disjoint block ranges
    // (bitwise-identical contents for any split — blocks are independent).
    // Pointer stability: valid until the next MISS on this cache (eviction
    // may invalidate). Consume-before-next-miss is the executor contract.
    // Unsupported quant types fall back to per-expert get().
    std::vector<const float*> get_planes(const gguf::GGUFFile& file,
                                         const std::string& name,
                                         const std::vector<int>& experts) const;

    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    size_t bytes() const { return bytes_; }

private:
    struct Plane {
        std::vector<float> data;
        size_t rows = 0;
    };

    size_t cap_bytes_;
    mutable std::unordered_map<std::string, Plane> planes_;
    mutable std::vector<std::string> lru_; // front = LRU, back = MRU
    mutable std::mutex mu_;
    mutable size_t hits_ = 0, misses_ = 0, bytes_ = 0;
};

} // namespace neuralix::runtime