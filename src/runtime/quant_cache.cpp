#include "runtime/quant_cache.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "kernels/quant/dequant_cpu.hpp"
#include "runtime/thread_pool.hpp"

namespace neuralix::runtime {

namespace {

// Same shape contract as GGUFWeightProvider::dequantize (the executor
// indexes w[i * cols + o]; 3-D expert tensors pass through unchanged —
// native row-major ((i*d1)+f)*d2+e already equals the executor layout).
void tensor_shape(const gguf::TensorInfo& info, size_t& rows, size_t& cols) {
    if (info.dimensions.empty()) {
        throw std::runtime_error("quant_cache: tensor " + info.name + " has no dims");
    }
    if (info.dimensions.size() == 1) {
        rows = 1;
        cols = info.dimensions[0];
    } else if (info.dimensions.size() == 2) {
        rows = info.dimensions[0];
        cols = info.dimensions[1];
    } else if (info.dimensions.size() == 3) {
        rows = info.dimensions[0] * info.dimensions[1];
        cols = info.dimensions[2];
    } else {
        throw std::runtime_error("quant_cache: unsupported rank " +
                                 std::to_string(info.dimensions.size()) + " for " +
                                 info.name);
    }
    if (rows * cols != info.num_elements()) {
        throw std::runtime_error("quant_cache: shape/dims mismatch for " + info.name);
    }
}

} // namespace

QuantDequantCache::QuantDequantCache(const gguf::GGUFFile& file, size_t big_cap,
                                     size_t small_cap)
    : file_(file), big_cap_(big_cap), small_cap_(small_cap) {}

void QuantDequantCache::evict_big_if_needed() const {
    // Evict LRU big entries until under the big cap.
    for (auto lit = lru_.begin(); lit != lru_.end();) { // front = LRU
        if (big_bytes_ <= big_cap_) break;
        auto cit = cache_.find(*lit);
        if (cit == cache_.end() || !cit->second.big) { ++lit; continue; }
        big_bytes_ -= cit->second.data.size() * sizeof(float);
        cache_.erase(cit);
        lit = lru_.erase(lit);
        ++evictions_;
    }
}

void QuantDequantCache::evict_small_if_needed() const {
    for (auto lit = lru_.begin(); lit != lru_.end();) {
        if (small_bytes_ <= small_cap_) break;
        auto cit = cache_.find(*lit);
        if (cit == cache_.end() || cit->second.big) { ++lit; continue; }
        small_bytes_ -= cit->second.data.size() * sizeof(float);
        cache_.erase(cit);
        lit = lru_.erase(lit);
        ++evictions_;
    }
}

const float* QuantDequantCache::get_tensor(const std::string& name, size_t& rows,
                                           size_t& cols) const {
    auto it = cache_.find(name);
    if (it != cache_.end()) {
        ++hits_;
        // Move to MRU end.
        lru_.erase(std::find(lru_.begin(), lru_.end(), name));
        lru_.push_back(name);
        rows = it->second.rows;
        cols = it->second.cols;
        return it->second.data.data();
    }

    // Miss: dequantize from the mmap (page-cache backed; the kernel can
    // evict source pages without swap — this is the whole point).
    ++misses_;
    const gguf::TensorInfo* info = file_.find_tensor(name);
    if (!info) {
        throw std::runtime_error("quant_cache: unknown tensor " + name);
    }
    tensor_shape(*info, rows, cols);

    const auto span = file_.get_tensor_data(*info);
    if (span.size_bytes() < info->size_bytes) {
        throw std::runtime_error("quant_cache: mmap span too small for " + name);
    }

    Entry e;
    e.rows = rows;
    e.cols = cols;
    e.big = info->num_elements() >= kBigElem;
    e.data.resize(info->num_elements());
    const int type_id = static_cast<int>(info->type);
    // M6.5: parallel block-range dequant (bitwise-identical to the
    // sequential path — disjoint block writes, same per-block decoders).
    // Falls back to sequential dequant_row for unsupported types. This is
    // the prefill-latency fix: single-threaded big-tensor dequant was the
    // bottleneck (llama.cpp-class load times need this).
    bool ok = false;
    if (type_id == 0) {
        ok = kernels::dequant_row_parallel(type_id, span.data(), e.data.data(),
                                           info->num_elements());
    } else {
        // Parallel fill, then verify with the sequential decoder (cheap
        // sanity: catches a type the parallel switch missed leaving zeros).
        ok = kernels::dequant_row_parallel(type_id, span.data(), e.data.data(),
                                           info->num_elements()) &&
             kernels::dequant_row(type_id, span.data(), e.data.data(),
                                  info->num_elements());
    }
    if (!ok) {
        throw std::runtime_error("quant_cache: dequant failed for " + name);
    }

    const size_t bytes = e.data.size() * sizeof(float);
    lru_.push_back(name);
    cache_.emplace(name, std::move(e));
    if (e.big) {
        big_bytes_ += bytes;
        evict_big_if_needed();
    } else {
        small_bytes_ += bytes;
        evict_small_if_needed();
    }

    auto cit = cache_.find(name);
    rows = cit->second.rows;
    cols = cit->second.cols;
    return cit->second.data.data();
}


// ---- M5.9 P0-a: single expert plane (delegates to the SHARED cache) -------
// One implementation across providers (ExpertPlaneCache) — bench path
// (GGUFWeightProvider) and serving path share the same strided block decode
// + bounded plane LRU. History: the old inline version materialized whole
// 1 GB FP32 stacks (132 GB across blocks -> 27 GB swap, 899 misses/forward).
const float* QuantDequantCache::get_expert_plane(const std::string& name,
                                                 int expert, size_t& rows,
                                                 size_t& cols) const {
    return plane_cache_.get(file_, name, expert, rows, cols);
}

} // namespace neuralix::runtime
