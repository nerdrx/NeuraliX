#include "runtime/quant_cache.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "kernels/quant/dequant_cpu.hpp"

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
    if (!kernels::dequant_row(type_id, span.data(), e.data.data(),
                              info->num_elements())) {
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

// ---- M5.9 P0-a: single expert plane ---------------------------------------
// Dequantizes ONLY the requested plane of a 3-D stacked tensor straight from
// the mmap. Why this exists: the full-stack path materializes [d0,d1,d2] as
// FP32 (1 GB per Qwen4 expert stack, ~132 GB across 41 blocks) which thrashes
// any LRU into swap (measured 27 GB VmSwap, 899 re-dequant misses per
// forward). Only top-k of n_experts fire per token, so per-plane dequant +
// a small bounded plane cache removes the thrash entirely.
//
// LAYOUT (verified against the real file, M1 + dump_tensors):
//   blk.N.ffn_gate_exps/ffn_up_exps: IQ4_XS [2048, 512, 256]  (d0,d1,d2)
//   blk.N.ffn_down_exps:             Q4_K   [ 512,2048, 256]
//   element (i, f, e) at quantized-linear index (i*d1 + f)*d2 + e
//   -> a plane is NOT contiguous: it strides by d2 elements.
// We dequantize the full tensor ONCE into a scratch buffer (linear, fast,
// the quant kernels are sequential by design) and copy the strided plane
// out into a cached plane buffer. The scratch is thread_local and reused;
// only the ~4 MB plane lands in the bounded LRU. Steady state: zero full
// stacks in the cache, zero swap.

void QuantDequantCache::evict_planes_if_needed() const {
    // Plane cap is fixed (kPlaneCapBytes) — shared across all tensors.
    while (plane_bytes_.load() > kPlaneCapBytes && !plane_lru_.empty()) {
        const std::string victim = plane_lru_.front();
        plane_lru_.erase(plane_lru_.begin());
        auto vit = planes_.find(victim);
        if (vit == planes_.end()) continue;
        plane_bytes_ -= vit->second.data.size() * sizeof(float);
        planes_.erase(vit);
    }
}

const float* QuantDequantCache::get_expert_plane(const std::string& name,
                                                 int expert, size_t& rows,
                                                 size_t& cols) const {
    const std::string key = name + "#" + std::to_string(expert);
    {
        std::lock_guard<std::mutex> lk(plane_mu_);
        auto pit = planes_.find(key);
        if (pit != planes_.end()) {
            ++plane_hits_;
            pit->second.tick = ++tick_;
            // LRU touch: move to MRU end.
            plane_lru_.erase(std::find(plane_lru_.begin(), plane_lru_.end(), key));
            plane_lru_.push_back(key);
            rows = pit->second.rows;
            cols = 1;
            return pit->second.data.data();
        }
        ++plane_misses_;
    }

    // Miss: need the full tensor's quantized source. Reuse get_tensor's
    // dequant path but WITHOUT caching the full stack — call the file
    // directly so the 1 GB FP32 never enters the big-tensor LRU.
    const gguf::TensorInfo* info = file_.find_tensor(name);
    if (!info) {
        throw std::runtime_error("quant_cache: unknown tensor " + name);
    }
    if (info->dimensions.size() != 3) {
        throw std::runtime_error("quant_cache: get_expert_plane needs 3-D stack, got rank " +
                                 std::to_string(info->dimensions.size()) + " for " + name);
    }
    const size_t d0 = info->dimensions[0];
    const size_t d1 = info->dimensions[1];
    const size_t d2 = info->dimensions[2];
    if (expert < 0 || static_cast<size_t>(expert) >= d2) {
        throw std::runtime_error("quant_cache: expert " + std::to_string(expert) +
                                 " out of range [0," + std::to_string(d2) + ") for " + name);
    }

    const auto span = file_.get_tensor_data(*info);
    if (span.size_bytes() < info->size_bytes) {
        throw std::runtime_error("quant_cache: mmap span too small for " + name);
    }

    // Plane buffer: [d0*d1] FP32 (~4 MB for Qwen4 stacks).
    PlaneEntry e;
    e.rows = d0 * d1;
    e.data.resize(e.rows);

    // Fast path: strided block-level dequant (reads ~140 MB mmap, writes
    // 4 MB; bit-exact via the shared block decoders). Fallback for types
    // the plane kernel doesn't cover: full dequant into thread-local
    // scratch + strided copy (never cached as a full stack).
    const int type_id = static_cast<int>(info->type);
    if (kernels::dequant_expert_plane(type_id, span.data(), d0, d1, d2,
                                      expert, e.data.data())) {
        // ok — plane filled directly
    } else {
        thread_local std::vector<float> scratch;
        const size_t n = info->num_elements();
        scratch.resize(n);
        if (!kernels::dequant_row(type_id, span.data(), scratch.data(), n)) {
            throw std::runtime_error("quant_cache: plane dequant failed for " + name);
        }
        const size_t plane_stride = d1 * d2; // elements between consecutive i rows
        for (size_t i = 0; i < d0; ++i) {
            const float* src = scratch.data() + i * plane_stride + static_cast<size_t>(expert);
            float* dst = e.data.data() + i * d1;
            for (size_t f = 0; f < d1; ++f) {
                dst[f] = src[f * d2];
            }
        }
    }

    const size_t bytes = e.data.size() * sizeof(float);
    {
        std::lock_guard<std::mutex> lk(plane_mu_);
        e.tick = ++tick_;
        plane_lru_.push_back(key);
        planes_[key] = std::move(e); // key copied; still needed by find() below
        plane_bytes_ += bytes;
        evict_planes_if_needed();
    }

    auto cit = planes_.find(key);
    rows = cit->second.rows;
    cols = 1;
    return cit->second.data.data();
}

} // namespace neuralix::runtime