// M6.2: GPU-resident GEMV backend implementing the executor's GemvBackend
// hook. Weights are uploaded ONCE per tensor and cached on the device
// (bounded LRU) — per-call cost is only x/out transfers + kernel launch.
//
// Built by hipcc (NOT part of the CMake CPU build until the GPU build line
// lands; the CPU build keeps GemvBackend=null and current behavior).
// Verified standalone by tests/test_gpu_gemv_backend.cpp.
#pragma once

#ifdef __HIPCC__

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <atomic>
#include <vector>

#include <hip/hip_runtime.h>

#include "kernels/gpu/hip_gemv.hpp"
#include "runtime/graph_executor.hpp"

namespace neuralix::runtime {

// Device-resident weight cache + hip_gemv dispatch.
class HipGemvBackend : public GemvBackend {
public:
    explicit HipGemvBackend(size_t max_cache_bytes = 3ull << 30)
        : cap_bytes_(max_cache_bytes) {}

    ~HipGemvBackend() override {
        if (dX_) hipFree(dX_);
        if (dOut_) hipFree(dOut_);
    }
    HipGemvBackend(const HipGemvBackend&) = delete;
    HipGemvBackend& operator=(const HipGemvBackend&) = delete;

    // GemvBackend: W must be HOST memory (provider-owned) with stable
    // storage — the cache key is the host pointer, so a provider that
    // reallocates/moves weights must call reset(). Synchronous by contract.
    bool gemv(const float* x, const float* W, int K, int C,
              float* out, int n_out, float scale) override {
        if (!x || !W || !out || K <= 0 || C <= 0 || n_out <= 0) return false;

        const float* dW = device_weight(W, (size_t)K * C);
        if (!dW) return false;

        if (!ensure_scratch((size_t)K, (size_t)n_out)) return false;

        if (hipMemcpy(dX_, x, (size_t)K * sizeof(float),
                      hipMemcpyHostToDevice) != hipSuccess) return false;
        neuralix::kernels::hip_gemv(dX_, dW, K, C, dOut_, n_out, scale);
        if (hipDeviceSynchronize() != hipSuccess) return false;
        if (hipMemcpy(out, dOut_, (size_t)n_out * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) return false;
        return true;
    }

    size_t cached_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cached_bytes_;
    }
    size_t cache_hits() const override { return hits_.load(); }
    size_t cache_misses() const override { return misses_.load(); }

    // Drop all device weights (e.g. provider reloaded the model file).
    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        cache_.clear(); // Entry dtors hipFree
        lru_.clear();
        cached_bytes_ = 0;
        hits_ = misses_ = 0;
    }

private:
    struct Entry {
        float* p = nullptr;
        size_t bytes = 0;
        Entry() = default;
        // MOVE MUST NULL THE SOURCE: raw device pointer + freeing dtor.
        // Default "move" of a struct with raw members COPIES the pointer
        // without clearing it — the local `e` in device_weight then freed
        // the still-cached buffer at scope exit (kernel read unmapped VRAM:
        // "Page not present", size-dependent because freed VRAM reuse is
        // luck-of-the-draw). Same ownership class as the GGUF provider's
        // rehash-invalidation bug.
        Entry(Entry&& o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; }
        Entry(const Entry&) = delete;
        Entry& operator=(Entry&&) = delete;
        Entry& operator=(const Entry&) = delete;
        ~Entry() { if (p) hipFree(p); }
    };

    const float* device_weight(const float* hostW, size_t elems) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = cache_.find(hostW);
        if (it != cache_.end()) {
            ++hits_;
            lru_.erase(std::find(lru_.begin(), lru_.end(), hostW));
            lru_.push_back(hostW);
            return it->second.p;
        }
        ++misses_;
        float* p = nullptr;
        if (hipMalloc(reinterpret_cast<void**>(&p), elems * sizeof(float)) != hipSuccess) return nullptr;
        if (hipMemcpy(p, hostW, elems * sizeof(float),
                      hipMemcpyHostToDevice) != hipSuccess) {
            hipFree(p);
            return nullptr;
        }
        const size_t bytes = elems * sizeof(float);
        Entry e; e.p = p; e.bytes = bytes;
        cache_.emplace(hostW, std::move(e));
        cached_bytes_ += bytes;
        lru_.push_back(hostW);
        while (cached_bytes_ > cap_bytes_ && lru_.size() > 1) {
            const float* victim = lru_.front();
            lru_.erase(lru_.begin());
            auto vit = cache_.find(victim);
            if (vit == cache_.end()) continue;
            cached_bytes_ -= vit->second.bytes;
            cache_.erase(vit); // Entry dtor frees
        }
        return cache_.at(hostW).p;
    }

    bool ensure_scratch(size_t elems_x, size_t elems_out) {
        if (elems_x > capX_) {
            float* p = nullptr;
            if (hipMalloc(reinterpret_cast<void**>(&p), elems_x * sizeof(float)) != hipSuccess) return false;
            if (dX_) hipFree(dX_);
            dX_ = p; capX_ = elems_x;
        }
        if (elems_out > capOut_) {
            float* p = nullptr;
            if (hipMalloc(reinterpret_cast<void**>(&p), elems_out * sizeof(float)) != hipSuccess) return false;
            if (dOut_) hipFree(dOut_);
            dOut_ = p; capOut_ = elems_out;
        }
        return true;
    }

    mutable std::mutex mu_;
    size_t cap_bytes_;
    std::unordered_map<const float*, Entry> cache_;
    std::vector<const float*> lru_;
    size_t cached_bytes_ = 0;
    std::atomic<size_t> hits_ = 0, misses_ = 0;

    float* dX_ = nullptr; size_t capX_ = 0;
    float* dOut_ = nullptr; size_t capOut_ = 0;
};

} // namespace neuralix::runtime

#endif // __HIPCC__