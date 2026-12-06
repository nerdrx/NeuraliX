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
#include "kernels/gpu/hip_moe.hpp"
#include "runtime/graph_executor.hpp"

namespace neuralix::runtime {

// Device-resident weight cache + hip_gemv dispatch.
class HipGemvBackend : public GemvBackend {
public:
    explicit HipGemvBackend(size_t max_cache_bytes = 3ull << 30,
                            size_t moe_cache_bytes = 0)
        : cap_bytes_(max_cache_bytes), moe_cap_bytes_(moe_cache_bytes) {}

    ~HipGemvBackend() override {
        if (dX_) hipFree(dX_);
        if (dOut_) hipFree(dOut_);
        if (dMX_) hipFree(dMX_);
        if (dMH_) hipFree(dMH_);
        if (dMO_) hipFree(dMO_);
        if (dMSel_) hipFree(dMSel_);
        if (dMW_) hipFree(dMW_);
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
    // M6.3 MoE-path stats (separate: silent CPU fallbacks hid real-device
    // OOMs during M6.2 verification — surface every failure).
    size_t moe_hits() const { return moe_hits_.load(); }
    size_t moe_misses() const { return moe_misses_.load(); }
    size_t moe_calls() const { return moe_calls_.load(); }
    size_t moe_failures() const { return moe_fails_.load(); }
    size_t moe_cached_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return moe_cached_bytes_;
    }

    // Drop all device weights (e.g. provider reloaded the model file).
    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        cache_.clear(); // Entry dtors hipFree
        lru_.clear();
        cached_bytes_ = 0;
        hits_ = misses_ = 0;
        moe_cache_.clear(); // QEntry dtors hipFree
        moe_lru_.clear();
        moe_cached_bytes_ = 0;
    }

    // ------------------------------------------------------------------
    // M6.3: fused MoE FFN on the native interleaved-quant stacks.
    // Quant stacks are device-cached in a bounded LRU keyed by the host
    // pointer of the gate stack (each layer's tensors have distinct file
    // offsets, so that pointer identifies the layer triple; up/down are
    // verified and re-uploaded on mismatch).
    // moe_cap_bytes_ == 0 => disabled (false => executor CPU path).
    // ------------------------------------------------------------------
    bool moe_ffn(const MoeFfnInput& in) override {
        if (moe_cap_bytes_ == 0) return false;
        ++moe_calls_;
        if (!in.x || !in.gate_q || !in.up_q || !in.down_q ||
            !in.sel_experts || !in.sel_w || !in.out ||
            in.n_embd <= 0 || in.ffn <= 0 || in.K <= 0) {
            ++moe_fails_;
            return false;
        }
        const size_t gb = (size_t)in.n_embd * in.ffn * 136; // IQ4_XS
        const size_t ub = gb;
        const size_t db = (size_t)in.ffn * in.n_embd * 144; // Q4_K
        const uint8_t *dg = nullptr, *du = nullptr, *dd = nullptr;
        if (!device_stacks(in.gate_q, in.up_q, in.down_q, gb, ub, db,
                           dg, du, dd)) {
            ++moe_fails_;
            return false;
        }
        if (!ensure_moe_scratch((size_t)in.n_embd, (size_t)in.K * in.ffn,
                                (size_t)in.K)) {
            ++moe_fails_;
            return false;
        }
        if (hipMemcpy(dMX_, in.x, (size_t)in.n_embd * sizeof(float),
                      hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dMSel_, in.sel_experts, (size_t)in.K * sizeof(int),
                      hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dMW_, in.sel_w, (size_t)in.K * sizeof(float),
                      hipMemcpyHostToDevice) != hipSuccess) {
            ++moe_fails_;
            return false;
        }
        neuralix::kernels::hip_moe_ffn(dMX_, dg, du, dd, dMSel_, dMW_, dMH_,
                                       dMO_, in.n_embd, in.ffn, in.K);
        if (hipDeviceSynchronize() != hipSuccess) { ++moe_fails_; return false; }
        if (hipMemcpy(in.out, dMO_, (size_t)in.n_embd * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            ++moe_fails_;
            return false;
        }
        return true;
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

    // ------------------------------------------------------------------
    // M6.3: device cache for quantized expert-stack triples.
    // ------------------------------------------------------------------
    struct QEntry {
        uint8_t *g = nullptr, *u = nullptr, *d = nullptr;
        const uint8_t *hg = nullptr, *hu = nullptr, *hd = nullptr; // source host ptrs
        size_t gb = 0, ub = 0, db = 0;
        // Move MUST null the source (same ownership rule as Entry above).
        QEntry() = default;
        QEntry(QEntry&& o) noexcept
            : g(o.g), u(o.u), d(o.d), hg(o.hg), hu(o.hu), hd(o.hd),
              gb(o.gb), ub(o.ub), db(o.db) {
            o.g = o.u = o.d = nullptr;
        }
        QEntry(const QEntry&) = delete;
        QEntry& operator=(QEntry&&) = delete;
        QEntry& operator=(const QEntry&) = delete;
        ~QEntry() {
            if (g) hipFree(g);
            if (u) hipFree(u);
            if (d) hipFree(d);
        }
    };
    using StackKey = const uint8_t*; // gate-stack host pointer identifies the triple

    bool device_stacks(const uint8_t* hg, const uint8_t* hu, const uint8_t* hd,
                       size_t gb, size_t ub, size_t db,
                       const uint8_t*& og, const uint8_t*& ou, const uint8_t*& od) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = moe_cache_.find(hg);
        if (it != moe_cache_.end() && it->second.hu == hu && it->second.hd == hd) {
            ++moe_hits_;
            moe_lru_.erase(std::find(moe_lru_.begin(), moe_lru_.end(), hg));
            moe_lru_.push_back(hg);
            og = it->second.g; ou = it->second.u; od = it->second.d;
            return true;
        }
        if (it != moe_cache_.end()) {
            // Pointer collision with different up/down: re-upload in place.
            moe_cached_bytes_ -= it->second.gb + it->second.ub + it->second.db;
            moe_cache_.erase(it);
            moe_lru_.erase(std::find(moe_lru_.begin(), moe_lru_.end(), hg));
        }
        ++moe_misses_;
        QEntry e;
        auto alloc = [](void** p, size_t n) {
            return hipMalloc(p, n) == hipSuccess;
        };
        if (!alloc(reinterpret_cast<void**>(&e.g), gb) ||
            !alloc(reinterpret_cast<void**>(&e.u), ub) ||
            !alloc(reinterpret_cast<void**>(&e.d), db)) {
            return false; // QEntry dtor frees whatever allocated
        }
        if (hipMemcpy(e.g, hg, gb, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(e.u, hu, ub, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(e.d, hd, db, hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }
        e.hg = hg; e.hu = hu; e.hd = hd;
        e.gb = gb; e.ub = ub; e.db = db;
        moe_cache_.emplace(hg, std::move(e));
        moe_cached_bytes_ += gb + ub + db;
        moe_lru_.push_back(hg);
        while (moe_cached_bytes_ > moe_cap_bytes_ && moe_lru_.size() > 1) {
            const uint8_t* victim = moe_lru_.front();
            if (victim == hg) break; // never evict the entry we just inserted
            moe_lru_.erase(moe_lru_.begin());
            auto vit = moe_cache_.find(victim);
            if (vit == moe_cache_.end()) continue;
            moe_cached_bytes_ -= vit->second.gb + vit->second.ub + vit->second.db;
            moe_cache_.erase(vit); // QEntry dtor frees
        }
        auto& stored = moe_cache_.at(hg);
        og = stored.g; ou = stored.u; od = stored.d;
        return true;
    }

    bool ensure_moe_scratch(size_t n_embd, size_t k_ffn, size_t k) {
        auto grow = [](float*& ptr, size_t& cap, size_t need) {
            if (need <= cap) return true;
            float* p = nullptr;
            if (hipMalloc(reinterpret_cast<void**>(&p), need * sizeof(float))
                != hipSuccess) return false;
            if (ptr) hipFree(ptr);
            ptr = p; cap = need;
            return true;
        };
        auto grow_i = [](int*& ptr, size_t& cap, size_t need) {
            if (need <= cap) return true;
            int* p = nullptr;
            if (hipMalloc(reinterpret_cast<void**>(&p), need * sizeof(int))
                != hipSuccess) return false;
            if (ptr) hipFree(ptr);
            ptr = p; cap = need;
            return true;
        };
        return grow(dMX_, capMX_, n_embd) && grow(dMH_, capMH_, k_ffn) &&
               grow(dMO_, capMO_, n_embd) &&
               grow_i(dMSel_, capMSel_, k) && grow(dMW_, capMW_, k);
    }

    mutable std::mutex mu_;
    size_t cap_bytes_;
    std::unordered_map<const float*, Entry> cache_;
    std::vector<const float*> lru_;
    size_t cached_bytes_ = 0;
    std::atomic<size_t> hits_ = 0, misses_ = 0;

    float* dX_ = nullptr; size_t capX_ = 0;
    float* dOut_ = nullptr; size_t capOut_ = 0;

    // M6.3 MoE state (all device buffers guarded by mu_ only where the LRU
    // is concerned; scratch pointers are single-threaded-use per contract).
    size_t moe_cap_bytes_;
    std::unordered_map<StackKey, QEntry> moe_cache_;
    std::vector<StackKey> moe_lru_;
    size_t moe_cached_bytes_ = 0;
    std::atomic<size_t> moe_hits_ = 0, moe_misses_ = 0,
                        moe_calls_ = 0, moe_fails_ = 0;
    float *dMX_ = nullptr, *dMH_ = nullptr, *dMO_ = nullptr, *dMW_ = nullptr;
    size_t capMX_ = 0, capMH_ = 0, capMO_ = 0, capMW_ = 0;
    int* dMSel_ = nullptr; size_t capMSel_ = 0;
};

} // namespace neuralix::runtime

#endif // __HIPCC__