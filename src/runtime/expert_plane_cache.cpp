#include "runtime/expert_plane_cache.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "kernels/quant/dequant_cpu.hpp"
#include "runtime/thread_pool.hpp"

namespace neuralix::runtime {

const float* ExpertPlaneCache::get(const gguf::GGUFFile& file,
                                   const std::string& name, int expert,
                                   size_t& rows, size_t& cols) const {
    const std::string key = name + "#" + std::to_string(expert);
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto pit = planes_.find(key);
        if (pit != planes_.end()) {
            ++hits_;
            lru_.erase(std::find(lru_.begin(), lru_.end(), key));
            lru_.push_back(key);
            rows = pit->second.rows;
            cols = 1;
            return pit->second.data.data();
        }
        ++misses_;
    }

    const gguf::TensorInfo* info = file.find_tensor(name);
    if (!info) {
        throw std::runtime_error("expert_plane_cache: unknown tensor " + name);
    }
    if (info->dimensions.size() != 3) {
        throw std::runtime_error("expert_plane_cache: needs 3-D stack, got rank " +
                                 std::to_string(info->dimensions.size()) + " for " + name);
    }
    const size_t d0 = info->dimensions[0];
    const size_t d1 = info->dimensions[1];
    const size_t d2 = info->dimensions[2];
    if (expert < 0 || static_cast<size_t>(expert) >= d2) {
        throw std::runtime_error("expert_plane_cache: expert " + std::to_string(expert) +
                                 " out of range [0," + std::to_string(d2) + ") for " + name);
    }

    const auto span = file.get_tensor_data(*info);
    if (span.size_bytes() < info->size_bytes) {
        throw std::runtime_error("expert_plane_cache: mmap span too small for " + name);
    }

    Plane p;
    p.rows = d0 * d1;
    p.data.resize(p.rows);

    // Fast path: strided block-level decode (bit-exact, no FP32 stack).
    const int type_id = static_cast<int>(info->type);
    if (!kernels::dequant_expert_plane(type_id, span.data(), d0, d1, d2,
                                       expert, p.data.data())) {
        // Fallback: full dequant into thread-local scratch + strided copy.
        thread_local std::vector<float> scratch;
        const size_t n = info->num_elements();
        scratch.resize(n);
        if (!kernels::dequant_row(type_id, span.data(), scratch.data(), n)) {
            throw std::runtime_error("expert_plane_cache: dequant failed for " + name);
        }
        const size_t plane_stride = d1 * d2;
        for (size_t i = 0; i < d0; ++i) {
            const float* src = scratch.data() + i * plane_stride + static_cast<size_t>(expert);
            float* dst = p.data.data() + i * d1;
            for (size_t f = 0; f < d1; ++f) dst[f] = src[f * d2];
        }
    }

    const size_t bytes = p.data.size() * sizeof(float);
    {
        std::lock_guard<std::mutex> lk(mu_);
        lru_.push_back(key);
        planes_[key] = std::move(p);
        bytes_ += bytes;
        // LRU-evict until under cap.
        while (bytes_ > cap_bytes_ && !lru_.empty()) {
            const std::string victim = lru_.front();
            lru_.erase(lru_.begin());
            auto vit = planes_.find(victim);
            if (vit == planes_.end()) continue;
            bytes_ -= vit->second.data.size() * sizeof(float);
            planes_.erase(vit);
        }
    }

    auto cit = planes_.find(key);
    rows = cit->second.rows;
    cols = 1;
    return cit->second.data.data();
}

// M5.9 P0-a4: grouped multi-expert fetch (see header for the contract).
std::vector<const float*> ExpertPlaneCache::get_planes(
        const gguf::GGUFFile& file, const std::string& name,
        const std::vector<int>& experts) const {
    std::vector<const float*> out(experts.size(), nullptr);
    if (experts.empty()) return out;

    // Phase 1: classify hits vs misses under the lock.
    std::vector<int> missing; // indices into experts[]
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t j = 0; j < experts.size(); ++j) {
            const std::string key = name + "#" + std::to_string(experts[j]);
            auto pit = planes_.find(key);
            if (pit != planes_.end()) {
                ++hits_;
                lru_.erase(std::find(lru_.begin(), lru_.end(), key));
                lru_.push_back(key);
                out[j] = pit->second.data.data();
            } else {
                missing.push_back((int)j);
            }
        }
    }
    if (missing.empty()) return out;
    ++misses_;

    const gguf::TensorInfo* info = file.find_tensor(name);
    if (!info) {
        throw std::runtime_error("expert_plane_cache: unknown tensor " + name);
    }
    if (info->dimensions.size() != 3) {
        throw std::runtime_error("expert_plane_cache: needs 3-D stack, got rank " +
                                 std::to_string(info->dimensions.size()) + " for " + name);
    }
    const size_t d0 = info->dimensions[0];
    const size_t d1 = info->dimensions[1];
    const size_t d2 = info->dimensions[2];
    const size_t plane_elems = d0 * d1;

    const auto span = file.get_tensor_data(*info);
    if (span.size_bytes() < info->size_bytes) {
        throw std::runtime_error("expert_plane_cache: mmap span too small for " + name);
    }

    // Allocate the missing planes; grouped kernel fills them in ONE pass.
    std::vector<std::vector<float>> bufs(missing.size());
    std::vector<int> miss_experts(missing.size());
    std::vector<float*> out_ptrs(missing.size());
    for (size_t m = 0; m < missing.size(); ++m) {
        const int e = experts[missing[m]];
        if (e < 0 || (size_t)e >= d2) {
            throw std::runtime_error("expert_plane_cache: expert " + std::to_string(e) +
                                     " out of range [0," + std::to_string(d2) + ") for " + name);
        }
        miss_experts[m] = e;
        bufs[m].assign(plane_elems, 0.0f);
        out_ptrs[m] = bufs[m].data();
    }

    const int type_id = static_cast<int>(info->type);
    const uint64_t blocks = (uint64_t)plane_elems;
    bool grouped = false;
    if ((type_id == 23 || type_id == 12) && d2 == 256) {
        // Parallel grouped decode: disjoint block ranges -> disjoint cells.
        // Chunk = blocks/(pool*4) rounded to 4096 (amortizes the per-chunk
        // pool handshake); static split => deterministic contents.
        const uint32_t T = pool().size();
        uint64_t chunk = (blocks + T * 4 - 1) / (T * 4);
        chunk = ((chunk + 4095) / 4096) * 4096;
        if (chunk == 0) chunk = 4096;
        pool().parallel_for(0, blocks, chunk, [&](uint64_t b, uint64_t e) {
            kernels::dequant_expert_planes_range(type_id, span.data(), b, e, d2,
                                                 miss_experts.data(), (int)miss_experts.size(),
                                                 out_ptrs.data());
        });
        grouped = true;
    }
    if (!grouped) {
        // Fallback for quant types the plane kernels don't cover (this model
        // MIXES types across blocks — blk.24.ffn_down_exps is NOT IQ4_XS/Q4_K
        // and threw here once): mirror ExpertPlaneCache::get's fallback —
        // full dequant into thread-local scratch ONCE, then strided copy
        // per missing expert. Slow but correct; never cached as a stack.
        thread_local std::vector<float> scratch;
        const size_t n = info->num_elements();
        scratch.resize(n);
        if (!kernels::dequant_row(type_id, span.data(), scratch.data(), n)) {
            throw std::runtime_error("expert_plane_cache: dequant failed for " + name);
        }
        const size_t plane_stride = d1 * d2;
        for (size_t m = 0; m < missing.size(); ++m) {
            const int ex = miss_experts[m];
            float* dst = out_ptrs[m];
            for (size_t i = 0; i < d0; ++i) {
                const float* src = scratch.data() + i * plane_stride + static_cast<size_t>(ex);
                for (size_t f = 0; f < d1; ++f) dst[i * d1 + f] = src[f * d2];
            }
        }
    }

    // Phase 2: insert everything under the lock, then harvest pointers.
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t m = 0; m < missing.size(); ++m) {
            const std::string key = name + "#" + std::to_string(miss_experts[m]);
            Plane p;
            p.rows = plane_elems;
            p.data = std::move(bufs[m]);
            lru_.push_back(key);
            planes_[key] = std::move(p);
            bytes_ += plane_elems * sizeof(float);
        }
        while (bytes_ > cap_bytes_ && !lru_.empty()) {
            const std::string victim = lru_.front();
            lru_.erase(lru_.begin());
            auto vit = planes_.find(victim);
            if (vit == planes_.end()) continue;
            bytes_ -= vit->second.data.size() * sizeof(float);
            planes_.erase(vit);
        }
        for (size_t j = 0; j < experts.size(); ++j) {
            if (out[j]) continue; // hit already
            const std::string key = name + "#" + std::to_string(experts[j]);
            out[j] = planes_.at(key).data.data();
        }
    }
    return out;
}

} // namespace neuralix::runtime