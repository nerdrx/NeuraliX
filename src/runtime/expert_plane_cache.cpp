#include "runtime/expert_plane_cache.hpp"

#include <algorithm>
#include <stdexcept>

#include "kernels/quant/dequant_cpu.hpp"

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

} // namespace neuralix::runtime