#include "runtime/gguf_weight_provider.hpp"
#include "kernels/quant/dequant_cpu.hpp"
#include "runtime/thread_pool.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace neuralix::runtime {

std::unique_ptr<GGUFWeightProvider> GGUFWeightProvider::open(const std::string& path,
                                                             size_t max_cache_bytes) {
    // parse_file mmaps the whole file and parses header + tensor infos.
    auto res = gguf::GGUFParser::parse_file(std::filesystem::path(path));
    if (!res) {
        throw std::runtime_error("GGUFWeightProvider: parse failed: " + res.error().message);
    }

    auto prov = std::unique_ptr<GGUFWeightProvider>(new GGUFWeightProvider());
    prov->file_ = std::move(res.value());
    prov->cache_capacity_ = max_cache_bytes;

    // CRITICAL: reserve cache buckets so that inserting new tensors during a
    // forward pass never rehashes. unordered_map keeps element ADDRESSES stable
    // across rehash, but the executor holds raw float* pointers obtained from
    // earlier get_tensor calls while later inserts happen in the same loop —
    // any reallocation of the bucket array would invalidate those pointers and
    // read garbage (observed: 1e30 explosions at the first MoE block).
    prov->cache_.reserve(prov->file_.tensors.size() * 2 + 16);

    // Build name -> TensorInfo index.
    for (const auto& t : prov->file_.tensors) {
        prov->index_.emplace(t.name, &t);
    }
    return prov;
}

GGUFWeightProvider::~GGUFWeightProvider() {
    if (file_.data_ptr) {
        gguf::GGUFParser::munmap(file_.data_ptr, file_.data_size);
        file_.data_ptr = nullptr;
    }
}

std::vector<float> GGUFWeightProvider::dequantize(const gguf::TensorInfo& info) const {
    if (info.dimensions.empty()) {
        throw std::runtime_error("dequantize: tensor " + info.name + " has no dims");
    }

    const size_t n = info.num_elements();
    const auto span = file_.get_tensor_data(info);
    if (span.size_bytes() < info.size_bytes) {
        throw std::runtime_error("dequantize: mmap span too small for " + info.name);
    }

    // Shape contract:
    //   1-D: [1, len]
    //   2-D: native [dim0, dim1] (executor indexes w[i * dim1 + o])
    //   3-D expert tensors are TRANSPOSED into the layout the executor expects:
    //     gate/up [n_embd, ffn, E]  -> [n_embd*ffn, E]  (elem(i,f,e) at (i*ffn+f)*E+e)
    //     down    [ffn, n_embd, E]  -> [ffn*n_embd, E] (elem(f,o,e) at (f*n_embd+o)*E+e)
    //   i.e. the last (expert) dim becomes the FASTEST index — exactly what
    //   run_moe_ffn's ((i*ffn)+f)*E+e indexing assumes.
    size_t rows = 1, cols = 1;
    bool transpose_experts = false;
    if (info.dimensions.size() == 1) {
        cols = info.dimensions[0];
    } else if (info.dimensions.size() == 2) {
        rows = info.dimensions[0];
        cols = info.dimensions[1];
    } else if (info.dimensions.size() == 3) {
        transpose_experts = true;
        rows = info.dimensions[0] * info.dimensions[1];
        cols = info.dimensions[2];
    } else {
        throw std::runtime_error("dequantize: unsupported rank " +
                                 std::to_string(info.dimensions.size()) + " for " + info.name);
    }
    if (rows * cols != n) {
        throw std::runtime_error("dequantize: shape/dims mismatch for " + info.name);
    }

    std::vector<float> out(n);
    const int type_id = static_cast<int>(info.type);
    // M6.5: parallel block-range dequant (bitwise-identical to sequential —
    // disjoint block writes). Falls back for unsupported types.
    bool ok = false;
    if (type_id == 0) {
        ok = kernels::dequant_row_parallel(type_id, span.data(), out.data(), n);
    } else {
        ok = kernels::dequant_row_parallel(type_id, span.data(), out.data(), n) &&
             kernels::dequant_row(type_id, span.data(), out.data(), n);
    }
    if (!ok) {
        throw std::runtime_error("dequantize: dequant_row failed for " + info.name +
                                 " (type=" + gguf::type_to_string(info.type) + ")");
    }

    if (transpose_experts) {
        // Native 3-D row-major: elem(i,f,e) at (i*ffn + f)*E + e ... wait, that's
        // ALREADY the executor layout. Native [d0, d1, d2] row-major indexes as
        // ((i*d1)+f)*d2+e. The executor wants ((i*ffn)+f)*E+e — identical!
        // So for gate/up NO transpose is needed. For down [ffn, n_embd, E]:
        // native ((f*n_embd)+o)*E+e — also identical to executor's (f*n_embd+o)*E+e.
        // Conclusion: 3-D tensors pass through unchanged. Mark rows/cols accordingly.
        rows = info.dimensions[0] * info.dimensions[1];
        cols = info.dimensions[2];
    }
    return out;
}

void GGUFWeightProvider::touch(const std::string& name) const {
    ++tick_;
    auto it = std::find(lru_order_.begin(), lru_order_.end(), name);
    if (it != lru_order_.end()) {
        lru_order_.erase(it);
    }
    lru_order_.push_back(name);
    auto cit = cache_.find(name);
    if (cit != cache_.end()) cit->second.lru_tick = tick_;
}

void GGUFWeightProvider::evict_if_needed() const {
    while (cache_bytes_ > cache_capacity_ && !lru_order_.empty()) {
        const std::string victim = lru_order_.front();
        lru_order_.erase(lru_order_.begin());
        auto cit = cache_.find(victim);
        if (cit != cache_.end()) {
            cache_bytes_ -= cit->second.data.size() * sizeof(float);
            cache_.erase(cit);
        }
    }
}

const float* GGUFWeightProvider::get_tensor(const std::string& name,
                                            size_t& rows, size_t& cols) const {
    const float* data = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Cache hit?
        auto it = cache_.find(name);
        if (it != cache_.end()) {
            ++cache_hits_;
            touch(name);
            rows = it->second.rows;
            cols = it->second.cols;
            return it->second.data.data();
        }

        // Miss: dequantize from the mmap (under the lock — correctness over
        // throughput; steady state is hits, and dequant is CPU-bound anyway
        // so lock contention is not the bottleneck).
        ++cache_misses_;
        auto iit = index_.find(name);
        if (iit == index_.end()) {
            throw std::runtime_error("GGUFWeightProvider: tensor not found: " + name);
        }

        auto d = dequantize(*iit->second);

        // Shape: recompute the same [rows, cols] the dequantizer used.
        const gguf::TensorInfo& info = *iit->second;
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
            throw std::runtime_error("get_tensor: unsupported rank for " + name);
        }

        const size_t bytes = d.size() * sizeof(float);
        CacheEntry entry{name, std::move(d), rows, cols, ++tick_};
        cache_.emplace(name, std::move(entry));
        cache_bytes_ += bytes;
        lru_order_.push_back(name);
        evict_if_needed();

        auto cit = cache_.find(name);
        data = cit->second.data.data();
    }
    return data;
}

// M5.9 P0-a: expert planes via the shared strided-decode plane cache.
// Keeps the 1 GB FP32 expert stacks out of the full-tensor LRU entirely —
// the bench path (GGUFWeightProvider) and the serving path
// (QuantDequantCache) now share ONE plane implementation.
const float* GGUFWeightProvider::get_expert_plane(const std::string& name,
                                                  int expert, size_t& rows,
                                                  size_t& cols) const {
    return plane_cache_.get(file_, name, expert, rows, cols);
}

} // namespace neuralix::runtime