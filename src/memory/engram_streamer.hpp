#pragma once

#include <cstdint>
#include <cstddef>
#include <span>
#include <vector>
#include <list>
#include <unordered_map>
#include <mutex>

namespace neuralix::memory {

// Streams the per_layer_token_embd engram table ([128, 160003584], IQ4_NL,
// 11.26 GiB) through a bounded staging buffer.
//
// The table itself is mmap'd (kernel demand-pages it from NVMe); this class
// adds a *hot-page tier*: frequently looked-up row pages are copied into a
// fixed staging buffer with LRU eviction, so repeated engram hits never touch
// the page-fault path again. Row layout: 128 IQ4_NL weights = 4 blocks of
// 32 = 72 B per row (row_bytes computed from the quant layout, not hardcoded).
class EngramStreamer {
public:
    struct Config {
        size_t page_rows = 65536;          // rows per page
        size_t max_pages = 64;             // staging capacity in pages (64 * 64K * 72B = 288 MiB)
        size_t row_bytes = 72;             // IQ4_NL: 128 weights * 18/32
    };
    
    struct Telemetry {
        uint64_t hits = 0;
        uint64_t misses = 0;               // page loaded into staging
        uint64_t evictions = 0;
        uint64_t direct_reads = 0;         // served straight from mmap (page not staged, staging full path avoided)
        double hit_rate() const {
            const uint64_t total = hits + misses + direct_reads;
            return total ? static_cast<double>(hits) / total : 0.0;
        }
    };
    
    // source: pointer to the tensor's raw IQ4_NL data (from GGUFFile::get_tensor_data)
    EngramStreamer(const uint8_t* source, uint64_t total_rows);
    EngramStreamer(const uint8_t* source, uint64_t total_rows, Config config);
    
    // Get a pointer to `row`'s raw quantized bytes (valid until the next
    // fetch that evicts its page). Stages the page on first access.
    const uint8_t* fetch_row(uint64_t row);
    
    // Eagerly load a page into staging (next-layer prefetch during current
    // layer's compute). No-op if already staged or page out of range.
    void prefetch_page(uint64_t page);
    
    [[nodiscard]] uint64_t page_count() const { return page_count_; }
    [[nodiscard]] uint64_t page_of_row(uint64_t row) const { return row / config_.page_rows; }
    [[nodiscard]] size_t staging_bytes() const { return config_.max_pages * config_.page_rows * config_.row_bytes; }
    [[nodiscard]] const Telemetry& telemetry() const { return telemetry_; }
    [[nodiscard]] size_t staged_pages() const;
    
private:
    const uint8_t* source_;
    uint64_t total_rows_;
    uint64_t page_count_;
    Config config_;
    
    // LRU: front = most recently used
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, size_t> page_to_staging_;  // page -> staging slot index
    std::vector<std::vector<uint8_t>> staging_;             // pre-sized page buffers
    Telemetry telemetry_;
    mutable std::mutex mutex_;
};

} // namespace neuralix::memory