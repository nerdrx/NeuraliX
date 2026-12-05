#include "memory/engram_streamer.hpp"
#include <cstring>
#include <algorithm>

namespace neuralix::memory {

EngramStreamer::EngramStreamer(const uint8_t* source, uint64_t total_rows, Config config)
    : source_(source), total_rows_(total_rows), config_(config) {
    page_count_ = (total_rows + config.page_rows - 1) / config.page_rows;
    staging_.resize(config.max_pages);
    for (auto& buf : staging_) {
        buf.resize(config.page_rows * config.row_bytes);
    }
}

EngramStreamer::EngramStreamer(const uint8_t* source, uint64_t total_rows)
    : EngramStreamer(source, total_rows, Config{}) {}

size_t EngramStreamer::staged_pages() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return page_to_staging_.size();
}

const uint8_t* EngramStreamer::fetch_row(uint64_t row) {
    if (row >= total_rows_) return nullptr;
    
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t page = page_of_row(row);
    
    auto it = page_to_staging_.find(page);
    if (it != page_to_staging_.end()) {
        // Hit: promote in LRU
        telemetry_.hits++;
        lru_.remove(page);
        lru_.push_front(page);
        const size_t slot = it->second;
        const uint64_t row_in_page = row - page * config_.page_rows;
        return staging_[slot].data() + row_in_page * config_.row_bytes;
    }
    
    // Miss: stage the page
    telemetry_.misses++;
    
    size_t slot;
    if (page_to_staging_.size() < config_.max_pages) {
        // Find any unused staging buffer
        slot = page_to_staging_.size();
    } else {
        // Evict LRU (back of list)
        const uint64_t victim = lru_.back();
        lru_.pop_back();
        slot = page_to_staging_[victim];
        page_to_staging_.erase(victim);
        telemetry_.evictions++;
    }
    
    // Copy page from mmap source
    const uint64_t page_start = page * config_.page_rows;
    const uint64_t rows_here = std::min<uint64_t>(config_.page_rows, total_rows_ - page_start);
    std::memcpy(staging_[slot].data(),
                source_ + page_start * config_.row_bytes,
                rows_here * config_.row_bytes);
    
    page_to_staging_.emplace(page, slot);
    lru_.push_front(page);
    
    const uint64_t row_in_page = row - page * config_.page_rows;
    return staging_[slot].data() + row_in_page * config_.row_bytes;
}

void EngramStreamer::prefetch_page(uint64_t page) {
    if (page >= page_count_) return;
    
    std::lock_guard<std::mutex> lock(mutex_);
    if (page_to_staging_.count(page)) {
        // Already staged: just promote
        lru_.remove(page);
        lru_.push_front(page);
        return;
    }
    
    size_t slot;
    if (page_to_staging_.size() < config_.max_pages) {
        slot = page_to_staging_.size();
    } else {
        const uint64_t victim = lru_.back();
        lru_.pop_back();
        slot = page_to_staging_[victim];
        page_to_staging_.erase(victim);
        telemetry_.evictions++;
    }
    
    const uint64_t page_start = page * config_.page_rows;
    const uint64_t rows_here = std::min<uint64_t>(config_.page_rows, total_rows_ - page_start);
    std::memcpy(staging_[slot].data(),
                source_ + page_start * config_.row_bytes,
                rows_here * config_.row_bytes);
    
    page_to_staging_.emplace(page, slot);
    lru_.push_front(page);
}

} // namespace neuralix::memory