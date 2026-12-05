#include "memory/expert_cache.hpp"
#include <algorithm>

namespace neuralix::memory {

ExpertCache::ExpertCache(SlabAllocator& pool, Config config)
    : pool_(pool), config_(config) {
    entries_.reserve(config.capacity_slots * 2);
}

ExpertCache::ExpertCache(SlabAllocator& pool)
    : pool_(pool), config_() {
    entries_.reserve(config_.capacity_slots * 2);
}

void ExpertCache::advance_clock(uint64_t ticks) {
    clock_ += ticks;
}

uint32_t ExpertCache::acquire(uint32_t layer, uint32_t expert) {
    std::lock_guard<std::mutex> lock(mutex_);
    advance_clock();
    
    const uint64_t key = make_key(layer, expert);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        // Hit: bump frequency + recency
        it->second.refcount++;
        it->second.accesses++;
        it->second.last_access = clock_;
        telemetry_.hits++;
        return it->second.slot;
    }
    
    telemetry_.misses++;
    
    // Enforce cache capacity: evict coldest entries until under limit.
    // (Evicted slab slots are recycled by the allocation below.)
    while (entries_.size() >= config_.capacity_slots) {
        if (!evict_victim()) break;
    }
    
    // Miss: need a free slot
    uint32_t slot = pool_.allocate();
    if (slot == SlabAllocator::kInvalidSlot) {
        // Pool exhausted — evict one more cached entry to recycle its slot
        if (evict_victim()) {
            slot = pool_.allocate();
        }
        if (slot == SlabAllocator::kInvalidSlot) {
            return SlabAllocator::kInvalidSlot;
        }
    }
    
    entries_.emplace(key, Entry{slot, 1, clock_, 1});
    return slot;
}

void ExpertCache::touch(uint32_t layer, uint32_t expert) {
    std::lock_guard<std::mutex> lock(mutex_);
    advance_clock();
    auto it = entries_.find(make_key(layer, expert));
    if (it != entries_.end()) {
        it->second.accesses++;
        it->second.last_access = clock_;
    }
}

bool ExpertCache::release(uint32_t layer, uint32_t expert) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(make_key(layer, expert));
    if (it == entries_.end()) return false;
    
    if (it->second.refcount > 0) it->second.refcount--;
    if (it->second.refcount == 0) {
        pool_.free(it->second.slot);
        entries_.erase(it);
    }
    return true;
}

uint32_t ExpertCache::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t n = static_cast<uint32_t>(entries_.size());
    for (auto& [k, e] : entries_) {
        if (e.slot != SlabAllocator::kInvalidSlot) {
            pool_.free(e.slot);
        }
    }
    entries_.clear();
    return n;
}

bool ExpertCache::resident(uint32_t layer, uint32_t expert) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.count(make_key(layer, expert)) != 0;
}

uint32_t ExpertCache::resident_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<uint32_t>(entries_.size());
}

bool ExpertCache::evict_victim() {
    if (entries_.empty()) return false;
    
    // Lowest score wins eviction. Score = accesses * weight - (age * penalty).
    // Ties broken by older last_access first.
    auto score_of = [this](const auto& it) -> uint64_t {
        const Entry& e = it->second;
        const uint64_t age = clock_ - e.last_access;
        // saturating: score never goes below 0
        const uint64_t freq_score = e.accesses * config_.freq_weight;
        const uint64_t age_score = age * config_.age_penalty;
        return freq_score > age_score ? freq_score - age_score : 0;
    };
    
    auto victim = entries_.begin();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        const uint64_t s = score_of(it);
        const uint64_t vs = score_of(victim);
        if (s < vs || (s == vs && it->second.last_access < victim->second.last_access)) {
            victim = it;
        }
    }
    
    if (victim->second.slot != SlabAllocator::kInvalidSlot) {
        pool_.free(victim->second.slot);
    }
    entries_.erase(victim);
    telemetry_.evictions++;
    telemetry_.evictions_under_pressure++;
    return true;
}

} // namespace neuralix::memory