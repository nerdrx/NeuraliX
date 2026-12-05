#pragma once

#include "memory/slab_allocator.hpp"
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace neuralix::memory {

// Expert cache: maps (layer, expert) -> slab slot with frequency-weighted
// LRU eviction. On capacity pressure the victim with the LOWEST score is
// evicted; score = access_count * WEIGHT - age_penalty, so hot experts with
// a recent access survive while cold one-hit-wonders go first.
//
// Thread safety: internal mutex (M2 correctness first). The lock-free
// sharded rewrite is a documented M6 optimization, not a blocker: expert
// traffic is serialized behind the router anyway.
class ExpertCache {
public:
    struct Config {
        uint32_t capacity_slots = 512;     // how many experts resident at once
        uint32_t freq_weight = 16;         // weight of access frequency in score
        uint64_t age_penalty = 1;          // score decays by this per tick
    };
    
    struct Telemetry {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t evictions = 0;
        uint64_t evictions_under_pressure = 0;
        double hit_rate() const {
            const uint64_t total = hits + misses;
            return total ? static_cast<double>(hits) / total : 0.0;
        }
    };
    
    // NOTE: two overloads instead of `Config config = {}` default arg —
    // GCC 16 rejects braced/explicit default args for nested classes with
    // NSDMIs inside the enclosing class definition ("required before the end
    // of its enclosing class"). Verified with a minimal repro.
    ExpertCache(SlabAllocator& pool);
    ExpertCache(SlabAllocator& pool, Config config);
    
    // Acquire an expert slot. Returns slot index (kInvalidSlot if the pool
    // itself is exhausted even after evicting everything evictable).
    // Existing entries get their refcount bumped; new entries start at 1.
    uint32_t acquire(uint32_t layer, uint32_t expert);
    
    // Record use (refreshes recency + frequency for scoring).
    void touch(uint32_t layer, uint32_t expert);
    
    // Release one reference. Slot is freed (returned to slab) at refcount 0.
    bool release(uint32_t layer, uint32_t expert);
    
    // Drop everything (e.g. before VRAM re-partition). Returns slots freed.
    uint32_t flush();
    
    [[nodiscard]] bool resident(uint32_t layer, uint32_t expert) const;
    [[nodiscard]] uint32_t resident_count() const;
    [[nodiscard]] const Telemetry& telemetry() const { return telemetry_; }
    [[nodiscard]] const Config& config() const { return config_; }
    
    // Advance the logical clock (called internally per operation; exposed
    // for deterministic tests).
    void advance_clock(uint64_t ticks = 1);
    [[nodiscard]] uint64_t clock() const { return clock_; }
    
private:
    struct Entry {
        uint32_t slot = SlabAllocator::kInvalidSlot;
        uint32_t refcount = 0;
        uint64_t last_access = 0;   // clock tick
        uint64_t accesses = 0;      // frequency counter
        // score computed on demand: freq * weight - age * penalty
    };
    
    struct KeyHash {
        size_t operator()(uint64_t k) const { return std::hash<uint64_t>{}(k); }
    };
    [[nodiscard]] static uint64_t make_key(uint32_t layer, uint32_t expert) {
        return (static_cast<uint64_t>(layer) << 32) | expert;
    }
    
    // Pick eviction victim: lowest score among non-pinned entries.
    // Caller holds mutex_. Returns false if nothing evictable.
    bool evict_victim();
    
    SlabAllocator& pool_;
    Config config_;
    std::unordered_map<uint64_t, Entry, KeyHash> entries_;
    Telemetry telemetry_;
    uint64_t clock_ = 0;
    mutable std::mutex mutex_;
};

} // namespace neuralix::memory