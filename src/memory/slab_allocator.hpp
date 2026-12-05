#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace neuralix::memory {

// Statistics tracked by every allocator (M2: host-memory backings;
// the base pointer may later be a device pointer with no code change here —
// allocators are byte-span agnostic).
struct AllocatorStats {
    uint64_t allocated_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t alloc_count = 0;
    uint64_t free_count = 0;
    uint64_t failed_allocations = 0;
    uint64_t double_frees = 0;
    uint64_t invalid_frees = 0;
};

// Bump allocator for fixed-residency regions (weights that never move).
// Allocation is O(1), free is only via reset() — by design.
class BumpAllocator {
public:
    static constexpr size_t kInvalid = static_cast<size_t>(-1);
    
    BumpAllocator(void* base, size_t capacity)
        : base_(static_cast<char*>(base)), capacity_(capacity), used_(0) {}
    
    // Returns byte offset of the allocation, or kInvalid if insufficient space.
    size_t allocate(size_t bytes, size_t alignment = 64) {
        if (alignment == 0) alignment = 1;
        size_t aligned_used = (used_ + alignment - 1) / alignment * alignment;
        if (aligned_used + bytes > capacity_) {
            stats_.failed_allocations++;
            return kInvalid;
        }
        used_ = aligned_used + bytes;
        stats_.alloc_count++;
        stats_.allocated_bytes += bytes;
        if (used_ > stats_.peak_bytes) stats_.peak_bytes = used_;
        return aligned_used;
    }
    
    void reset() {
        used_ = 0;
        stats_.allocated_bytes = 0;
        // peak/counts intentionally preserved for telemetry
    }
    
    [[nodiscard]] char* data() const { return base_; }
    [[nodiscard]] size_t capacity() const { return capacity_; }
    [[nodiscard]] size_t used() const { return used_; }
    [[nodiscard]] size_t free_bytes() const { return capacity_ - used_; }
    [[nodiscard]] const AllocatorStats& stats() const { return stats_; }
    
private:
    char* base_;
    size_t capacity_;
    size_t used_;
    AllocatorStats stats_;
};

// Fixed-slot slab allocator for the dynamic expert pool.
// Every slot has the same size (one expert's weight slice); O(1) allocate/free
// via a free-list stack and an occupancy bitmap.
class SlabAllocator {
public:
    static constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;
    
    // slot_size is rounded up internally to slot_align.
    SlabAllocator(void* base, size_t capacity, size_t slot_size, size_t slot_align = 64);
    
    // Returns a slot index, or kInvalidSlot when the pool is exhausted.
    uint32_t allocate();
    
    // Frees a slot. Returns false on double-free / invalid slot (no corruption).
    bool free(uint32_t slot);
    
    [[nodiscard]] bool is_allocated(uint32_t slot) const;
    [[nodiscard]] void* slot_ptr(uint32_t slot) const;
    [[nodiscard]] uint32_t slot_count() const { return slot_count_; }
    [[nodiscard]] size_t slot_size() const { return aligned_slot_; }
    [[nodiscard]] uint32_t free_slots() const { return free_list_.size(); }
    [[nodiscard]] const AllocatorStats& stats() const { return stats_; }
    
private:
    char* base_;
    size_t capacity_;
    size_t aligned_slot_;
    uint32_t slot_count_;
    std::vector<uint32_t> free_list_;   // stack of available slot indices
    std::vector<uint8_t> bitmap_;       // 1 byte per slot: allocated or not
    AllocatorStats stats_;
};

} // namespace neuralix::memory