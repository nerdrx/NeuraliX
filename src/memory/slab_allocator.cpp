#include "memory/slab_allocator.hpp"
#include <algorithm>

namespace neuralix::memory {

SlabAllocator::SlabAllocator(void* base, size_t capacity, size_t slot_size, size_t slot_align)
    : base_(static_cast<char*>(base)),
      capacity_(capacity),
      aligned_slot_((slot_size + slot_align - 1) / slot_align * slot_align),
      slot_count_(slot_size == 0 ? 0 : capacity / ((slot_size + slot_align - 1) / slot_align * slot_align)),
      bitmap_(slot_count_, 0) {
    free_list_.reserve(slot_count_);
    // Push in reverse so allocate() hands out low slots first (predictable tests)
    for (uint32_t i = slot_count_; i-- > 0;) {
        free_list_.push_back(i);
    }
}

uint32_t SlabAllocator::allocate() {
    if (free_list_.empty()) {
        stats_.failed_allocations++;
        return kInvalidSlot;
    }
    const uint32_t slot = free_list_.back();
    free_list_.pop_back();
    bitmap_[slot] = 1;
    stats_.alloc_count++;
    stats_.allocated_bytes += aligned_slot_;
    const uint64_t used = static_cast<uint64_t>(slot_count_ - free_list_.size()) * aligned_slot_;
    if (used > stats_.peak_bytes) stats_.peak_bytes = used;
    return slot;
}

bool SlabAllocator::free(uint32_t slot) {
    if (slot >= slot_count_) {
        stats_.invalid_frees++;
        return false;
    }
    if (!bitmap_[slot]) {
        stats_.double_frees++;
        return false;
    }
    bitmap_[slot] = 0;
    free_list_.push_back(slot);
    stats_.free_count++;
    stats_.allocated_bytes -= aligned_slot_;
    return true;
}

bool SlabAllocator::is_allocated(uint32_t slot) const {
    return slot < slot_count_ && bitmap_[slot] != 0;
}

void* SlabAllocator::slot_ptr(uint32_t slot) const {
    if (slot >= slot_count_) return nullptr;
    return base_ + static_cast<size_t>(slot) * aligned_slot_;
}

} // namespace neuralix::memory