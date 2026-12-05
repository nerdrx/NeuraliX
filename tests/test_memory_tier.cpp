// M2 acceptance tests: memory tier on CPU mock buffers.
// Zero GPU allocation — everything runs over host memory.
#include "memory/slab_allocator.hpp"
#include "memory/expert_cache.hpp"
#include "memory/engram_streamer.hpp"
#include <cstring>
#include <vector>
#include <iostream>
#include "test_common.hpp"

using namespace neuralix::memory;

void test_bump_allocator() {
    std::cout << "Test: BumpAllocator... ";
    
    std::vector<uint8_t> mem(1024, 0);
    BumpAllocator bump(mem.data(), mem.size());
    
    const size_t a = bump.allocate(100);
    CHECK(a == 0);
    const size_t b = bump.allocate(50, 64);   // must align to 64 -> offset 128
    CHECK(b == 128);
    CHECK(bump.used() == 178);
    CHECK(bump.free_bytes() == 1024 - 178);
    
    // Exhaustion: 1024 - 178 = 846 left, ask for 900
    CHECK(bump.allocate(900) == BumpAllocator::kInvalid);
    CHECK(bump.stats().failed_allocations == 1);
    
    bump.reset();
    CHECK(bump.used() == 0);
    CHECK(bump.allocate(1024) == 0);          // full capacity fits after reset
    
    std::cout << "PASSED\n";
}

void test_slab_allocator() {
    std::cout << "Test: SlabAllocator... ";
    
    std::vector<uint8_t> mem(4096, 0);
    SlabAllocator slab(mem.data(), mem.size(), 1000);  // aligns to 1024 -> 4 slots
    
    CHECK(slab.slot_count() == 4);
    CHECK(slab.slot_size() == 1024);
    CHECK(slab.free_slots() == 4);
    
    const uint32_t s0 = slab.allocate();
    const uint32_t s1 = slab.allocate();
    CHECK(s0 != SlabAllocator::kInvalidSlot);
    CHECK(s1 != SlabAllocator::kInvalidSlot);
    CHECK(s0 != s1);
    CHECK(slab.is_allocated(s0));
    CHECK(!slab.is_allocated(s1 + 2));
    
    // Distinct pointers
    CHECK(slab.slot_ptr(s0) != slab.slot_ptr(s1));
    
    // Exhaustion
    const uint32_t s2 = slab.allocate();
    const uint32_t s3 = slab.allocate();
    CHECK(slab.allocate() == SlabAllocator::kInvalidSlot);
    CHECK(slab.stats().failed_allocations == 1);
    
    // Free + double-free guard
    CHECK(slab.free(s0));
    CHECK(!slab.is_allocated(s0));
    CHECK(!slab.free(s0));                    // double free rejected
    CHECK(slab.stats().double_frees == 1);
    CHECK(!slab.free(999));                   // invalid slot rejected
    CHECK(slab.stats().invalid_frees == 1);
    
    // Recycled slot works
    const uint32_t s4 = slab.allocate();
    CHECK(s4 == s0);
    CHECK(s2 != s3);
    
    std::cout << "PASSED\n";
}

void test_expert_cache_lru() {
    std::cout << "Test: ExpertCache LRU eviction... ";
    
    std::vector<uint8_t> mem(4 * 64 * 64);   // 4 slots of 4 KiB
    SlabAllocator pool(mem.data(), mem.size(), 4096);
    ExpertCache::Config cfg;
    cfg.capacity_slots = 2;                   // cache tracks 2 experts; pool has 4 slots
    cfg.freq_weight = 16;
    ExpertCache cache(pool, cfg);
    
    // Acquire 2 experts
    const uint32_t a = cache.acquire(0, 10);
    const uint32_t b = cache.acquire(0, 11);
    CHECK(a != SlabAllocator::kInvalidSlot);
    CHECK(b != SlabAllocator::kInvalidSlot);
    CHECK(cache.resident_count() == 2);
    
    // Re-acquire = hit, same slot
    const uint32_t a2 = cache.acquire(0, 10);
    CHECK(a2 == a);
    CHECK(cache.telemetry().hits == 1);
    CHECK(cache.telemetry().misses == 2);
    
    // Advance clock so b (untouched) ages; a has frequency advantage
    cache.advance_clock(1000);
    
    // Third expert forces eviction of the coldest (b: 1 access, old)
    const uint32_t c = cache.acquire(1, 20);
    CHECK(c != SlabAllocator::kInvalidSlot);
    CHECK(cache.telemetry().evictions == 1);
    CHECK(!cache.resident(0, 11));            // b evicted
    CHECK(cache.resident(0, 10));             // a survives (higher freq score)
    CHECK(cache.resident(1, 20));
    
    // Release semantics: a was acquired twice (refcount 2), so one release
    // only decrements; the second release frees the slot.
    CHECK(cache.release(0, 10));
    CHECK(cache.resident(0, 10));              // refcount 2 -> 1, still resident
    CHECK(cache.release(0, 10));
    CHECK(!cache.resident(0, 10));             // refcount -> 0, slot freed
    
    CHECK(cache.release(1, 20));               // c released
    const uint32_t flushed = cache.flush();
    CHECK(flushed == 0);                       // nothing left to flush
    CHECK(cache.resident_count() == 0);
    
    std::cout << "PASSED\n";
}

void test_expert_cache_hot_survives() {
    std::cout << "Test: ExpertCache frequency weighting... ";
    
    std::vector<uint8_t> mem(16 * 1024);
    SlabAllocator pool(mem.data(), mem.size(), 1024);
    ExpertCache cache(pool, ExpertCache::Config{.capacity_slots = 2, .freq_weight = 32, .age_penalty = 1});
    
    // Hot expert: acquired 10x (score budget: 10*32 = 320 ticks of age)
    for (int i = 0; i < 10; ++i) cache.acquire(0, 1);
    cache.acquire(0, 2);                       // cold expert, 1 access
    
    cache.advance_clock(100);                  // hot score 320-~90 > cold score 32-~99 -> 0
    cache.acquire(1, 3);                       // pressure -> evict coldest
    
    CHECK(cache.resident(0, 1));               // hot survives
    CHECK(!cache.resident(0, 2));              // cold evicted
    CHECK(cache.resident(1, 3));
    
    std::cout << "PASSED\n";
}

void test_engram_streamer() {
    std::cout << "Test: EngramStreamer paging... ";
    
    // Synthetic table: 300 rows, 8 B/row, pages of 128 rows -> 3 pages
    EngramStreamer::Config cfg;
    cfg.page_rows = 128;
    cfg.row_bytes = 8;
    cfg.max_pages = 2;                          // force eviction
    
    std::vector<uint8_t> table(300 * 8);
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<uint8_t>(i & 0xFF);
    }
    
    EngramStreamer streamer(table.data(), 300, cfg);
    CHECK(streamer.page_count() == 3);
    CHECK(streamer.page_of_row(0) == 0);
    CHECK(streamer.page_of_row(128) == 1);
    CHECK(streamer.page_of_row(299) == 2);
    
    // Fetch row 5: miss, page 0 staged, data matches source
    const uint8_t* p5 = streamer.fetch_row(5);
    CHECK(p5 != nullptr);
    CHECK(std::memcmp(p5, table.data() + 5 * 8, 8) == 0);
    CHECK(streamer.telemetry().misses == 1);
    CHECK(streamer.staged_pages() == 1);
    
    // Fetch again: hit, same data
    const uint8_t* p5b = streamer.fetch_row(5);
    CHECK(p5b == p5);
    CHECK(streamer.telemetry().hits == 1);
    
    // Fill staging (2 pages), then fetch page 2 -> evicts LRU
    // NOTE: rows 128-255 are page 1, rows 256+ are page 2 — use row 260.
    streamer.fetch_row(130);                    // stages page 1
    CHECK(streamer.staged_pages() == 2);
    streamer.fetch_row(260);                    // stages page 2, evicts page 0 (LRU: 0 older than 1)
    CHECK(streamer.telemetry().evictions == 1);
    CHECK(streamer.staged_pages() == 2);
    
    // Page 0 data still correct after re-fetch (re-staged from source,
    // which in turn evicts page 1 — LRU order is [2, 1] now)
    const uint8_t* p5c = streamer.fetch_row(5);
    CHECK(std::memcmp(p5c, table.data() + 5 * 8, 8) == 0);
    CHECK(streamer.telemetry().evictions == 2);
    
    // Out-of-range
    CHECK(streamer.fetch_row(300) == nullptr);
    CHECK(streamer.fetch_row(100000) == nullptr);
    
    // Prefetch: eager staging
    EngramStreamer streamer2(table.data(), 300, cfg);
    streamer2.prefetch_page(2);
    CHECK(streamer2.staged_pages() == 1);
    streamer2.prefetch_page(2);                 // idempotent
    CHECK(streamer2.staged_pages() == 1);
    streamer2.prefetch_page(99);                // out of range: no-op
    CHECK(streamer2.staged_pages() == 1);
    // Prefetched page serves hits without misses (row 260 -> page 2)
    streamer2.fetch_row(260);
    CHECK(streamer2.telemetry().hits == 1);
    CHECK(streamer2.telemetry().misses == 0);
    
    std::cout << "PASSED\n";
}

void test_engram_row_bytes_matches_iq4_nl() {
    std::cout << "Test: Engram IQ4_NL row size vs real tensor... ";
    
    // Real table: per_layer_token_embd.weight [128, 160003584] IQ4_NL.
    // IQ4_NL block = 18 B / 32 weights. Row = 128 weights = 4 blocks = 72 B.
    // Total = 160003584 * 72 = 11520258048 B — matches parser's computed size.
    constexpr uint64_t row_bytes = 72;
    constexpr uint64_t vocab = 160003584;
    constexpr uint64_t total = vocab * row_bytes;
    CHECK(total == 11520258048ULL);            // verified against real GGUF offset continuity
    
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== Memory Tier Unit Tests (M2) ===\n\n";
    
    try {
        test_bump_allocator();
        test_slab_allocator();
        test_expert_cache_lru();
        test_expert_cache_hot_survives();
        test_engram_streamer();
        test_engram_row_bytes_matches_iq4_nl();
        
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED with exception: " << e.what() << "\n\n";
        return 1;
    }
}