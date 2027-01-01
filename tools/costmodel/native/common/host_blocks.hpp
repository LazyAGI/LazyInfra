#pragma once

#include "common/budget.hpp"

#include <array>
#include <boost/intrusive/set.hpp>

// Share the block index without forcing static-library clients that supply
// their own allocation operators to link our replacement operators.
namespace costmodel::host_blocks {

namespace bi = boost::intrusive;

// Keep metadata separate. A C++ extension can receive ordinary system allocations
// from the interpreter or another library, so looking behind a pointer is unsafe.
// Intrusive tree links are part of the prepaid block. Lookup and removal stay
// logarithmic within a shard even for FIFO release, without allocating on erase.
struct Block : bi::set_base_hook<bi::link_mode<bi::normal_link>, bi::optimize_size<true>> {
    void* data;
    Lease storage;
};

struct Mapping : Block {
    void* mapping;
    size_t mapped;
};

struct Address {
    using type = void*;
    void* operator()(const Block& block) const noexcept { return block.data; }
};

struct Bucket {
    using Index = bi::set<Block, bi::key_of_value<Address>, bi::constant_time_size<false>>;
    std::mutex lock;
    Index blocks, mappings;

    static Block* remove(Index& index, void* data) noexcept {
        auto found = index.find(data);
        if (found == index.end()) return nullptr;
        auto* block = &*found;
        index.erase(found);
        return block;
    }
};

inline Bucket& bucket(void* address) {
    // operator delete also runs from static objects constructed before the first
    // tracked allocation. Their destructors still need the table and its locks.
    using Table = std::array<Bucket, 16384>;
    alignas(Table) static unsigned char storage[sizeof(Table)];
    static Table& table = *::new (storage) Table{};
    auto mixed = reinterpret_cast<uintptr_t>(address) / alignof(std::max_align_t);
    return table[(mixed ^ (mixed >> 14)) % table.size()];
}

// The caller owns the allocation for the duration of this lookup.
inline bool tracked(void* data) {
    auto& slot = bucket(data);
    std::lock_guard guard(slot.lock);
    return slot.blocks.find(data) != slot.blocks.end() || slot.mappings.find(data) != slot.mappings.end();
}

} // namespace costmodel::host_blocks
