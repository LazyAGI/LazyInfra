#pragma once

#include "common/budget.hpp"

#include <array>
#include <boost/intrusive/set.hpp>
#include <cstdlib>
#include <type_traits>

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

template<class T> void release_record(T* block) noexcept {
    std::destroy_at(block);
    std::free(block);
}

inline std::atomic<Index> recovered_records{0};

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

    // A foreign library can free a buffer without entering our delete hook.
    // A fresh allocation at that address proves the previous lifetime ended.
    // Retire only the old accounting record, never the newly owned storage.
    template<class T> void install(T& block) noexcept {
        constexpr bool mapped = std::is_same_v<T, Mapping>;
        auto& index = mapped ? mappings : blocks;
        auto& other = mapped ? blocks : mappings;
        Block* old;
        bool old_mapping;
        {
            std::lock_guard guard(lock);
            auto [position, inserted] = index.insert(block);
            if (inserted) {
                if (other.empty()) return;
                old = remove(other, block.data);
                if (!old) return;
                old_mapping = !mapped;
            } else {
                old = &*position;
                index.replace_node(position, block);
                old_mapping = mapped;
            }
        }
        if (old_mapping) release_record(static_cast<Mapping*>(old));
        else release_record(old);
        ++recovered_records;
    }
};

inline Bucket& bucket(void* address) {
    // operator delete also runs from static objects constructed before the first
    // tracked allocation. Their destructors still need the table and its locks.
    using Table = std::array<Bucket, 16384>;
    alignas(Table) static unsigned char storage[sizeof(Table)];
    static Table& table = *::new (storage) Table{};
    // Keep neighboring small allocations in the same tree so a run of inserts
    // or erases reuses the search path. Region size is independent of VM pages.
    constexpr size_t region_bytes = 16 * 1024;
    const auto region = reinterpret_cast<uintptr_t>(address) / region_bytes;
    return table[(region ^ (region / table.size())) % table.size()];
}

// The caller owns the allocation for the duration of this lookup.
inline bool tracked(void* data) {
    auto& slot = bucket(data);
    std::lock_guard guard(slot.lock);
    return slot.blocks.find(data) != slot.blocks.end() || slot.mappings.find(data) != slot.mappings.end();
}

} // namespace costmodel::host_blocks
