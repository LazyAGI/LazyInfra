#pragma once

#include <algorithm>
#include <cstddef>
#include <memory_resource>
#include <vector>

#include "common/host_budget.hpp"

#ifdef __APPLE__
#include <sys/mman.h>
#endif

namespace costmodel::columns {

// Darwin malloc may keep even very large freed buffers resident across plans.
// Give large arrays their own lifetime without changing small allocations.
inline bool direct_storage(Id bytes) noexcept {
#ifdef __APPLE__
    return bytes >= 1024 * 1024;
#else
    return false;
#endif
}

inline Id storage_bytes(Id bytes) {
    if (!direct_storage(bytes)) return bytes;
    static const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("cannot measure page size");
    return product(add(bytes, page - 1) / page, page);
}

template<class T>
struct StorageAllocator {
    using value_type = T;

    StorageAllocator() = default;
    template<class U> StorageAllocator(const StorageAllocator<U>&) noexcept {}

    T* allocate(size_t n) {
        static_assert(alignof(T) <= alignof(std::max_align_t));
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
#ifdef __APPLE__
        auto bytes = n * sizeof(T);
        if (direct_storage(bytes)) {
            auto ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (ptr == MAP_FAILED) throw std::bad_alloc();
            return static_cast<T*>(ptr);
        }
#endif
        return std::allocator<T>{}.allocate(n);
    }

    void deallocate(T* ptr, size_t n) noexcept {
#ifdef __APPLE__
        if (direct_storage(n * sizeof(T))) {
            munmap(ptr, n * sizeof(T));
            return;
        }
#endif
        std::allocator<T>{}.deallocate(ptr, n);
    }

    template<class U> bool operator==(const StorageAllocator<U>&) const noexcept { return true; }
};

template<class T>
using Storage = std::vector<T, StorageAllocator<T>>;

// Before the next RSS sample, commit the unused range even on zero-backed pages.
inline void touch_pages(void* data, Id bytes, Id first = 0, bool preserve = false) {
    auto pages = static_cast<volatile std::byte*>(data);
    auto touch = [&](Id i) { pages[i] = preserve ? pages[i] : std::byte{}; };
    for (Id i = first; i < bytes; i += 4096) touch(i);
    if (first < bytes) touch(bytes-1);
}

// Charge the replacement while the old vector is still resident. Preserve
// constructed elements, which may contain nonzero state even before the move.
template<class T>
void make_room(std::vector<T>& items, Budget& budget, const char* point, Id extra = 1) {
    if (extra <= items.capacity() - items.size()) return;
    Id count = std::max(add(items.size(),extra), items.empty() ? Id{8} : add(items.size(),items.size()));
    Id bytes = product(count, sizeof(T));
    auto allocation = budget.allocate(point, bytes);
    std::vector<T> replacement(count);
    touch_pages(replacement.data(), bytes, 0, true);
    std::move(items.begin(), items.end(), replacement.begin());
    replacement.resize(items.size());
    items.swap(replacement);
    budget.allocated = add(budget.allocated, bytes);
}

// Pay for new chunks, not every timer and hash node that reuses a chunk.
class SignalMemory final : public std::pmr::memory_resource {
    Budget& budget_;
    const char* point_;
    // Large pool chunks may outlive a run in the system allocator. A
    // dedicated mapping can satisfy alignments dividing the page size.
    static bool dedicated(size_t bytes, size_t alignment) noexcept {
        if (!columns::direct_storage(bytes)) return false;
        static const long page = sysconf(_SC_PAGESIZE);
        return page > 0 && alignment && page % alignment == 0;
    }

    void* do_allocate(size_t bytes, size_t alignment) override {
        bool mapped = dedicated(bytes, alignment);
        auto guard = budget_.allocate(point_, mapped ? columns::storage_bytes(bytes) : bytes);
        Id charged = add(budget_.allocated, bytes);
        void* data = mapped ? columns::StorageAllocator<std::byte>{}.allocate(bytes)
                            : std::pmr::new_delete_resource()->allocate(bytes, alignment);
        touch_pages(data, bytes);
        budget_.allocated = charged;
        return data;
    }
    void do_deallocate(void* data, size_t bytes, size_t alignment) override {
        if (dedicated(bytes, alignment))
            columns::StorageAllocator<std::byte>{}.deallocate(static_cast<std::byte*>(data), bytes);
        else
            std::pmr::new_delete_resource()->deallocate(data, bytes, alignment);
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
public:
    // Pool the common nodes. Large, transient arrays go upstream directly:
    // caching a whole size class of hash buckets multiplies their footprint.
    static std::pmr::pool_options node_pool() noexcept {
        static const long page = sysconf(_SC_PAGESIZE);
        return {0, page > 0 ? static_cast<size_t>(page) : 4096};
    }

    explicit SignalMemory(Budget& budget, const char* point = "dependencies.sparse")
        : budget_(budget), point_(point) {}
};

// A temporary dictionary never erases a node before sealing. Bucket arrays
// still need individual release, in particular when a rehash grows the table.
class IndexMemory final : public std::pmr::memory_resource {
    SignalMemory upstream_;
    std::vector<std::pmr::vector<std::byte>> pages_;
    std::span<std::byte> tail_;

    static bool small(size_t size, size_t alignment) {
        return size <= 256 && alignment <= alignof(std::max_align_t);
    }

    void* do_allocate(size_t size, size_t alignment) override {
        if (!small(size,alignment)) return upstream_.allocate(size,alignment);
        size = std::max<size_t>(size,1);
        if (tail_.size() < size + alignment - 1) {
            size_t bytes = pages_.empty() ? 4096 : std::min<size_t>(2*pages_.back().size(),1u<<20);
            tail_ = pages_.emplace_back(bytes,&upstream_);
        }
        void* start = tail_.data();
        size_t length = tail_.size();
        if (!std::align(alignment,size,start,length)) throw std::bad_alloc();
        tail_ = {static_cast<std::byte*>(start)+size,length-size};
        return start;
    }

    void do_deallocate(void* ptr, size_t size, size_t alignment) override {
        if (!small(size,alignment)) upstream_.deallocate(ptr,size,alignment);
    }

    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }

public:
    explicit IndexMemory(Budget& budget, const char* point) : upstream_(budget, point) {}
};

}  // namespace costmodel::columns
