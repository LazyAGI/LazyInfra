#include "common/host_blocks.hpp"

#include <sys/mman.h>
#include <unistd.h>
#include <new>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#elif defined(__linux__)
#include <malloc.h>
#endif

namespace {

using namespace costmodel;
using namespace costmodel::host_blocks;

Bytes upper(size_t n) {
#if defined(__APPLE__)
    auto bound = malloc_good_size(n);
    if (bound < n) throw HostLimit();
    return bound;
#else
    // Allow allocator padding including mmap page rounding for large requests.
    auto extra = n >= 64 * 1024 ? 64 * 1024 : 64;
    return host_bytes(1, n, extra);
#endif
}

Bytes actual(void* address, size_t fallback) {
#if defined(__APPLE__)
    return malloc_size(address);
#elif defined(__linux__)
    return malloc_usable_size(address);
#else
    return fallback;
#endif
}

void* raw(size_t n, size_t alignment) {
    void* p = nullptr;
    if (alignment <= alignof(std::max_align_t)) p = std::malloc(n);
    else if (posix_memalign(&p, alignment, n) != 0) p = nullptr;
    if (!p) throw std::bad_alloc();
    return p;
}

struct AllocationLayout {
    bool map;
    size_t size, header;
    Bytes bound;
};

AllocationLayout allocation_layout(size_t n, size_t alignment) {
    // For large allocations a system malloc cache can return a much larger block
    // than malloc_good_size(n). Map exact page runs so the bound is known up front.
    static const size_t page = size_t(sysconf(_SC_PAGESIZE));
    const bool map = n >= 64 * 1024 || alignment > alignof(std::max_align_t);
    auto size = n;
    if (map) {
        auto padding = alignment > page ? alignment - page : 0;
        size = host_bytes(1, n, host_bytes(1, padding, page - 1)) / page * page;
    }
    const size_t header = map ? sizeof(Mapping) : sizeof(Block);
    return {map, size, header, host_bytes(1, map ? size : upper(n), upper(header))};
}

void* allocate(size_t n, size_t alignment = alignof(std::max_align_t)) {
    if (!n) n = 1;
    auto* scope = BudgetScope::current();
    if (!scope) return raw(n, alignment);
    auto [map, size, header, bound] = allocation_layout(n, alignment);
    auto piece = scope->ledger.split(scope->ticket, bound);
    void* mapping = nullptr;
    void* data;
    if (map) {
        mapping = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (mapping == MAP_FAILED) throw std::bad_alloc();
        auto base = reinterpret_cast<uintptr_t>(mapping);
        data = reinterpret_cast<void*>((base + alignment - 1) & ~(alignment - 1));
    } else {
        data = raw(n, alignment);
    }
    void* metadata = nullptr;
    try {
        metadata = raw(header, alignof(Mapping));
        auto occupied = host_bytes(1, map ? size : actual(data, n), actual(metadata, header));
        auto storage = scope->ledger.commit(std::move(piece), occupied);
        auto& slot = bucket(data);
        std::lock_guard guard(slot.lock);
        if (mapping) {
            auto* block = ::new (metadata) Mapping{{{}, data, std::move(storage)}, mapping, size};
            slot.mappings.insert(*block);
        } else {
            auto* block = ::new (metadata) Block{{}, data, std::move(storage)};
            slot.blocks.insert(*block);
        }
        scope->record(occupied);
    } catch (...) {
        std::free(metadata);
        if (mapping) munmap(mapping, size);
        else std::free(data);
        throw;
    }
    return data;
}

void release(void* data) noexcept {
    if (!data) return;
    auto& slot = bucket(data);
    Block* block = nullptr;
    Mapping* mapping = nullptr;
    {
        std::lock_guard guard(slot.lock);
        block = Bucket::remove(slot.blocks, data);
        if (!block) mapping = static_cast<Mapping*>(Bucket::remove(slot.mappings, data));
    }
    if (mapping) {
        munmap(mapping->mapping, mapping->mapped);
        mapping->~Mapping();
        std::free(mapping);
        return;
    }
    std::free(data);
    if (block) {
        block->~Block();
        std::free(block);
    }
}

} // namespace

costmodel::Bytes costmodel::host_allocation_bound(Bytes bytes) {
    return bytes ? allocation_layout(bytes, alignof(std::max_align_t)).bound : 0;
}

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, size_t(a)); }
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release(p); }
