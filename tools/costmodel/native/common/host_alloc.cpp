#include "common/budget.hpp"

#include <array>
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

// Keep metadata separate. A C++ extension can receive ordinary system allocations
// from the interpreter or another library, so looking behind a pointer is unsafe.
struct Block {
    void* data;
    Block* next;
    Lease storage;
    void* mapping;
    size_t mapped;
};

struct Bucket {
    std::mutex lock;
    Block* head = nullptr;
};

Bucket& bucket(void* address) {
    // operator delete also runs from static objects constructed before the first
    // tracked allocation. Their destructors still need the table and its locks.
    using Table = std::array<Bucket, 16384>;
    alignas(Table) static unsigned char storage[sizeof(Table)];
    static Table& table = *::new (storage) Table{};
    auto mixed = reinterpret_cast<uintptr_t>(address) / alignof(std::max_align_t);
    return table[(mixed ^ (mixed >> 14)) % table.size()];
}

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

void* allocate(size_t n, size_t alignment = alignof(std::max_align_t)) {
    if (!n) n = 1;
    auto* scope = BudgetScope::current();
    if (!scope) return raw(n, alignment);
    // For large allocations a system malloc cache can return a much larger block
    // than malloc_good_size(n). Map exact page runs so the bound is known up front.
    static const size_t page = size_t(sysconf(_SC_PAGESIZE));
    const bool map = n >= 64 * 1024 || alignment > alignof(std::max_align_t);
    auto size = n;
    if (map) {
        auto padding = alignment > page ? alignment - page : 0;
        size = host_bytes(1, n, host_bytes(1, padding, page - 1)) / page * page;
    }
    Bytes bound = host_bytes(1, map ? size : upper(n), upper(sizeof(Block)));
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
        metadata = raw(sizeof(Block), alignof(Block));
        auto occupied = host_bytes(1, map ? size : actual(data, n), actual(metadata, sizeof(Block)));
        auto storage = scope->ledger.commit(std::move(piece), occupied);
        auto& slot = bucket(data);
        std::lock_guard guard(slot.lock);
        slot.head = ::new (metadata) Block{data, slot.head, std::move(storage), mapping, size};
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
    {
        std::lock_guard guard(slot.lock);
        for (auto** link = &slot.head; *link; link = &(*link)->next) {
            if ((*link)->data == data) {
                block = *link;
                *link = block->next;
                break;
            }
        }
    }
    if (block && block->mapping) munmap(block->mapping, block->mapped);
    else std::free(data);
    if (block) {
        block->~Block();
        std::free(block);
    }
}

} // namespace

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
