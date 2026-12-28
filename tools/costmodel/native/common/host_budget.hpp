#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unistd.h>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <malloc/malloc.h>
#elif defined(__linux__)
#include <cstdio>
#include <malloc.h>
#else
#include <sys/resource.h>
#endif

namespace costmodel::columns {

using Id = uint64_t;
constexpr Id NO_ID = UINT64_MAX;

inline Id add(Id a, Id b) {
    if (a > NO_ID - b) throw std::overflow_error("column sum");
    return a + b;
}

inline Id product(Id count, Id width) {
    if (width && count > NO_ID / width) throw std::overflow_error("column bytes");
    return count * width;
}

inline unsigned width_for(Id maximum, bool sentinel = false) {
    if (sentinel) maximum = add(maximum, 1);
    if (maximum <= UINT8_MAX) return 1;
    if (maximum <= UINT16_MAX) return 2;
    if (maximum <= UINT32_MAX) return 4;
    return 8;
}

inline Id resident_bytes() {
#ifdef __APPLE__
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
        return info.resident_size;
#elif defined(__linux__)
    if (auto file = std::fopen("/proc/self/statm", "r")) {
        unsigned long pages;
        bool ok = std::fscanf(file, "%*u%lu", &pages) == 1;
        std::fclose(file);
        long page = sysconf(_SC_PAGESIZE);
        if (ok && page > 0) return product(pages, page);
    }
#else
    rusage info{};
    if (getrusage(RUSAGE_SELF, &info) == 0) return product(info.ru_maxrss, 1024);
#endif
    throw std::runtime_error("cannot measure resident memory");
}

struct MemoryLimit : std::bad_alloc {
    const char* point;
    Id required, limit;
    MemoryLimit(const char* point, Id required, Id limit)
        : point(point), required(required), limit(limit) {}
    const char* what() const noexcept override { return point; }
};

// One process ledger, including stores read from other threads. Never call into
// Python while holding the gate. Short native allocations keep the gate through
// first touch. Longer phases leave a promise and release the gate immediately.
struct Budget {
    Id limit = NO_ID;
    Id pending = 0;
    Id reserve = 0;
    Id peak = 0;
    Id allocated = 0;

    void check(const char* point, Id growth = 0, bool exact = false);
    std::unique_lock<std::recursive_mutex> allocate(const char* point, Id growth);
};

class Promise;
struct Sample {
    Id rss = 0, promised = 0, missing = 0;
};

struct Host {
    std::recursive_mutex gate;
    std::set<const Promise*> promises;
    std::set<std::shared_ptr<const void>*> caches;
    std::map<uintptr_t, Id> windows;
    Id mapped = 0;
    Id evictions = 0;

    // File-cache residency (mincore) is not process residency. Query the
    // current process's mappings. Charge unknown pages on query failure.
    Id missing() const {
        if (windows.empty()) return 0;
        const long page_size = sysconf(_SC_PAGESIZE);
        if (page_size <= 0) return mapped;
        const Id page = page_size;
        Id touched = 0;
#ifdef __linux__
        std::unique_ptr<FILE, decltype(&fclose)> file(std::fopen("/proc/self/pagemap", "rb"), fclose);
        if (!file) return mapped;
#endif
        for (auto [start, size] : windows) {
            auto address = start;
            while (size >= page) {
                Id n = std::min<Id>(256, size / page);
#ifdef __APPLE__
                int flags[256];
                mach_vm_size_t count = n;
                if (mach_vm_page_range_query(mach_task_self(), address, n * page,
                        reinterpret_cast<mach_vm_address_t>(flags), &count) == KERN_SUCCESS) {
                    for (Id i = 0; i < std::min<Id>(n, count); ++i)
                        if (flags[i] & VM_PAGE_QUERY_PAGE_PRESENT) touched += page;
                }
#elif defined(__linux__)
                uint64_t flags[256];
                if (!std::fseek(file.get(), address / page * sizeof(uint64_t), SEEK_SET)) {
                    auto count = std::fread(flags, sizeof(uint64_t), n, file.get());
                    for (Id i = 0; i < count; ++i)
                        if (flags[i] >> 63) touched += page;
                }
#endif
                size -= n * page;
                address += n * page;
            }
        }
        return mapped - touched;
    }

    Id demand(Budget& options, Id growth, bool exact, Sample* sample = nullptr) const;
};

inline Host& host() {
    static Host value;
    return value;
}

class Promise {
    Budget options_;
    Id bytes_;
    std::thread::id owner_;
    bool closing_ = false;
public:
    Promise(const char* point, Id amount, Budget options)
        : options_(options), bytes_(amount) {
        std::lock_guard lock(host().gate);
        options_.check(point, amount);
        host().promises.insert(this);
    }
    Promise(const Promise&) = delete;
    ~Promise() {
        std::lock_guard lock(host().gate);
        host().promises.erase(this);
    }
    void close() {
        std::lock_guard lock(host().gate);
        // A controller may revoke a lease while its worker is still running.
        if (owner_ == std::thread::id{}) host().promises.erase(this);
        else closing_ = true;
    }
    void enter() {
        std::lock_guard lock(host().gate);
        if (!host().promises.contains(this)) throw std::logic_error("closed reservation");
        if (owner_ != std::thread::id{}) throw std::logic_error("reservation already in use");
        owner_ = std::this_thread::get_id();
    }
    void leave() {
        std::lock_guard lock(host().gate);
        if (owner_ != std::this_thread::get_id()) throw std::logic_error("reservation owner");
        owner_ = {};
        if (closing_) host().promises.erase(this);
    }
    void shrink(Id bytes) {
        std::lock_guard lock(host().gate);
        if (owner_ != std::thread::id{} && owner_ != std::this_thread::get_id())
            throw std::logic_error("reservation owner");
        bytes_ = std::min(bytes_, bytes);
    }
    friend struct Host;
};

inline Id Host::demand(Budget& options, Id growth, bool exact, Sample* sample) const {
    Id outstanding = 0;
    for (auto* promise : promises) {
        // The launching thread spends its own forecast incrementally. Other
        // threads must leave room for its still outstanding phase.
        if (promise->owner_ != std::this_thread::get_id())
            outstanding = add(outstanding, promise->bytes_);
        auto& b = promise->options_;
        options.limit = std::min(options.limit, b.limit);
        // A copied ContextVar describes the same external process commitment.
        options.pending = std::max(options.pending, b.pending);
        options.reserve = std::max(options.reserve, b.reserve);
    }
    Id future = add(outstanding, add(options.pending, add(options.reserve, growth)));
    Id rss = resident_bytes();
    Id total = add(rss, future);
    // Away from the ceiling even a complete refault cannot change admission.
    Id absent = 0;
    if (exact || total >= options.limit || mapped >= options.limit - total)
        absent = missing();
    if (sample) *sample = Sample{rss, outstanding, absent};
    return add(total, absent);
}

inline void Budget::check(const char* point, Id growth, bool exact) {
    auto& state = host();
    std::lock_guard lock(state.gate);
    if (limit == NO_ID && state.promises.empty()) return;
    Budget options = *this;
    Id total = state.demand(options, growth, exact);
    if (total >= options.limit && !state.caches.empty()) {
        for (auto* cache : state.caches) {
            if (*cache && cache->use_count() == 1) {
                cache->reset();
                ++state.evictions;
            }
        }
        total = state.demand(options, growth, true);
    }
    peak = std::max(peak, total);
    if (total >= options.limit) throw MemoryLimit(point, total, options.limit);
}

inline std::unique_lock<std::recursive_mutex> Budget::allocate(const char* point, Id growth) {
    std::unique_lock lock(host().gate);
    check(point, growth);
    return lock;
}

}  // namespace costmodel::columns
