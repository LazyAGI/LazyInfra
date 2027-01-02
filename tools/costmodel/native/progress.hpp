#pragma once

#include "common/budget.hpp"
#if __has_include("common/host_context.hpp")
#include "common/host_context.hpp"
#endif

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/file.h>
#include <thread>
#include <unistd.h>

namespace costmodel::prediction {

inline Index now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

inline thread_local Index progress_item = 0;
struct ProgressItem {
    Index prior;
    explicit ProgressItem(Index item) : prior(std::exchange(progress_item, item)) {}
    ~ProgressItem() { progress_item = prior; }
};

// A destructor or pool worker cannot throw on a failed write. The request owner
// checks this latch before confirming any output from this process.
inline std::atomic<int> progress_error{};
inline std::atomic<Index> progress_sequence{};

inline void progress(const char* stage, const char* transition, Index count = 0, bool cache = false,
                     Index hits = 0, Index misses = 0, Index item = progress_item,
                     Index attempt = 0, Index position = 0) noexcept {
#if __has_include("common/host_context.hpp")
    remember_progress(stage, transition, count);
#endif
    const char* path = std::getenv("COSTMODEL_PROGRESS");
    if (!path || progress_error.load()) return;
    auto* scope = BudgetScope::current();
    auto account = scope && scope->account ? scope->account->id : 0;
    int fd;
    do {
        fd = open(path, O_WRONLY | O_APPEND | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        progress_error.store(errno);
        return;
    }
    // Lock a distinct open description per writer, including sibling threads.
    // Do not release the slot until any short write has been completed.
    while (flock(fd, LOCK_EX) < 0) {
        if (errno == EINTR) continue;
        progress_error.store(errno);
        close(fd);
        return;
    }
    using Wide = unsigned long long;
    char detail[48]{};
    if (attempt) std::snprintf(detail, sizeof(detail), "\t%llu\t%llu", Wide(attempt), Wide(position));
    char line[384];
    int n = std::snprintf(line, sizeof(line), "%llu\t%d\t%zu\t%s\t%s\t%llu\t%d\t%llu\t%llu\t%llu\t%llu\t%llu%s\n",
                          Wide(now_ns()), getpid(), std::hash<std::thread::id>{}(std::this_thread::get_id()),
                          stage, transition, Wide(count), int(cache), Wide(hits), Wide(misses),
                          Wide(++progress_sequence), Wide(account), Wide(item), detail);
    if (n <= 0 || size_t(n) >= sizeof(line)) {
        progress_error.store(EOVERFLOW);
    } else {
        for (int offset = 0; offset < n;) {
            auto bytes = write(fd, line + offset, size_t(n - offset));
            if (bytes < 0 && errno == EINTR) continue;
            if (bytes <= 0) {
                progress_error.store(bytes < 0 ? errno : EIO);
                break;
            }
            offset += int(bytes);
        }
    }
    if (close(fd) < 0) progress_error.store(errno);
}

} // namespace costmodel::prediction
