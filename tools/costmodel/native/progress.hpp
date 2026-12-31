#pragma once

#include "common/types.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <thread>
#include <unistd.h>

namespace costmodel::prediction {

inline Index now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

// Workers append complete records. The independent deadline owner never writes to
// this file or waits for it to be drained.
inline void progress(const char* stage, const char* transition, Index count = 0, bool cache = false,
                     Index hits = 0, Index misses = 0) noexcept {
    static int fd = [] {
        const char* path = std::getenv("COSTMODEL_PROGRESS");
        return path ? open(path, O_WRONLY | O_APPEND | O_CLOEXEC) : -1;
    }();
    if (fd < 0) return;
    char line[320];
    int n = std::snprintf(line, sizeof(line), "%llu\t%d\t%zu\t%s\t%s\t%llu\t%d\t%llu\t%llu\n",
                          static_cast<unsigned long long>(now_ns()), getpid(),
                          std::hash<std::thread::id>{}(std::this_thread::get_id()), stage, transition,
                          static_cast<unsigned long long>(count), int(cache),
                          static_cast<unsigned long long>(hits), static_cast<unsigned long long>(misses));
    if (n > 0 && size_t(n) < sizeof(line)) (void)write(fd, line, size_t(n));
}

} // namespace costmodel::prediction
