#pragma once

#include "common/types.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <new>
#include <optional>
#include <string>

namespace costmodel {

// Copy the stage while its caller still owns the name. No pointers to a
// request, a plan or a worker may escape with a quota exception.
struct HostProgress {
    char stage[64] = "input";
    Index request = 0, count = 0, batch = 0;
};
inline thread_local HostProgress host_progress;

inline void remember_progress(const char* stage, const char* transition, Index count) noexcept {
    std::snprintf(host_progress.stage, sizeof(host_progress.stage), "%s", stage);
    host_progress.count = count;
    if (!std::strcmp(stage, "request") && !std::strcmp(transition, "start"))
        host_progress.request = count;
}

struct HostLimit : std::bad_alloc {
    char message[768] = "costmodel host memory limit exceeded";
    HostLimit() = default;

    // Construct under the budget lock, before unwinding can release a ticket.
    HostLimit(Bytes limit, Bytes live, Bytes pending, Bytes peak, Bytes requested,
              std::optional<Bytes> shared_limit = {}, Bytes shared_used = 0) noexcept {
        auto available = limit - live - pending;
        if (shared_limit)
            available = shared_used < *shared_limit ? std::min(available, *shared_limit - shared_used) : 0;
        std::snprintf(message, sizeof(message),
                      "costmodel host memory limit exceeded: request=%" PRIu64 " stage=%s count=%" PRIu64
                      " limit=%" PRIu64 " live=%" PRIu64 " pending=%" PRIu64 " requested=%" PRIu64
                      " peak=%" PRIu64 " shared_limit=%" PRIu64 " shared_used=%" PRIu64
                      " available=%" PRIu64,
                      host_progress.request, host_progress.stage, host_progress.count,
                      limit, live, pending, requested, peak, shared_limit.value_or(0), shared_used, available);
    }

    void at_plan(const std::string& plan, Index batch, Index position, Index attempt, Index events) noexcept {
        auto size = std::strlen(message);
        auto length = std::min<size_t>(128, plan.size());
        while (length && length < plan.size() && (plan[length] & 0xc0) == 0x80) --length;
        std::snprintf(message + size, sizeof(message) - size,
                      " batch=%" PRIu64 " position=%" PRIu64 " attempt=%" PRIu64
                      " events=%" PRIu64 " plan=%.*s",
                      batch, position, attempt, events, int(length), plan.c_str());
    }

    const char* what() const noexcept override { return message; }
};

} // namespace costmodel
