#pragma once

#include "common/check.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <thread>

namespace costmodel {

inline size_t worker_limit() {
    size_t limit = std::max(1u, std::thread::hardware_concurrency());
    if (auto value = std::getenv("COSTMODEL_WORKERS")) {
        auto end = value + std::char_traits<char>::length(value);
        size_t count = 0;
        auto result = std::from_chars(value, end, count);
        CM_CHECK(result.ec == std::errc{} && result.ptr == end && count, "invalid COSTMODEL_WORKERS");
        limit = std::min(limit, count);
    }
    return limit;
}

} // namespace costmodel
