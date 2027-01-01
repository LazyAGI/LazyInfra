#pragma once

#include "common/budget.hpp"
#include "common/check.hpp"

#include <algorithm>
#include <initializer_list>
#include <string>
#include <string_view>

namespace costmodel {

// A libc++ append can release an extension-owned buffer outside our allocation
// hooks. Keep the allocation and release paired by sizing the final string once.
inline std::string join_text(std::initializer_list<std::string_view> parts) {
    size_t size = 0;
    for (auto part : parts) size = host_bytes(1, part.size(), size);
    std::string text(size, '\0');
    size_t offset = 0;
    for (auto part : parts) offset += part.copy(text.data() + offset, part.size());
    return text;
}

// For incremental output, grow in this module and swap only after copying.
// A failed allocation leaves both the old contents and its lease intact.
inline void append_text(std::string& text, std::string_view part) {
    if (part.size() <= text.capacity() - text.size()) {
        text.append(part);
        return;
    }
    CM_CHECK(part.size() <= text.max_size() - text.size(), "text size overflow");
    const auto size = text.size() + part.size();
    const auto growth = text.capacity() <= text.max_size() / 2 ? text.capacity() * 2 : text.max_size();
    std::string larger(std::max(size, growth), '\0');
    text.copy(larger.data(), text.size());
    part.copy(larger.data() + text.size(), part.size());
    larger.resize(size);
    text.swap(larger);
}

} // namespace costmodel
