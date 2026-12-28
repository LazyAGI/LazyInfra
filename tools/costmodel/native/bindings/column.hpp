#pragma once

#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "bindings/boundary.hpp"
#include "common/dense.hpp"

namespace costmodel {

inline py::buffer_info readonly_buffer(columns::Input span) {
    auto format = span.width == 1 ? "B" : span.width == 2 ? "H" : span.width == 4 ? "I" : "Q";
    return py::buffer_info(const_cast<std::byte*>(span.data), span.width, format, 1,
                           {py::ssize_t(span.size)}, {py::ssize_t(span.width)}, true);
}

struct ReadOnly {
    std::shared_ptr<const void> owner;
    columns::Input span;
    py::buffer_info buffer() const { return readonly_buffer(span); }
};

struct ColumnStats {
    size_t handles = 0;
    size_t borrows = 0;
    size_t bytes_read = 0;
    size_t releases_without_gil = 0;
};

// Pass the span alone to native work. Keep the Column in its caller's scope.
// Use memcpy for scalar loads from bytes, which do not contain typed C++ objects.
class Column {
    std::shared_ptr<ColumnStats> stats_;
    py::object owner_;
    std::vector<std::byte> storage_;
    std::span<const std::byte> bytes_;
    size_t width_ = 0;
    int64_t copy_ns_ = 0;

public:
    static constexpr int version = 1;
    Column(std::shared_ptr<ColumnStats> stats, py::buffer source, int layout,
           py::ssize_t offset, py::ssize_t count);
    Column(const Column&) = delete;
    Column& operator=(const Column&) = delete;
    ~Column();

    std::span<const std::byte> bytes() const { return bytes_; }
    size_t width() const { return width_; }
    size_t copied_bytes() const { return storage_.size(); }
    int64_t copy_ns() const { return copy_ns_; }
    bool borrowed() const { return bool(owner_); }
    py::buffer_info view() const;
};

}  // namespace costmodel
