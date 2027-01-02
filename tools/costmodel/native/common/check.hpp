#pragma once

#include <source_location>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace costmodel::flow {

struct Error : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
struct ShapeError : Error {
    using Error::Error;
};

struct PartitionError : ShapeError {
    using ShapeError::ShapeError;
};

template <class Exception, class... Parts>
[[noreturn]] void fail(std::source_location where, const char* expression, Parts&&... parts) {
    std::ostringstream out;
    out << where.file_name() << ':' << where.line() << " [" << expression << "] ";
    if constexpr (sizeof...(Parts) > 0) (out << ... << std::forward<Parts>(parts));
    throw Exception(out.str());
}

} // namespace costmodel::flow

#define CM_THROW(type, ...)                                                                                  \
    ::costmodel::flow::fail<type>(std::source_location::current(), #type __VA_OPT__(, ) __VA_ARGS__)
#define CM_REQUIRE(type, cond, ...)                                                                          \
    do {                                                                                                     \
        if (!(cond)) [[unlikely]]                                                                            \
            ::costmodel::flow::fail<type>(std::source_location::current(),                                   \
                                          #cond __VA_OPT__(, ) __VA_ARGS__);                                 \
    } while (false)
#define CM_CHECK(cond, ...) CM_REQUIRE(::costmodel::flow::Error, cond __VA_OPT__(, ) __VA_ARGS__)
#define CM_CHECK_EQ(a, b, ...) CM_CHECK((a) == (b)__VA_OPT__(, ) __VA_ARGS__)
#define CM_CHECK_SHAPE(a, b) CM_REQUIRE(::costmodel::flow::ShapeError, (a) == (b), "shape mismatch")
#define CM_CHECK_DIVISIBLE(n, p) static_cast<void>(::costmodel::flow::divide((n), (p)))
