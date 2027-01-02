#pragma once

#include <cstdint>

#include <boost/multiprecision/cpp_int.hpp>

namespace costmodel {

using Index = std::uint64_t;
using Bytes = std::uint64_t;
using Exact = boost::multiprecision::cpp_rational;
using TimeNs = Exact;

}  // namespace costmodel
