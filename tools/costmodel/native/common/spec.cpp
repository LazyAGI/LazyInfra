#include "common/spec.hpp"
#include <limits>
#include <numeric>

namespace costmodel::flow {

Int divide(Int n, Int p, std::source_location where) {
    if (p <= 0 || n < 0 || n % p)
        fail<PartitionError>(where, "n % p == 0", "cannot evenly partition ", n, " by ", p);
    return n / p;
}

Int checked_add(Int a, Int b) {
    CM_REQUIRE(ShapeError, a >= 0 && b >= 0 && a <= std::numeric_limits<Int>::max() - b,
               "invalid or overflowing sum");
    return a + b;
}

Int checked_mul(Int a, Int b) {
    CM_REQUIRE(ShapeError, a >= 0 && b >= 0 && (!b || a <= std::numeric_limits<Int>::max() / b),
               "invalid or overflowing tensor extent");
    return a * b;
}

Int prod(const Shape& dims) {
    return std::accumulate(dims.begin(), dims.end(), Int{1}, checked_mul);
}

Shape strides(const Shape& dims) {
    Shape result(dims.size());
    Int step = 1;
    for (size_t i = dims.size(); i-- > 0;) {
        result[i] = step;
        step = checked_mul(step, dims[i]);
    }
    return result;
}

Int bits(const std::string& t) {
    if (t == "bf16" || t == "fp16") return 16;
    if (t == "fp32" || t == "i32") return 32;
    if (t == "i64") return 64;
    if (t == "bool" || t == "int8" || t == "fp8") return 8;
    if (t == "fp4") return 4;
    CM_THROW(ShapeError, "bad dtype ", t);
}

bool floating(const std::string& t) {
    return t == "bf16" || t == "fp16" || t == "fp32" || t == "fp8" || t == "fp4";
}

Int nbytes(Int elements, const std::string& dtype) {
    const auto nbits = bits(dtype);
    CM_CHECK(elements >= 0, "negative element count");
    return nbits == 4 ? elements / 2 + elements % 2 : checked_mul(elements, nbits / 8);
}

void TensorSpec::check() const {
    bits(dtype);
    prod(shape);
    if (!segments.empty()) {
        Int remaining = width();
        for (Int n : segments) {
            CM_REQUIRE(ShapeError, n > 0 && n <= remaining, "bad segment widths");
            remaining -= n;
        }
        CM_REQUIRE(ShapeError, !remaining, "incomplete feature segments");
    }
}

TensorSpec TensorSpec::with_shape(Shape dims, std::string type) const {
    TensorSpec result{std::move(dims), type.empty() ? dtype : std::move(type)};
    if (!segments.empty() && result.shape.size() == shape.size() && result.width() == width())
        result.segments = segments;
    result.check();
    return result;
}

TensorSpec TensorSpec::width(Int n, std::string type) const {
    CM_REQUIRE(ShapeError, !shape.empty(), "missing feature axis");
    Shape dims = shape;
    dims.back() = n;
    TensorSpec result{std::move(dims), type.empty() ? dtype : std::move(type)};
    result.check();
    return result;
}

} // namespace costmodel::flow
