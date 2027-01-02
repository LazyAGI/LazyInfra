#pragma once

#include "ops/op.hpp"

namespace costmodel::flow {

inline bool same_prefix(const TensorSpec& x, const TensorSpec& z) {
    return !x.shape.empty() && x.shape.size() == z.shape.size() &&
           std::equal(x.shape.begin(), x.shape.end() - 1, z.shape.begin());
}

inline void check_aligned(const InferContext& c, const std::string& port) {
    const auto& other = c.inputs.at(port);
    CM_CHECK_SHAPE(c.x().shape, other.shape);
    CM_CHECK_EQ(c.x().dtype, other.dtype, "dtype mismatch at ", port);
}

inline void check_aligned(const PartitionContext& c, const std::string& port) {
    const auto& x = c.x();
    const auto& y = c.inputs.at(port);
    CM_REQUIRE(PartitionError,
               x.layout == y.layout && x.padded == y.padded &&
                   (!x.shards(-1) || x.logical.segments == y.logical.segments),
               "layout mismatch at ", port);
}

}  // namespace costmodel::flow
