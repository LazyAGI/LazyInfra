#pragma once

#include "ops/op.hpp"

namespace costmodel::flow {

Shape segments(const Json& args);
void partition_contraction(const PartitionContext&, PartitionResult&, const std::string& group);
Int gemm(const LocalTensorSpec& x, const LocalTensorSpec& y, const Mesh&);

}  // namespace costmodel::flow
