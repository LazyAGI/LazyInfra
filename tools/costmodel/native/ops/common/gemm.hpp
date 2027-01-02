#pragma once

#include "ops/op.hpp"

namespace costmodel::flow {

Shape segments(const Json& args);
void check_projection(const InferContext&, const LogicalResult&);
void check_projection_gradients(const BackwardResult&);
void partition_contraction(const PartitionContext&, PartitionResult&, const std::string& group);
Int gemm(const LocalTensorSpec& x, const LocalTensorSpec& y, const Mesh&);
Compute projection(const WorkloadContext&, Int ops);

}  // namespace costmodel::flow
