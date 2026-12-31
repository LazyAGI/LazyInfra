#pragma once

#include "ops/op.hpp"

namespace costmodel::flow {

struct Elementwise : Op {
    explicit Elementwise(Int factor = 1) : factor(factor) {}
    LogicalResult infer(const InferContext& c) const override {
        CM_CHECK(c.schema.implementation != "GELU" || floating(c.x().dtype),
                 "GELU needs floating point input");
        return Op::infer(c);
    }
    BackwardResult backward(const BackwardContext&) const override;
    WorkProfile workload(const WorkloadContext&) const override;

private:
    const Int factor;
};

}  // namespace costmodel::flow
