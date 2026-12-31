#pragma once

#include "ops/op.hpp"

namespace costmodel::flow {

struct Elementwise : Op {
    explicit Elementwise(Int factor = 1) : factor(factor) {}
    BackwardResult backward(const BackwardContext&) const override;
    WorkProfile workload(const WorkloadContext&) const override;

private:
    const Int factor;
};

}  // namespace costmodel::flow
