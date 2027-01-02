#pragma once

#include "ops/common/shape.hpp"
#include "ops/common/gemm.hpp"

namespace costmodel::flow::backbone {

inline Int width(const Shape& shape) {
    CM_CHECK(!shape.empty(), "expected a tensor with a channel dimension");
    return shape.back();
}

inline Int rows(Shape shape) {
    CM_CHECK(!shape.empty(), "expected a tensor with a channel dimension");
    shape.pop_back();
    return prod(shape);
}

inline Int ceil_div(Int n, Int p) {
    CM_CHECK(p > 0, "invalid divisor ", p);
    return n / p + (n % p != 0);
}

inline bool same_tokens(const TensorSpec& x, const TensorSpec& y) {
    auto n = std::min<size_t>(2, x.shape.size());
    return n == std::min<size_t>(2, y.shape.size()) &&
           std::equal(x.shape.begin(), x.shape.begin() + n, y.shape.begin());
}

inline Layout token_layout(const LocalTensorSpec& x) {
    Layout result;
    for (auto& [group, placement] : x.layout)
        if (placement == "S0" || placement == "S1") result.emplace(group, placement);
    return result;
}

inline void check_tokens(const PartitionContext& c, const std::string& port) {
    const auto& other = c.inputs.at(port);
    CM_REQUIRE(PartitionError, token_layout(c.x()) == other.layout, "local token mismatch at ", port);
}

inline bool token_scalar(const TensorSpec& x, const TensorSpec& mask) {
    return same_tokens(x, mask) && (mask.shape.size() == 2 || (mask.shape.size() == 3 && mask.width() == 1));
}

inline LogicalResult output(TensorSpec y) {
    LogicalResult result;
    result.outputs["Y"] = std::move(y);
    return result;
}

inline Phase derivative(const BackwardContext& c, const Names& reads) {
    return {"Backward", accesses(reads), accesses(gradients(c.need))};
}

inline WorkProfile profile(const WorkloadContext& c, Compute compute, const char* backward_estimate = nullptr) {
    auto result = c.phase;
    result.compute = std::move(compute);
    if (result.name != "Forward" && backward_estimate) result.estimate = backward_estimate;
    return result;
}

// The default fused backward replays all operands at twice the forward work.
inline WorkProfile fused(const WorkloadContext& c, Compute compute) {
    if (c.phase.name == "Backward") {
        for (auto& [key, count] : compute) count = checked_mul(count, 2);
    }
    return profile(c, std::move(compute));
}

inline void bind_read(WorkProfile& phase, Access access) {
    for (auto& read : phase.reads) {
        if (read.ref == access.ref) {
            read = std::move(access);
            return;
        }
    }
    CM_THROW(Error, "missing read ", access.ref, " in ", phase.name);
}

struct UnaryGradient : Op {
    BackwardResult backward(const BackwardContext&) const override {
        return {{"Backward", {"dY"}, {"dX"}}};
    }
};

struct PairedGradient : Op {
    BackwardResult backward(const BackwardContext& c) const override {
        BackwardResult result;
        if (has(c.need, "X")) result.push_back({"GradX", {"dY", "W"}, {"dX"}});
        if (has(c.need, "W")) result.push_back({"GradW", {"dY", "X"}, {"dW"}});
        return result;
    }
};

}  // namespace costmodel::flow::backbone
