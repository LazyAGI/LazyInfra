#pragma once

#include "ops/backbone/rules.hpp"

namespace costmodel::flow::backbone {

inline PartitionResult partition_stream(const PartitionContext& c) {
    CM_REQUIRE(PartitionError, !c.x().shards(-1), "stream mixing needs complete features");
    for (const auto& [key, input] : c.inputs)
        CM_REQUIRE(PartitionError, input.layout == c.x().layout, "stream layout mismatch at ", key);
    return Op{}.partition(c);
}

struct ExpandHC : UnaryGradient {
    LogicalResult infer(const InferContext& c) const override {
        return output(c.x().width(checked_mul(c.x().width(), c.args.at("streams"))));
    }

    PartitionResult partition(const PartitionContext& c) const override {
        return c.op.op.args.at("streams") == 1 ? Op::partition(c) : partition_stream(c);
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        if (c.phase.name == "Forward") return c.phase;
        return profile(c, cuda(c.local.outputs.at("Y").size(c.op.mesh) - c.op.x().size(c.op.mesh)));
    }
};

struct InitialMix : Op {
    LogicalResult infer(const InferContext& c) const override {
        return output(c.x().width(c.args.at("streams"), "fp32"));
    }
};

struct HCMixes : Op {
    LogicalResult infer(const InferContext& c) const override {
        Int h = c.args.at("streams");
        Int n = checked_mul(h, checked_add(h, 2));
        auto coeff = c.x().width(h, "fp32");
        LogicalResult result;
        result.outputs = {{"Pre", coeff}, {"Post", coeff}, {"Matrix", coeff.width(checked_mul(h, h))}};
        result.params["W"] = {{c.x().width(), n}, "fp32"};
        result.params["Base"] = {{n}, "fp32"};
        result.params["Scale"] = {{3}, "fp32"};
        return result;
    }

    PartitionResult partition(const PartitionContext& c) const override { return partition_stream(c); }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int h = c.local.outputs.at("Pre").logical.width();
        Int weights = prod(c.local.params.at("W").logical.shape);
        Int steps = c.logical_op().args.at("iterations");
        Int n = rows(c.op.x().local(c.op.mesh));
        Int per_row = checked_add(checked_mul(2, weights), prod({4, h, h, steps}));
        return fused(c, cuda(checked_mul(n, per_row)));
    }
};

struct WeightedPair : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.x();
        const auto& weight = c.inputs.at(c.schema.inputs.at(1));
        if (c.inputs.contains("Pre")) {
            CM_CHECK(same_prefix(x, weight), "HC mixing layout");
            return output(x.width(divide(x.width(), weight.width())));
        }
        Int h = c.args.at("streams");
        if (c.schema.implementation == "Inject") {
            CM_CHECK(same_prefix(x, weight) && weight.width() == h, "injection weights");
            return output(x.width(checked_mul(x.width(), h)));
        }
        check_aligned(c, "Weight");
        return output(x.width(divide(x.width(), h)));
    }

    BackwardResult backward(const BackwardContext& c) const override {
        const auto& other = c.op.schema.inputs.at(1);
        Names reads{"dY"};
        if (has(c.need, "X")) reads.push_back(other);
        if (has(c.need, other)) reads.push_back("X");
        return {derivative(c, reads)};
    }

    PartitionResult partition(const PartitionContext& c) const override { return partition_stream(c); }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int x = c.op.x().size(c.op.mesh);
        Int y = c.local.outputs.at("Y").size(c.op.mesh);
        if (c.phase.name == "Forward") {
            return profile(c, cuda(c.logical_op().schema.implementation == "Inject" ? y : checked_mul(2, x)));
        }
        Int work = 0;
        Int pairs = checked_mul(2, std::max(x, y));
        for (const auto& key : c.op.op.need) {
            work = checked_add(work, std::max<Int>(0, pairs - c.op.inputs.at(key).size(c.op.mesh)));
        }
        return profile(c, cuda(work));
    }
};

struct HCPost : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& residual = c.inputs.at("Residual");
        Int h = c.inputs.at("Post").width();
        CM_CHECK(checked_mul(c.x().width(), h) == residual.width() &&
                 c.inputs.at("Matrix").width() == checked_mul(h, h), "HC expansion");
        for (const auto& [key, input] : c.inputs) {
            CM_CHECK(same_prefix(c.x(), input), "HC expansion ", key);
        }
        return output(residual);
    }

    BackwardResult backward(const BackwardContext& c) const override {
        return {derivative(c, {"X", "Residual", "Post", "Matrix", "dY"})};
    }

    PartitionResult partition(const PartitionContext& c) const override { return partition_stream(c); }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int n = c.local.outputs.at("Y").size(c.op.mesh);
        Int h = c.op.inputs.at("Post").logical.width();
        Int products = h + 1;
        if (c.phase.name == "Backward") {
            const auto& need = c.op.op.need;
            products = has(need, "X") + has(need, "Post") +
                       h * (has(need, "Residual") + has(need, "Matrix"));
        }
        return profile(c, cuda(prod({2, n, products})), "fused HC output products");
    }
};

struct HCMean : UnaryGradient {
    LogicalResult infer(const InferContext& c) const override {
        return output(c.x().width(divide(c.x().width(), c.args.at("streams"))));
    }

    PartitionResult partition(const PartitionContext& c) const override {
        return c.op.op.args.at("streams") == 1 ? Op::partition(c) : partition_stream(c);
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        return profile(c, cuda(c.op.x().size(c.op.mesh)));
    }
};

struct SignedRootGate : Op {
    LogicalResult infer(const InferContext& c) const override {
        check_aligned(c, "Key");
        auto result = output(c.x().width(c.args.at("streams")));
        if (c.args.at("norm")) result.params["W"] = {{2, c.x().width()}, "fp32"};
        return result;
    }

    PartitionResult partition(const PartitionContext& c) const override { return partition_stream(c); }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int x = c.op.x().size(c.op.mesh);
        Int y = c.local.outputs.at("Y").size(c.op.mesh);
        Int factor = c.local.params.empty() ? 2 : 10;
        return fused(c, cuda(checked_mul(factor, x), "fp32", {{"Sqrt", y}, {"Exp", y}}));
    }
};

struct MaskImageGate : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& mask = c.inputs.at("Mask");
        CM_CHECK(token_scalar(c.x(), mask) || mask.shape == c.x().shape, "mask shape");
        return output(c.x());
    }

    BackwardResult backward(const BackwardContext& c) const override {
        return {derivative(c, {"dY", "Mask"})};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        CM_REQUIRE(PartitionError, c.x().layout == c.inputs.at("Mask").layout, "mask shape");
        return Op::partition(c);
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        return profile(c, cuda(c.op.x().size(c.op.mesh)));
    }
};

struct BranchLinear : PairedGradient {
    LogicalResult infer(const InferContext& c) const override {
        Int d = divide(c.x().width(), c.args.at("streams"));
        auto result = output(c.x());
        result.params["W"] = {{d, d}};
        return result;
    }

    PartitionResult partition(const PartitionContext& c) const override { return partition_stream(c); }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int d = c.local.params.at("W").logical.width();
        return profile(c, projection(c, prod({2, c.op.x().size(c.op.mesh), d})));
    }
};

struct BranchAdd : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& delta = c.inputs.at("Delta");
        CM_CHECK(same_prefix(c.x(), delta) && c.x().width() == checked_mul(delta.width(), c.args.at("streams")),
                 "branch broadcast");
        return output(c.x());
    }

    BackwardResult backward(const BackwardContext& c) const override {
        return {derivative(c, {"dY"})};
    }

    PartitionResult partition(const PartitionContext& c) const override { return partition_stream(c); }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int n = c.op.x().size(c.op.mesh);
        if (c.phase.name == "Forward") return profile(c, cuda(n));
        if (!has(c.op.op.need, "Delta")) return c.phase;
        return profile(c, cuda(n - c.op.inputs.at("Delta").size(c.op.mesh)));
    }
};

}  // namespace costmodel::flow::backbone
