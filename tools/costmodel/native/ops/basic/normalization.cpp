#include "ops/basic/families.hpp"

namespace costmodel::flow {
namespace {

Int group_width(const InferContext& c) {
    const Int group = c.args.value("group", Int{0});
    return group ? group : c.x().width();
}

struct Normalize final : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.x();
        CM_CHECK(floating(x.dtype), "normalization needs floating point input");
        const auto& name = c.schema.implementation;
        const Int group = group_width(c);
        const Int blocks = divide(x.width(), group);
        auto r = Op::infer(c);
        if (name == "Softmax") return r;
        if (name == "GatedNorm") check_aligned(c, "Gate");

        const bool channel = c.args.value("affine", "") == "channel";
        r.params["W"] = {{channel ? x.width() : group}, "bf16", channel ? x.segments : Shape{}};
        auto shape = x.shape;
        if (group == x.width()) shape.pop_back();
        else shape.back() = blocks;
        const TensorSpec stats{std::move(shape), "fp32"};
        if (name == "LayerNorm") {
            r.params["B"] = {{group}};
            r.aux["mean"] = stats;
        }
        r.aux["rstd"] = stats;
        return r;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        const auto& name = c.op.schema.implementation;
        Phase p{"Backward", {}, accesses(gradients(c.need))};
        if (name == "Softmax") {
            p.reads = {"Y", "dY"};
        } else if (name == "RMSNorm") {
            p.reads = {"X", "rstd", "dY"};
            if (has(c.need, "X")) p.reads.emplace_back("W");
        } else if (name == "LayerNorm") {
            if (c.need == Names{"B"})
                p.reads = {"dY"};
            else if (has(c.need, "X"))
                p.reads = {"X", "W", "mean", "rstd", "dY"};
            else
                p.reads = {"X", "mean", "rstd", "dY"};
        } else {
            p.reads = {"X", "Gate", "W", "rstd", "dY"};
        }
        return {std::move(p)};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        const auto& op = c.op.op;
        if (op.schema.implementation == "GatedNorm") check_aligned(c, "Gate");
        CM_REQUIRE(PartitionError, c.x().whole_groups(c.mesh, group_width(op)),
                   "normalization group spans shards");
        auto r = Op::partition(c);
        if (op.args.value("affine", "") == "channel") {
            auto& layout = r.params.at("W").layout;
            for (const auto& [group, placement] : c.x().layout)
                if (placement == "S-1") layout[group] = placement;
        }
        return r;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        const auto& logical = c.op.op;
        const auto& name = logical.op.schema.implementation;
        const Int elements = c.op.x().size(c.op.mesh);
        const Int rows = divide(elements, group_width(logical.op));
        auto p = c.phase;
        const bool forward = p.name == "Forward";
        if (name == "Softmax") {
            const Int work = checked_mul(forward ? 3 : 4, elements) - rows;
            p.compute = forward ? cuda(work, "fp32", {{"Exp", elements}, {"Compare", elements - rows}})
                                : cuda(work);
        } else if (name == "RMSNorm") {
            p.compute = forward ? cuda(checked_add(checked_mul(4, elements), rows), "fp32", {{"Rsqrt", rows}})
                                : rms_gradient(c, elements);
        } else if (name == "LayerNorm") {
            if (!forward && logical.need == Names{"B"}) {
                p.compute = cuda(std::max<Int>(0, elements - c.local.params.at("B").size(c.op.mesh)));
                return p;
            }
            if (!forward) p.estimate = "fused layer normalization";
            p.compute = cuda(checked_mul(forward ? 7 : 12, elements), "fp32", {{"Rsqrt", forward ? rows : 0}});
        } else {
            if (!forward) p.estimate = "fused gated normalization";
            p.compute = cuda(checked_mul(forward ? 8 : 17, elements), "fp32",
                             {{"Rsqrt", forward ? rows : 0}, {"Exp", elements}});
        }
        return p;
    }

    static Compute rms_gradient(const WorkloadContext& c, Int elements) {
        const auto& need = c.op.op.need;
        const bool dx = has(need, "X");
        Int work = dx ? checked_mul(7, elements) : 0;
        if (has(need, "W")) {
            const Int weights = c.local.params.at("W").size(c.op.mesh);
            const Int dw = checked_mul(dx ? 2 : 3, elements) - weights;
            work = checked_add(work, std::max<Int>(0, dw));
        }
        return cuda(work);
    }
};

}  // namespace

std::shared_ptr<Op> normalization_op(const std::string& name) {
    if (name == "RMSNorm" || name == "LayerNorm" || name == "GatedNorm" || name == "Softmax")
        return std::make_shared<Normalize>();
    return nullptr;
}

}  // namespace costmodel::flow
