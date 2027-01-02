#include "ops/basic/families.hpp"

namespace costmodel::flow {
namespace {

void move_axis(LocalTensorSpec& x, const std::string& from, const std::string& to) {
    for (auto& [group, placement] : x.layout)
        if (placement == from) placement = to;
}

struct Rearrange : Op {
    BackwardResult backward(const BackwardContext& c) const override {
        return {{"Backward", accesses(c.dy), accesses(gradients(c.need))}};
    }
};

struct Slice : Rearrange {
    static LogicalResult views(Ports<TensorSpec> outputs) {
        LogicalResult r;
        for (const auto& [port, spec] : outputs) r.forward.aliases[port] = {"X"};
        r.outputs = std::move(outputs);
        return r;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        if (p.name == "Backward") {
            const auto& logical = c.op.op;
            const auto& name = logical.op.schema.implementation;
            if (name == "LastToken" || name == "WindowTail" || name == "PopToken")
                p.estimate = "scatter to zero-initialized gradient";
            else
                p.estimate = "materialized gradient reassembly, zero fill missing regions";
        } else {
            // Offsets use the dense coordinates of X. The builder composes nested views.
            locate(c, p.aliases, strides(c.op.x().local(c.op.mesh)));
        }
        return p;
    }

    virtual void locate(const WorkloadContext&, Ports<View>&, Shape stride) const = 0;
};

struct Split final : Slice {
    LogicalResult infer(const InferContext& c) const override {
        Int remaining = c.x().width();
        Shape widths;
        if (c.schema.implementation == "Split") {
            const Int left = c.args.at("left");
            widths = {left, remaining - left};
        } else {
            widths = {c.args.at("q"), c.args.at("k"), c.args.at("v")};
        }
        Ports<TensorSpec> outputs;
        for (size_t i = 0; i < widths.size(); ++i) {
            const Int width = widths.at(i);
            CM_CHECK(width > 0 && width <= remaining, "split widths");
            outputs[c.schema.outputs.at(i)] = c.x().width(width);
            remaining -= width;
        }
        CM_CHECK_EQ(remaining, 0, "split widths");
        return views(std::move(outputs));
    }

    PartitionResult partition(const PartitionContext& c) const override {
        if (c.x().shards(-1)) {
            Shape widths;
            for (const auto& [key, spec] : c.op.logical.outputs) widths.push_back(spec.width());
            CM_REQUIRE(PartitionError, widths == c.x().logical.segments,
                       "feature split requires explicitly segmented projection");
        }
        return Op::partition(c);
    }

    void locate(const WorkloadContext& c, Ports<View>& aliases, Shape stride) const override {
        Int offset = 0;
        for (const auto& [key, spec] : c.local.outputs) {
            auto& view = aliases.at(key);
            view.offset = offset;
            view.strides = stride;
            const auto shape = spec.local(c.op.mesh);
            CM_CHECK(!shape.empty(), "split requires a feature dimension");
            offset = checked_add(offset, shape.back());
        }
    }
};

struct SplitAxes final : Slice {
    LogicalResult infer(const InferContext& c) const override {
        const Int head = c.args.at("head");
        auto shape = c.x().shape;
        const Int heads = divide(c.x().width(), head);
        shape.back() = heads;
        shape.push_back(divide(head, 2));
        const auto half = c.x().with_shape(std::move(shape));
        return views({{"Left", half}, {"Right", half}});
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto r = Op::partition(c);
        CM_REQUIRE(PartitionError, c.x().whole_groups(c.mesh, c.op.op.args.at("head")),
                   "SplitAxes needs complete heads");
        for (auto& [key, y] : r.outputs) move_axis(y, "S-1", "S-2");
        return r;
    }

    void locate(const WorkloadContext& c, Ports<View>& aliases, Shape stride) const override {
        const Int half = c.local.outputs.at("Left").logical.width();
        CM_CHECK(!stride.empty(), "SplitAxes requires a feature dimension");
        stride.back() = checked_mul(half, 2);
        stride.push_back(1);
        for (auto& [key, view] : aliases) view.strides = stride;
        aliases.at("Right").offset = half;
    }
};

struct TokenSlice final : Slice {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.x();
        CM_CHECK(x.shape.size() >= 2, "expected batch and token dimensions");
        const Int n = x.shape.at(1);
        auto tokens = [&](Int count) {
            auto shape = x.shape;
            shape.at(1) = count;
            return x.with_shape(std::move(shape));
        };
        if (c.schema.implementation == "Unpack") {
            const auto& prefix = c.inputs.at("Prefix").shape;
            CM_CHECK(prefix.size() >= 2 && x.shape.at(0) == prefix.at(0) && n >= prefix.at(1),
                     "invalid unpack extent");
            return views({{"Left", tokens(prefix.at(1))}, {"Right", tokens(n - prefix.at(1))}});
        }
        if (c.schema.implementation == "PopToken") {
            CM_CHECK(n > 0, "empty token list");
            return views({{"First", tokens(1)}, {"Tail", tokens(n - 1)}});
        }
        CM_CHECK(n > 0, "LastToken needs full nonempty sequence");
        return views({{"Y", tokens(std::min(n, c.args.value("size", Int{1})))}});
    }

    PartitionResult partition(const PartitionContext& c) const override {
        CM_REQUIRE(PartitionError, !c.x().shards(1), "token slice needs complete sequence");
        return Op::partition(c);
    }

    void locate(const WorkloadContext& c, Ports<View>& aliases, Shape stride) const override {
        for (auto& [key, view] : aliases) view.strides = stride;
        const Int step = stride.at(1);
        if (aliases.contains("Right")) {
            aliases.at("Right").offset = checked_mul(c.local.outputs.at("Left").logical.shape.at(1), step);
        } else if (aliases.contains("Tail")) {
            aliases.at("Tail").offset = step;
        } else {
            const Int count = c.local.outputs.at("Y").logical.shape.at(1);
            aliases.at("Y").offset = checked_mul(c.op.x().logical.shape.at(1) - count, step);
        }
    }
};

struct FlattenHeads final : Rearrange {
    LogicalResult infer(const InferContext& c) const override {
        auto shape = c.x().shape;
        Int width = shape.empty() ? 1 : shape.back();
        if (!shape.empty()) shape.pop_back();
        if (c.schema.implementation == "JoinAxes") {
            check_aligned(c, "Z");
            width = checked_mul(c.x().width(), 2);
            CM_CHECK_EQ(width, c.args.at("head"), "head split mismatch");
        }
        if (shape.empty()) shape.push_back(width);
        else shape.back() = checked_mul(shape.back(), width);
        LogicalResult r;
        r.outputs["Y"] = c.x().with_shape(std::move(shape));
        return r;
    }

    PartitionResult partition(const PartitionContext& c) const override {
        if (c.inputs.contains("Z")) check_aligned(c, "Z");
        auto r = Op::partition(c);
        CM_REQUIRE(PartitionError, !c.x().shards(-1), "flatten needs complete head width");
        move_axis(r.outputs.at("Y"), "S-2", "S-1");
        return r;
    }
};

struct Concat : Rearrange {
    LogicalResult infer(const InferContext& c) const override {
        Int width = 0;
        for (const auto& [key, spec] : c.inputs) {
            CM_CHECK(same_prefix(c.x(), spec) && c.x().dtype == spec.dtype, "concat type/layout mismatch");
            width = checked_add(width, spec.width());
        }
        LogicalResult r;
        r.outputs["Y"] = c.x().width(width);
        return r;
    }

    PartitionResult partition(const PartitionContext& c) const override {
        const bool pack = c.op.op.schema.implementation == "Pack";
        CM_REQUIRE(PartitionError, !c.x().shards(pack ? 1 : -1), "concatenation axis must be complete");
        for (const auto& [key, spec] : c.inputs) check_aligned(c, key);
        return Op::partition(c);
    }
};

struct Pack final : Concat {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.x();
        const auto& z = c.inputs.at("Z");
        CM_CHECK(x.shape.size() >= 2 && z.shape.size() >= 2, "Pack requires compatible tokens");
        auto shape = x.shape;
        shape.at(1) = z.shape.at(1);
        CM_CHECK_EQ(shape, z.shape, "Pack requires compatible tokens");
        const bool low_bits = (x.dtype == "fp8" && z.dtype == "fp4") || (x.dtype == "fp4" && z.dtype == "fp8");
        CM_CHECK(x.dtype == z.dtype || low_bits, "Pack dtype mismatch");
        shape.at(1) = checked_add(x.shape.at(1), z.shape.at(1));
        LogicalResult r;
        auto& y = r.outputs["Y"];
        y = x.with_shape(std::move(shape), low_bits ? "fp8" : x.dtype);
        if (x.segments != z.segments) y.segments.clear();
        return r;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        const auto& z = c.op.inputs.at("Z");
        if (p.name == "Forward" && c.op.x().logical.dtype != z.logical.dtype) {
            const auto& narrow = z.logical.dtype == "fp4" ? z : c.op.x();
            p.compute = cuda(0, "fp32", {{"Convert", narrow.size(c.op.mesh)}});
            p.estimate = "convert packed low-bit branch to wider format";
        }
        return p;
    }
};

struct EmptyPrefix final : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.x();
        CM_CHECK(!x.shape.empty(), "EmptyPrefix requires a batch dimension");
        auto log = x.with_shape({x.shape.at(0), 0, x.width()});
        LogicalResult r;
        r.outputs["Log"] = log;
        r.outputs["Embedding"] = log.width(c.args.at("rank"));
        return r;
    }
};

}  // namespace

std::shared_ptr<Op> view_op(const std::string& name) {
    if (name == "Split" || name == "SplitQKV") return std::make_shared<Split>();
    if (name == "SplitAxes") return std::make_shared<SplitAxes>();
    if (name == "LastToken" || name == "WindowTail" || name == "PopToken" || name == "Unpack")
        return std::make_shared<TokenSlice>();
    if (name == "FlattenHeads" || name == "JoinAxes") return std::make_shared<FlattenHeads>();
    if (name == "Concat" || name == "Concat3") return std::make_shared<Concat>();
    if (name == "Pack") return std::make_shared<Pack>();
    if (name == "EmptyPrefix") return std::make_shared<EmptyPrefix>();
    return nullptr;
}

}  // namespace costmodel::flow
