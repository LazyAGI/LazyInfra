#pragma once

#include "ops/backbone/rules.hpp"

namespace costmodel::flow::backbone {

struct CompressMean : Op {
    LogicalResult infer(const InferContext& c) const override {
        CM_CHECK(c.x().shape.size() == 3 && c.inputs.at("Pos").shape.size() == 3 &&
                     same_tokens(c.x(), c.inputs.at("Pos")),
                 "CompressMean positions");
        Int n = ceil_div(c.x().shape.at(1), c.args.at("ratio"));
        auto pool = [n](const TensorSpec& t) {
            return t.with_shape({t.shape.at(0), n, t.width()});
        };
        LogicalResult result;
        if (floating(c.x().dtype)) result.routes["Pooled"] = {"X"};
        result.outputs = {{"Pooled", pool(c.x())}, {"Position", pool(c.inputs.at("Pos"))}};
        return result;
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto result = Op::partition(c);
        check_tokens(c, "Pos");
        if (c.x().shards(1)) CM_CHECK_DIVISIBLE(c.x().local(c.mesh)[1], c.op.op.args.at("ratio"));
        result.outputs.at("Position").layout = c.inputs.at("Pos").layout;
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        return fused(c, cuda(c.op.x().size(c.op.mesh)));
    }
};

struct SoftmaxPool : Op {
    LogicalResult infer(const InferContext& c) const override {
        check_aligned(c, "Scores");
        auto shape = c.x().shape;
        CM_CHECK_EQ(shape.size(), 3, "expected batch, tokens, channels");
        shape.at(1) = divide(shape.at(1), c.args.at("ratio"));
        return output(c.x().with_shape(std::move(shape)));
    }

    PartitionResult partition(const PartitionContext& c) const override {
        check_aligned(c, "Scores");
        return Op::partition(c);
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int n = c.op.x().size(c.op.mesh);
        return fused(c, cuda(checked_mul(6, n), "fp32", {{"Exp", n}}));
    }
};

struct IndexScores : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& k = c.inputs.at("K");
        const Int h = c.args.at("head");
        CM_CHECK(c.x().shape.size() == 3 && k.shape.size() == 3 && c.x().shape[0] == k.shape[0] &&
                     k.width() == h,
                 "invalid index key shape");
        const Int heads = divide(c.x().width(), h);
        if (c.inputs.contains("Weight")) {
            const auto& w = c.inputs.at("Weight");
            CM_CHECK(same_prefix(c.x(), w) && w.width() == heads, "one weight per query head required");
        }
        return output(c.x().width(c.inputs.at("K").shape.at(1), "fp32"));
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto result = Op::partition(c);
        auto keys = token_layout(c.x());
        std::erase_if(keys, [](const auto& item) { return item.second == "S1"; });
        CM_REQUIRE(PartitionError,
                   c.inputs.at("K").layout == keys && c.x().whole_groups(c.mesh, c.op.op.args.at("head")),
                   "index scoring requires complete keys and heads");
        if (c.inputs.contains("Weight")) check_aligned(c, "Weight");
        for (auto& [group, place] : c.x().layout) {
            if (place == "S0") continue;
            if (place == "S-1") result.outputs.at("Y").layout[group] = "P";
            keys[group] = "P";
        }
        if (keys != c.inputs.at("K").layout) result.grad_layout["K"] = std::move(keys);
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        const auto& q = c.op.x();
        const auto& k = c.op.inputs.at("K");
        Int h = c.logical_op().args.at("head");
        Int heads = divide(width(q.local(c.op.mesh)), h);
        Int pairs = checked_mul(c.local.outputs.at("Y").size(c.op.mesh), heads);
        const auto ops = prod({2, pairs, h});
        const bool forward = c.phase.name == "Forward";
        auto work = forward ? tc(ops, q.logical.dtype, k.logical.dtype)
                            : combine(tc(ops, "fp32", k.logical.dtype), tc(ops, "fp32", q.logical.dtype));
        return profile(
            c, combine(std::move(work), cuda(prod({pairs, Int(c.op.inputs.size()), forward ? 1 : 2}))));
    }
};

struct CandidateMask : Op {
    LogicalResult infer(const InferContext& c) const override {
        auto y = c.x();
        y.dtype = "bool";
        return output(std::move(y));
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int n = c.op.x().size(c.op.mesh);
        return profile(c, cuda(checked_add(n, ceil_div(n, c.logical_op().args.at("size")))));
    }
};

struct ApplyMask : Op {
    PartitionResult partition(const PartitionContext& c) const override {
        check_aligned(c, "Mask");
        return Op::partition(c);
    }

    LogicalResult infer(const InferContext& c) const override {
        CM_CHECK(c.x().shape == c.inputs.at("Mask").shape, "candidate mask mismatch");
        return output(c.x());
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        return fused(c, cuda(c.op.x().size(c.op.mesh)));
    }
};

struct TopKIndices : Op {
    PartitionResult partition(const PartitionContext& c) const override {
        CM_REQUIRE(PartitionError, !c.x().shards(-1), "TopK requires all scores");
        return Op::partition(c);
    }

    LogicalResult infer(const InferContext& c) const override {
        Int n;
        if (c.args.contains("k")) {
            n = std::min(c.x().width(), c.args.at("k").get<Int>());
        } else {
            Int bound = checked_add(c.args.at("budget"), c.args.at("ratio").get<Int>() - 1);
            n = std::min(c.x().shape.at(1), bound);
        }
        return output(c.x().width(n, "i32"));
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        return profile(c, cuda(0, "fp32", {{"Compare", c.op.x().size(c.op.mesh)}}));
    }
};

struct WindowIndices : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.inputs.at("X");
        Int n = std::min(c.x().shape.at(1), c.args.at("size").get<Int>());
        if (c.inputs.contains("Prefix")) n = checked_add(n, x.shape.at(1));
        return output(x.width(n, "i32"));
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto result = Op::partition(c);
        result.outputs.at("Y").layout = c.inputs.at("X").layout;
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        return profile(c, cuda(c.local.outputs.at("Y").size(c.op.mesh), "i32"));
    }
};

struct Sample : Op {
    LogicalResult infer(const InferContext& c) const override {
        return output(c.x().width(1, "i32"));
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        return profile(c, cuda(c.op.x().size(c.op.mesh)));
    }
};

struct NoiseTokens : Op {
    LogicalResult infer(const InferContext& c) const override {
        return output(c.x().with_shape({c.x().shape.at(0), c.args.at("size").get<Int>(), 1}, "i32"));
    }
};

struct TextMask : Op {
    LogicalResult infer(const InferContext& c) const override {
        return output(c.x().width(1, "bool"));
    }
};

}  // namespace costmodel::flow::backbone
