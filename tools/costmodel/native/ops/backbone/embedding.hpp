#pragma once

#include "ops/backbone/rules.hpp"

namespace costmodel::flow::backbone {

struct Embedding : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.x();
        CM_CHECK(x.dtype == "i32" || x.dtype == "i64", "embedding expects integer indices");
        Int vocab = c.args.at(c.args.contains("vocab") ? "vocab" : "rows");
        Int dim = c.args.at("dim");
        auto result = output(x.width(checked_mul(dim, x.width()), "bf16"));
        result.params["W"] = {{vocab, dim}};
        return result;
    }

    BackwardResult backward(const BackwardContext&) const override {
        return {{"Wgrad", {"X", "dY"}, {"dW"}}};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto result = Op::partition(c);
        const auto& args = c.op.op.args;
        using json_text::operator==;
        bool sharded = args.at("tp") == "vocab" && c.mesh.tp > 1;
        auto& y = result.outputs.at("Y");
        CM_REQUIRE(PartitionError, !sharded || c.x().at("tp") == "R",
                   "vocabulary partition needs all token indices");
        if (sharded) y = y.place("tp", "P");
        if (sharded) {
            auto& w = result.params.at("W");
            w.layout["tp"] = "S0";
            Int n = w.logical.shape.at(0);
            if (n % c.mesh.tp && args.value("pad", false)) {
                w.padded = {checked_mul(ceil_div(n, c.mesh.tp), c.mesh.tp), w.logical.width()};
            }
        }
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        Int shards = c.local.params.at("W").at("tp") == "S0" ? c.op.mesh.tp : 1;
        Int touched = ceil_div(c.local.outputs.at("Y").size(c.op.mesh), shards);
        if (p.name == "Forward") {
            bind_read(p, {"W", 1, touched, "selected rows, including repeats"});
            p.estimate = "uniform vocabulary hits, no row cache";
        } else {
            p.compute = cuda(touched);
            p.estimate = "dense scatter gradient, one dense write";
        }
        return p;
    }
};

struct NGram : Op {
    PartitionResult partition(const PartitionContext& c) const override {
        CM_REQUIRE(PartitionError, !c.x().shards(1), "NGram needs sequence history");
        if (c.inputs.contains("Mask")) check_tokens(c, "Mask");
        return Op::partition(c);
    }

    LogicalResult infer(const InferContext& c) const override {
        if (c.inputs.contains("Mask")) CM_CHECK(token_scalar(c.x(), c.inputs.at("Mask")), "NGram mask");
        Int n = checked_mul(c.args.at("order").get<Int>() - 1, c.args.at("heads"));
        LogicalResult result;
        for (const auto& key : c.schema.outputs) result.outputs[key] = c.x().width(n, "i32");
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        const auto& op = c.logical_op();
        Int n = c.local.outputs.at(op.schema.outputs.at(0)).size(c.op.mesh);
        Int count = static_cast<Int>(c.local.outputs.size());
        return profile(c, cuda(prod({n, count, op.args.at("order").get<Int>()}), "i32"));
    }
};

struct RoPE : Op {
    PartitionResult partition(const PartitionContext& c) const override {
        if (c.inputs.contains("Pos")) check_tokens(c, "Pos");
        const auto& args = c.op.op.args;
        if (args.at("dim") != 0 && c.x().shards(-1))
            CM_REQUIRE(PartitionError,
                       c.x().whole_groups(c.mesh, divide(c.x().logical.width(), args.at("heads"))),
                       "RoPE requires whole heads");
        return Op::partition(c);
    }

    static Int span(Int channels, Int size, Int heads) {
        if (!size) size = channels;
        CM_CHECK(size <= channels && size % 2 == 0, "invalid RoPE width");
        Int n = checked_mul(size, heads);
        CM_CHECK(n <= channels, "rotary span exceeds width");
        return n;
    }

    LogicalResult infer(const InferContext& c) const override {
        if (c.inputs.contains("Pos")) {
            CM_CHECK(same_tokens(c.x(), c.inputs.at("Pos")), "position length mismatch");
        }
        CM_CHECK(floating(c.x().dtype), "RoPE needs floating point features");
        span(c.x().width(), c.args.at("dim"), c.args.at("heads"));
        return output(c.x());
    }

    BackwardResult backward(const BackwardContext& c) const override {
        Names reads = c.dy;
        if (c.op.inputs.contains("Pos")) reads.push_back("Pos");
        return {derivative(c, reads)};
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        const auto& args = c.logical_op().args;
        Int heads = args.at("heads");
        for (auto& [group, p] : c.op.x().layout)
            if (heads > 1 && p == "S-1") heads = divide(heads, c.op.mesh.degree(group));
        auto shape = c.op.x().local(c.op.mesh);
        Int rotary = span(width(shape), args.at("dim"), heads);
        return profile(c, cuda(prod({3, rows(std::move(shape)), rotary})));
    }
};

struct Quant : UnaryGradient {
    LogicalResult infer(const InferContext& c) const override {
        Int bits = c.args.at("bits");
        CM_CHECK(bits == 4 || bits == 8, "unsupported quantization");
        auto y = c.x();
        y.dtype = "fp" + std::to_string(bits);
        return output(std::move(y));
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        if (p.name == "Forward") p.compute = cuda(checked_mul(2, c.op.x().size(c.op.mesh)));
        else p.estimate = "straight-through estimator";
        return p;
    }
};

struct Cast : UnaryGradient {
    LogicalResult infer(const InferContext& c) const override {
        auto y = c.x();
        y.dtype = c.inputs.contains("Like") ? c.inputs.at("Like").dtype : c.args.at("to").get<std::string>();
        return output(std::move(y));
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto x = c.op.x().logical.dtype;
        auto y = c.local.outputs.at("Y").logical.dtype;
        const bool copy = c.phase.name == "Forward" ? x == y : grad_dtype(x) == grad_dtype(y);
        return profile(c, cuda(0, "fp32", {{"Convert", copy ? 0 : c.op.x().size(c.op.mesh)}}));
    }
};

struct PositionAdd : Op {
    LogicalResult infer(const InferContext& c) const override {
        CM_CHECK(floating(c.x().dtype), "PositionAdd requires floating point features");
        auto result = output(c.x());
        result.params["W"] = {{c.args.at("table").get<Int>(), c.x().width()}};
        return result;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        return {derivative(c, {"dY"})};
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int n = c.op.x().size(c.op.mesh);
        auto p = profile(c, {}, "four interpolation weights, dense positional gradient");
        if (p.name == "Forward") bind_read(p, {"W", 4, n, "interpolation rows"});
        if (p.name == "Forward" || has(c.op.op.need, "W")) p.compute = cuda(checked_mul(8, n));
        return p;
    }
};

struct Sinusoid : Op {
    LogicalResult infer(const InferContext& c) const override {
        return output(c.x().width(c.args.at("dim"), "bf16"));
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int n = c.local.outputs.at("Y").size(c.op.mesh);
        return fused(c, cuda(checked_mul(2, n), "fp32", {{"SinCos", n}}));
    }
};

}  // namespace costmodel::flow::backbone
