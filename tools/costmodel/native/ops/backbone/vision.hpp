#pragma once

#include "ops/backbone/rules.hpp"

namespace costmodel::flow::backbone {

struct ReplaceImages : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.x();
        const auto& image = c.inputs.at("Image");
        CM_CHECK(same_tokens(x, c.inputs.at("Mask")) && x.width() == image.width() &&
                 x.shape.at(0) == image.shape.at(0), "ReplaceImages shape/layout");
        auto result = output(x);
        Int n = c.args.at("delimiters");
        if (n) result.params["W"] = {{n, x.width()}};
        return result;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        return {derivative(c, {"dY", "Mask"})};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        CM_REQUIRE(PartitionError,
                   c.x().layout == c.inputs.at("Image").layout && c.x().layout == c.inputs.at("Mask").layout,
                   "ReplaceImages shape/layout");
        return Op::partition(c);
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        if (c.phase.name == "Forward") return c.phase;
        Int n = has(c.op.op.need, "W") ? c.local.params.at("W").size(c.op.mesh) : 0;
        return profile(c, cuda(n), "mask-guided scatter, delimiter gradients estimated");
    }
};

struct Convolution : Op {
    BackwardResult backward(const BackwardContext& c) const override {
        return Linear().backward(c);
    }
};

struct DepthConv : Convolution {
    LogicalResult infer(const InferContext& c) const override {
        auto result = output(c.x());
        result.params["W"] = {{c.x().width(), c.args.at("kernel").get<Int>()}};
        return result;
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto result = Op::partition(c);
        for (const auto& [group, place] : c.x().layout) {
            CM_REQUIRE(PartitionError, place != "S1", "depth conv requires full sequence");
            if (place == "S-1") {
                result.params.at("W").row_segments = c.x().logical.segments;
                result.params.at("W").layout[group] = "S0";
            }
        }
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int k = c.local.params.at("W").logical.shape.at(1);
        return profile(c, cuda(prod({2, c.op.x().size(c.op.mesh), k})));
    }
};

struct Conv2D : Convolution {
    PartitionResult partition(const PartitionContext& c) const override {
        CM_REQUIRE(PartitionError, !c.x().shards(-1) && (!c.x().shards(1) || c.op.op.args.at("kernel") == 1),
                   "Conv2D needs complete channels and kernel neighborhoods");
        return Op::partition(c);
    }

    LogicalResult infer(const InferContext& c) const override {
        Int k = c.args.at("kernel");
        Int out = c.args.at("out");
        auto result = output(c.x().width(out));
        result.params["W"] = {{k, k, c.x().width(), out}};
        result.params["B"] = {{out}};
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        const auto& w = c.local.params.at("W").logical.shape;
        Int k = w.at(0);
        Int out = width(w);
        Int n = c.local.outputs.at("Y").size(c.op.mesh);
        if (c.phase.name == "Bgrad") return profile(c, cuda(std::max<Int>(0, n - out)));
        auto work = projection(c, prod({2, k, k, c.op.x().size(c.op.mesh), out}));
        if (c.phase.name == "Forward") work = combine(std::move(work), cuda(n));
        return profile(c, std::move(work));
    }
};

struct Tile : UnaryGradient {
    PartitionResult partition(const PartitionContext& c) const override {
        const auto& args = c.op.op.args;
        Int f = args.at("factor");
        CM_REQUIRE(PartitionError, !c.x().shards(-1), "tile requires complete channels");
        if (c.x().shards(1) && args.contains("pad"))
            CM_CHECK_DIVISIBLE(c.x().local(c.mesh)[1], checked_mul(f, f));
        return Op::partition(c);
    }

    LogicalResult infer(const InferContext& c) const override {
        Int factor = c.args.at("factor");
        Int n = checked_mul(factor, factor);
        const auto& dims = c.x().shape;
        CM_CHECK_EQ(dims.size(), 3, "expected batch, tokens, channels");
        Int tokens = dims.at(1);
        Int channels = dims.at(2);
        if (c.args.contains("pad")) {
            tokens = c.args.at("pad").get<bool>() ? ceil_div(tokens, n) : divide(tokens, n);
            channels = checked_mul(channels, n);
        } else {
            tokens = checked_mul(tokens, n);
            channels = divide(channels, n);
        }
        return output(c.x().with_shape({dims.at(0), tokens, channels}));
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        if (p.name == "Backward") p.estimate = "inverse patch movement";
        return p;
    }
};

struct Select : Op {
    PartitionResult partition(const PartitionContext& c) const override {
        const auto& idx = c.inputs.at("Indices");
        CM_REQUIRE(PartitionError, !c.x().shards(1), "Select needs all source rows");
        auto result = Op::partition(c);
        auto& y = result.outputs.at("Y");
        for (auto& [group, place] : idx.layout) {
            if (place == "S1") {
                CM_REQUIRE(PartitionError, c.x().at(group) == "R", "incompatible Select shards");
                y.layout[group] = place;
            }
        }
        CM_REQUIRE(PartitionError, token_layout(y) == idx.layout, "Select batch mismatch");
        return result;
    }

    LogicalResult infer(const InferContext& c) const override {
        const auto& idx = c.inputs.at("Indices");
        const auto& shape = c.x().shape;
        CM_CHECK(shape.size() == 3 && (idx.shape.size() == 2 || (idx.shape.size() == 3 && idx.width() == 1)),
                 "Select expects B,S,H and one index per row");
        CM_CHECK((idx.dtype == "i32" || idx.dtype == "i64") && idx.shape.at(0) == shape.at(0),
                 "select index mismatch");
        return output(c.x().with_shape({shape.at(0), idx.shape.at(1), width(shape)}));
    }

    BackwardResult backward(const BackwardContext& c) const override {
        return {derivative(c, {"Indices", "dY"})};
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        Int n = c.local.outputs.at("Y").size(c.op.mesh);
        if (p.name == "Forward") bind_read(p, {"X", 1, n, "indexed rows"});
        else {
            p.compute = cuda(n);
            p.estimate = "dense scatter-add";
        }
        return p;
    }
};

struct Velocity : Op {
    PartitionResult partition(const PartitionContext& c) const override {
        check_aligned(c, "Prediction");
        if (c.inputs.at("Time").logical.shape == c.x().logical.shape)
            check_aligned(c, "Time");
        else
            check_tokens(c, "Time");
        return Op::partition(c);
    }

    LogicalResult infer(const InferContext& c) const override {
        CM_CHECK(c.x().shape == c.inputs.at("Prediction").shape &&
                     (token_scalar(c.x(), c.inputs.at("Time")) || c.x().shape == c.inputs.at("Time").shape),
                 "velocity dimensions");
        return output(c.x());
    }

    BackwardResult backward(const BackwardContext& c) const override {
        Names reads = has(c.need, "Time") ? Names{"X", "Prediction", "Time", "dY"} : Names{"Time", "dY"};
        return {derivative(c, reads)};
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int factor = c.phase.name == "Forward" ? 3 : static_cast<Int>(c.op.op.need.size());
        return profile(c, cuda(checked_mul(factor, c.op.x().size(c.op.mesh))), "velocity derivative coefficient");
    }
};

}  // namespace costmodel::flow::backbone
