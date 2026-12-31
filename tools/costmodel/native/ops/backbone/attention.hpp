#pragma once

#include "ops/backbone/rules.hpp"

namespace costmodel::flow::backbone {

struct LogDecay : Op {
    LogicalResult infer(const InferContext& c) const override {
        auto result = output(c.x());
        result.params["W"] = {{2, c.x().width()}, "fp32"};
        return result;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        return {derivative(c, {"X", "W", "dY"})};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto result = Op::partition(c);
        for (const auto& [group, place] : c.x().layout) {
            if (place == "S-1") result.params.at("W").layout[group] = "S-1";
        }
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int n = c.op.x().size(c.op.mesh);
        Int factor = c.phase.name == "Forward" ? 4 : 8;
        return profile(c, cuda(checked_mul(factor, n), "fp32", {{"Exp", n}}), "recomputed decay factors");
    }
};

struct GatedDeltaRule : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& q = c.x();
        const auto& v = c.inputs.at("V");
        const auto& decay = c.inputs.at("Decay");
        Int h = c.args.at("head");
        CM_CHECK(q == c.inputs.at("K") && decay == c.inputs.at("Beta"), "GatedDeltaRule input mismatch");
        for (const auto& [key, input] : c.inputs) {
            CM_CHECK(same_tokens(q, input), "GatedDeltaRule input mismatch ", key);
        }
        CM_CHECK_EQ(v.width(), checked_mul(decay.width(), h), "GQA value heads");
        CM_CHECK_DIVISIBLE(v.width(), q.width());
        CM_CHECK_DIVISIBLE(q.width(), h);
        return output(v);
    }

    PartitionResult partition(const PartitionContext& c) const override {
        for (const auto& [key, input] : c.inputs) {
            CM_REQUIRE(PartitionError, input.layout == c.x().layout, "GatedDeltaRule input mismatch ", key);
        }
        CM_CHECK_DIVISIBLE(width(c.x().local(c.mesh)), c.op.op.args.at("head").get<Int>());
        return Op::partition(c);
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int h = c.logical_op().args.at("head");
        Int n = c.local.outputs.at("Y").size(c.op.mesh);
        return fused(c, cuda(checked_mul(n, checked_add(checked_mul(8, h), 4))));
    }
};

struct Attention : Op {
    static Int heads(const Shape& shape, Int h) {
        return shape.size() == 4 ? shape.at(2) : divide(width(shape), h);
    }

    static void check_dense(const InferContext& c, Int h) {
        const auto& q = c.x().shape;
        const auto& k = c.inputs.at("K").shape;
        CM_CHECK((q.size() == 3 || q.size() == 4) && k.size() == q.size() &&
                 k == c.inputs.at("V").shape && q.at(0) == k.at(0), "attention head layouts");
        if (q.size() == 4) CM_CHECK(width(q) == h && width(k) == h, "invalid head dim");
        CM_CHECK_DIVISIBLE(heads(q, h), heads(k, h));
    }

    static void partition_dense(const PartitionContext& c, PartitionResult& result) {
        const auto& q = c.x();
        const auto& k = c.inputs.at("K");
        const auto& v = c.inputs.at("V");
        bool shared = q.at("tp") == "S-1" && k.at("tp") == "R" && c.op.op.args.contains("budget");
        if (shared) {
            result.grad_layout["K"] = k.place("tp", "P").layout;
            result.grad_layout["V"] = v.place("tp", "P").layout;
        }
        CM_REQUIRE(PartitionError,
                   k.layout == v.layout &&
                       (q.layout == k.layout || (shared && q.place("tp", "R").layout == k.layout)),
                   "attention head layouts");
        for (const auto& [group, place] : q.layout) {
            CM_REQUIRE(PartitionError, place != "S1" && place != "P",
                       "attention needs complete sequence and reduced values");
        }
        Int h = c.op.op.args.at("head");
        Int count = heads(q.local(c.mesh), h);
        CM_CHECK_DIVISIBLE(shared ? checked_mul(count, c.mesh.tp) : count, heads(k.local(c.mesh), h));
    }

    LogicalResult infer(const InferContext& c) const override {
        const auto& q = c.x();
        Int h = c.args.at("head");
        auto result = output(q);
        if (c.inputs.contains("KV")) {
            const auto& kv = c.inputs.at("KV");
            CM_CHECK(kv.width() == h && same_tokens(q, c.inputs.at("Index")) &&
                     kv.shape.at(0) == q.shape.at(0), "sparse attention shapes");
            result.params["Sink"] = {{divide(q.width(), h)}, "fp32"};
        } else {
            check_dense(c, h);
        }
        CM_CHECK(q.shape.size() >= 2, "missing sequence dimension");
        Int channels = prod(Shape(q.shape.begin() + 2, q.shape.end()));
        result.aux["LSE"] = q.with_shape({q.shape.at(0), q.shape.at(1), channels / h}, "fp32");
        return result;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        auto reads = c.op.data_inputs();
        append(reads, c.logical.params.keys());
        append(reads, {"Y", "LSE", "dY"});
        return {derivative(c, reads)};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto result = Op::partition(c);
        if (c.inputs.contains("KV")) {
            const auto& kv = c.inputs.at("KV");
            CM_REQUIRE(PartitionError, kv.at("tp") == "R", "sparse attention shapes");
            CM_CHECK_DIVISIBLE(width(c.x().local(c.mesh)), c.op.op.args.at("head").get<Int>());
            if (c.x().at("tp") == "S-1") {
                result.grad_layout["KV"] = kv.place("tp", "P").layout;
                result.params.at("Sink").layout["tp"] = "S-1";
            }
        } else {
            partition_dense(c, result);
        }
        for (auto& [group, place] : result.aux.at("LSE").layout) {
            if (place == "S-2") place = "S-1";
        }
        return result;
    }

    static Int pairs(const PartitionContext& c, Int h) {
        const auto& args = c.op.op.args;
        const auto& q = c.x();
        bool sparse = c.inputs.contains("KV");
        Int length = c.inputs.at(sparse ? "KV" : "K").logical.shape.at(1);
        Int window = args.value("window", Int{0});
        Int span = std::min(length, window ? window : length);
        if (c.inputs.contains("Index")) span = std::min(length, c.inputs.at("Index").logical.width());
        Int tokens = q.logical.shape.at(1);
        Int pairs = checked_mul(tokens, span);
        if (args.value("causal", false) && tokens == length && span > 1) {
            pairs -= checked_mul(span, span - 1) / 2;
        }
        auto local = q.local(c.mesh);
        Int count = sparse ? divide(width(local), h) : heads(local, h);
        return prod({local.at(0), count, pairs});
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int h = c.logical_op().args.at("head");
        Int e = pairs(c.op, h);
        const auto& q = c.op.x();
        const auto& dtype = q.logical.dtype;
        auto p = c.phase;
        bool forward = p.name == "Forward";
        p.compute = combine(tc(prod({forward ? 4 : 10, e, h}), dtype, dtype),
                            cuda(checked_mul(forward ? 5 : 10, e), "fp32", {{"Exp", e}}));
        if (forward && c.logical_op().schema.estimate.empty()) {
            p.estimate = "fused attention, one pass over each operand";
        }
        if (!forward) {
            p.workspace = checked_mul(4, q.size(c.op.mesh));
            p.estimate = "full fused gradients, recompute scores, fp32 dQ scratch";
        }
        return p;
    }
};

struct GroupLinear : PairedGradient {
    LogicalResult infer(const InferContext& c) const override {
        Int groups = c.args.at("groups");
        Int rank = c.args.at("rank");
        auto result = output(c.x().width(checked_mul(groups, rank), "bf16"));
        result.params["W"] = {{groups, divide(c.x().width(), groups), rank}};
        return result;
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto result = Op::partition(c);
        if (c.x().at("tp") == "S-1") result.params.at("W").layout["tp"] = "S0";
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        const auto& x = c.op.x();
        const auto& w = c.local.params.at("W").logical;
        const auto& y = c.local.outputs.at("Y").logical;
        Int ops = prod({2, x.size(c.op.mesh), w.width()});
        const auto& lhs = c.phase.name == "GradX" ? y : x.logical;
        const auto& rhs = c.phase.name == "GradW" ? y : w;
        return profile(c, tc(ops, lhs.dtype, rhs.dtype));
    }
};

}  // namespace costmodel::flow::backbone
