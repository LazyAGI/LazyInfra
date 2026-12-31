#pragma once

#include "ops/backbone/rules.hpp"

namespace costmodel::flow::backbone {

struct LogDecay : Op {
    LogicalResult infer(const InferContext& c) const override {
        auto result = output(c.x());
        result.params["W"] = {{2, c.x().width()}, "fp32", c.x().segments};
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
            CM_CHECK(input.shape.size() == 3 && floating(input.dtype) && same_tokens(q, input),
                     "GatedDeltaRule input mismatch ", key);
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
        Int h = c.op.op.args.at("head");
        CM_REQUIRE(PartitionError,
                   !c.x().shards(1) && c.x().whole_groups(c.mesh, h) &&
                       c.inputs.at("V").whole_groups(c.mesh, h),
                   "recurrent attention needs complete sequences and heads");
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
        if (c.inputs.contains("Mask")) {
            const auto& mask = c.inputs.at("Mask").shape;
            Shape scores{q[0], heads(q, h), q[1], k[1]};
            CM_CHECK(mask.size() <= scores.size(), "attention mask rank");
            for (size_t i = 0; i < mask.size(); ++i)
                CM_CHECK(mask[i] == 1 || mask[i] == scores[scores.size() - mask.size() + i],
                         "attention mask cannot broadcast");
        }
        if (c.inputs.contains("QRanges")) {
            const auto& qr = c.inputs.at("QRanges");
            const auto& types = c.inputs.at("Types");
            CM_CHECK(qr == c.inputs.at("KRanges") && qr.width() == 2 && qr.shape.size() >= 2,
                     "packed attention range table mismatch");
            auto shape = qr.shape;
            shape.pop_back();
            CM_CHECK(types.shape == shape || (same_prefix(qr, types) && types.width() == 1),
                     "packed attention type table mismatch");
        }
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
        CM_REQUIRE(PartitionError, k.whole_groups(c.mesh, h) && v.whole_groups(c.mesh, h),
                   "attention requires complete K/V heads");
        Int count = heads(q.local(c.mesh), h);
        CM_CHECK_DIVISIBLE(shared ? checked_mul(count, c.mesh.tp) : count, heads(k.local(c.mesh), h));
    }

    LogicalResult infer(const InferContext& c) const override {
        const auto& q = c.x();
        Int h = c.args.at("head");
        CM_CHECK(q.shape.size() == 3 || (q.shape.size() == 4 && q.width() == h), "attention query shape");
        for (auto& [key, input] : c.inputs)
            if (key == "Q" || key == "K" || key == "V" || key == "KV")
                CM_CHECK(floating(input.dtype), "attention requires floating point ", key);
        if (c.inputs.contains("Index")) {
            const auto& idx = c.inputs.at("Index");
            CM_CHECK(idx.shape.size() == 3 && same_tokens(q, idx) &&
                         (idx.dtype == "i32" || idx.dtype == "i64"),
                     "attention index shape or type");
        }
        auto result = output(q);
        if (c.inputs.contains("KV")) {
            const auto& kv = c.inputs.at("KV");
            CM_CHECK(kv.shape.size() == 3 && kv.width() == h && kv.shape.at(0) == q.shape.at(0),
                     "sparse attention shapes");
            result.params["Sink"] = {{heads(q.shape, h)}, "fp32"};
        } else {
            check_dense(c, h);
        }
        result.aux["LSE"] = {{q.shape[0], q.shape[1], heads(q.shape, h)}, "fp32"};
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
        CM_REQUIRE(PartitionError, c.x().whole_groups(c.mesh, c.op.op.args.at("head")),
                   "attention requires complete query heads");
        if (c.inputs.contains("Index")) check_tokens(c, "Index");
        if (c.inputs.contains("KV")) {
            const auto& kv = c.inputs.at("KV");
            auto layout = token_layout(c.x());
            std::erase_if(layout, [](const auto& p) { return p.second == "S1"; });
            CM_REQUIRE(PartitionError, kv.layout == layout, "sparse attention needs accessible keys");
            for (auto& [group, place] : c.x().layout) {
                if (place == "S0") continue;
                if (place != "S1") result.params.at("Sink").layout[group] = "S-1";
                layout[group] = "P";
            }
            if (layout != kv.layout) result.grad_layout["KV"] = std::move(layout);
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
        auto local = q.local(c.mesh);
        Int tokens = local.at(1);
        Int pairs = checked_mul(tokens, span);
        if (args.value("causal", false)) {
            // Last query aligns with the last key, including cached prefixes.
            const Int active = std::min(length, tokens);
            const Int ramp = std::max<Int>(0, span - 1 - (length - active));
            pairs = checked_mul(active, span) - checked_mul(ramp, ramp + 1) / 2;
        }
        return prod({local[0], heads(local, h), pairs});
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        Int h = c.logical_op().args.at("head");
        Int e = pairs(c.op, h);
        const auto& q = c.op.x();
        const auto& inputs = c.op.inputs;
        const auto& k = inputs.at(inputs.contains("KV") ? "KV" : "K").logical.dtype;
        const auto& v = inputs.contains("KV") ? k : inputs.at("V").logical.dtype;
        const auto& dtype = q.logical.dtype;
        const auto dy = grad_dtype(dtype);
        auto p = c.phase;
        bool forward = p.name == "Forward";
        Int ops = prod({2, e, h});
        // Backward replays QK, then multiplies dY by V, P by dY, and dS by K and Q.
        auto work = tc(ops, dtype, k);
        if (forward)
            work = combine(std::move(work), tc(ops, dtype, v));
        else {
            work = combine(std::move(work), tc(ops, dy, v));
            work = combine(std::move(work), tc(ops, dtype, dy));
            work = combine(std::move(work), tc(ops, dy, k));
            work = combine(std::move(work), tc(ops, dy, dtype));
        }
        p.compute = combine(std::move(work), cuda(checked_mul(forward ? 5 : 10, e), "fp32", {{"Exp", e}}));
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
        CM_REQUIRE(PartitionError,
                   c.x().whole_groups(c.mesh, c.op.logical.params.at("W").shape[1]) &&
                       (!c.x().shards(-1) || c.x().logical.segments.empty()),
                   "GroupLinear needs contiguous groups");
        for (auto& [group, p] : c.x().layout)
            if (p == "S-1") result.params.at("W").layout[group] = "S0";
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        const auto& x = c.op.x();
        const auto& w = c.local.params.at("W").logical;
        return profile(c, projection(c, prod({2, x.size(c.op.mesh), w.width()})));
    }
};

}  // namespace costmodel::flow::backbone
