#pragma once

#include "ops/backbone/rules.hpp"

namespace costmodel::flow::backbone {

struct Router : Op {
    LogicalResult infer(const InferContext& c) const override {
        CM_CHECK(floating(c.x().dtype), "router needs floating point features");
        Int e = c.args.at("experts");
        Int k = c.args.at("top");
        CM_CHECK(k <= e, "top exceeds experts");
        LogicalResult result;
        if (c.inputs.contains("Mask")) {
            CM_CHECK(token_scalar(c.x(), c.inputs.at("Mask")), "router mask layout");
            result.params["Bias"] = {{2, e}, "fp32"};
        }
        result.params["W"] = {{c.x().width(), e}};
        result.outputs = {{"Weights", c.x().width(k, "fp32")}, {"Ids", c.x().width(k, "i32")}};
        result.routes["Weights"] = {"X", "W"};
        return result;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        return {derivative(c, {"X", "W", "Ids", "Weights", "dWeights"})};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        CM_REQUIRE(PartitionError, !c.x().shards(-1), "router needs complete features");
        if (c.inputs.contains("Mask")) {
            CM_REQUIRE(PartitionError, c.x().layout == c.inputs.at("Mask").layout, "router mask layout");
        }
        return Op::partition(c);
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        const auto& x = c.op.x();
        Int experts = c.local.params.at("W").logical.width();
        Int ops = prod({2, x.size(c.op.mesh), experts});
        if (c.phase.name == "Forward") {
            Int scores = checked_mul(rows(x.local(c.op.mesh)), experts);
            auto select = cuda(checked_mul(4, scores), "fp32", {{"Exp", scores}, {"Compare", scores}});
            using json_text::operator==;
            if (c.logical_op().args.at("score") == "sqrtsoftplus") {
                select["Special.Log.fp32"] = scores;
                select["Special.Sqrt.fp32"] = scores;
            }
            return profile(c,
                           combine(tc(ops, x.logical.dtype, c.local.params.at("W").logical.dtype), select));
        }
        Int n = c.local.outputs.at("Weights").size(c.op.mesh);
        auto grad = cuda(checked_mul(6, n));
        if (has(c.op.op.need, "X")) grad = combine(std::move(grad), tc(ops, "fp32", "bf16"));
        if (has(c.op.op.need, "W")) grad = combine(std::move(grad), tc(ops, x.logical.dtype, "fp32"));
        return profile(c, std::move(grad), "selected scores, dense router gradient estimate");
    }
};

struct Exchange : Op {
    // Each TP lane routes its original token slice over EP. ETP peers then need
    // the same tokens. On the way back each peer reads only its own slice.
    static Int routed(const LocalTensorSpec& value, const Mesh& mesh) {
        auto count = value.size(mesh);
        return value.at("expert_replica") == "S1" ? divide(count, mesh.etp) : count;
    }

    static void route(Phase& phase, const WorkloadContext& c, bool gather) {
        if (gather) {
            const auto& shard = phase.name == "Forward" ? c.op.x() : c.local.outputs.at("Y");
            phase.pre_gather_layout = std::make_shared<const Layout>(shard.layout);
            return;
        }
        for (auto& a : phase.reads) {
            const auto& t =
                a.ref.starts_with("d")
                    ? c.local.outputs.at(a.ref.substr(1))
                    : (c.op.inputs.contains(a.ref) ? c.op.inputs.at(a.ref) : c.local.outputs.at(a.ref));
            a.elements = routed(t, c.op.mesh);
            a.region = "sequence slice by ETP rank";
        }
    }

    static Transfer traffic(const Mesh& mesh, Int bytes) {
        if (mesh.ep == 1) return {"NoOp", "ep", 0, 0};
        return {"AllToAll", "ep", bytes, 1};
    }
};

struct Dispatch : Exchange {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.x();
        const auto& w = c.inputs.at("Weights");
        const auto& ids = c.inputs.at("Ids");
        CM_CHECK(x.shape.size() == 3 && w.shape == ids.shape && same_prefix(x, w) && ids.dtype == "i32",
                 "route dimensions or layout mismatch");
        CM_CHECK(floating(w.dtype), "dispatch needs floating point route weights");
        CM_CHECK(w.width() > 0 && w.width() <= c.args.at("experts"), "invalid route count");
        auto t = x.with_shape({x.shape.at(0), checked_mul(x.shape.at(1), w.width()), x.width()});
        LogicalResult result;
        result.outputs = {{"Tokens", t}, {"P", t.width(1, w.dtype)}, {"Route", t.width(2, "i32")}};
        result.routes = {{"Tokens", {"X"}}, {"P", {"Weights"}}};
        return result;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        auto reads = c.dy;
        reads.push_back("Route");
        return {derivative(c, reads)};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        CM_REQUIRE(PartitionError,
                   c.x().layout == c.inputs.at("Weights").layout && c.x().layout == c.inputs.at("Ids").layout,
                   "route dimensions or layout mismatch");
        CM_CHECK_DIVISIBLE(c.op.op.args.at("experts").get<Int>(), c.mesh.ep);
        auto result = Op::partition(c);
        CM_REQUIRE(PartitionError, c.x().at("expert_replica") == "R" && !c.x().shards(-1),
                   "Dispatch requires original token shards");
        if (c.mesh.etp > 1 && c.x().at("tp") == "S1") {
            for (auto& [key, y] : result.outputs) y = y.place("tp", "R").place("expert_replica", "S1");
        }
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        const auto& mesh = c.op.mesh;
        auto p = c.phase;
        const auto& tokens = c.local.outputs.at("Tokens");
        if (tokens.at("expert_replica") == "S1") route(p, c, p.name == "Forward");
        Int n = routed(tokens, mesh);
        if (p.name == "Forward") {
            Int width = c.op.x().logical.width();
            CM_CHECK(width > 0, "invalid expert token width");
            p.compute = cuda(n / width, "i32");
        } else if (has(c.op.op.need, "X")) {
            p.compute = cuda(n - c.op.x().size(mesh));
        }
        Int bytes = 0;
        for (const auto& [key, y] : c.local.outputs) {
            if (p.name == "Forward" || has(c.op.op.dy, "d" + key)) {
                bytes = checked_add(bytes, nbytes(routed(y, mesh), p.name == "Forward"
                                                                       ? y.logical.dtype
                                                                       : grad_dtype(y.logical.dtype)));
            }
        }
        p.comm = traffic(mesh, bytes);
        p.estimate = c.logical_op().schema.estimate;
        return p;
    }
};

inline void check_route(const InferContext& c) {
    const auto& route = c.inputs.at("Route");
    CM_CHECK(c.x().shape.size() == 3 && same_prefix(c.x(), route) && route.width() == 2 &&
                 route.dtype == "i32",
             "expected an i32 route pair per expert token");
}

struct Combine : Exchange {
    LogicalResult infer(const InferContext& c) const override {
        const auto& x = c.x();
        check_route(c);
        Int tokens = divide(x.shape.at(1), c.args.at("top"));
        return output(x.with_shape({x.shape.at(0), tokens, x.width()}, "bf16"));
    }

    BackwardResult backward(const BackwardContext& c) const override {
        return {derivative(c, {"dY", "Route"})};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        CM_REQUIRE(PartitionError, c.x().layout == c.inputs.at("Route").layout, "combine routing mismatch");
        auto result = Op::partition(c);
        auto& y = result.outputs.at("Y");
        if (y.at("expert_replica") == "S1") y = y.place("expert_replica", "R").place("tp", "S1");
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        if (c.op.x().at("expert_replica") == "S1") route(p, c, p.name == "Backward");
        Int n = routed(c.op.x(), c.op.mesh);
        if (p.name == "Forward") p.compute = cuda(n - c.local.outputs.at("Y").size(c.op.mesh));
        const auto& dtype = c.op.x().logical.dtype;
        p.comm = traffic(c.op.mesh, nbytes(n, p.name == "Forward" ? dtype : grad_dtype(dtype)));
        p.estimate = c.logical_op().schema.estimate;
        return p;
    }
};

struct GroupedLinear : Op {
    LogicalResult infer(const InferContext& c) const override {
        check_route(c);
        CM_CHECK(floating(c.x().dtype), "expert projection needs floating point input");
        Int experts = c.args.at("experts");
        Int n = c.args.at("out");
        auto y = c.x().width(n);
        y.segments = segments(c.args);
        LogicalResult result;
        result.params["W"] = {{experts, c.x().width(), n}, c.args.at("weight_dtype"), y.segments};
        result.outputs["Y"] = std::move(y);
        return result;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        BackwardResult result;
        if (has(c.need, "X")) result.push_back({"Dgrad", {"dY", "W", "Route"}, {"dX"}});
        if (has(c.need, "W")) result.push_back({"Wgrad", {"X", "dY", "Route"}, {"dW"}});
        return result;
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto result = Op::partition(c);
        check_tokens(c, "Route");
        partition_contraction(c, result, "etp");
        if (c.mesh.ep > 1) result.params.at("W").layout["ep"] = "S0";
        return result;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        const auto& x = c.op.x();
        const auto& y = c.local.outputs.at("Y");
        const auto& w = c.local.params.at("W");
        p.compute = projection(c, gemm(x, y, c.op.mesh));
        if (p.name == "Wgrad") {
            p.estimate = "dense expert gradient storage, balanced routes";
        } else {
            auto shape = w.local(c.op.mesh);
            Int active = std::min(shape.at(0), rows(x.local(c.op.mesh)));
            Int touched = prod({active, shape.at(1), shape.at(2)});
            bind_read(p, {"W", 1, touched, "active experts"});
            p.estimate = c.logical_op().schema.estimate;
        }
        return p;
    }
};

} // namespace costmodel::flow::backbone
