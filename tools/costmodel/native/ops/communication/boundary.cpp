#include "ops/op.hpp"

namespace costmodel::flow {
namespace {

struct Movement {
    std::string kind = "NoOp";
    std::string placement;
};

Movement redistribute(const PartitionContext& c) {
    using json_text::operator==;
    const auto& op = c.op.op;
    const auto& args = op.args;
    const auto& group = op.schema.group;
    const auto& action = op.schema.reverse;
    const auto& x = c.x();
    const auto source = x.at(group);
    if (action == "heads") {
        CM_REQUIRE(PartitionError, source == "S-1", "head repair requires a column projection");
        const Int head = args.at("head");
        CM_CHECK_DIVISIBLE(x.logical.width(), head);
        if (!x.whole_groups(c.mesh, head)) return {"AllGather", "R"};
    } else if (action == "headcopy") {
        CM_REQUIRE(PartitionError, source == "S-1" || source == "R", "invalid KV layout");
    } else if (action == "g") {
        CM_REQUIRE(PartitionError, source == (c.mesh.sequence() ? x.sequence_axis() : "R"), "g input layout ", source,
                   " conflicts with sp=", c.mesh.sequence());
        if (c.mesh.sequence()) return {"AllGather", "R"};
    } else if (action == "copy") {
        CM_REQUIRE(PartitionError, source == "R", "copy boundary requires R");
    } else if (action == "shard" && (group != "tp" || c.mesh.sequence())) {
        CM_REQUIRE(PartitionError, source == "R", "shard boundary requires R");
        return {"Slice", x.sequence_axis()};
    } else if (action == "gather") {
        const auto required = args.at("axis") == "feature" ? "S-1" : x.sequence_axis();
        CM_REQUIRE(PartitionError, source == required, "AllGather expects ", required, ", got ", source);
        return {"AllGather", "R"};
    } else if (action == "reduce" || action == "scatter" || action == "f") {
        CM_REQUIRE(PartitionError, source == "P", "expected Partial before ", action, ", got ", source);
        if (action == "scatter" || (action == "f" && c.mesh.sequence()))
            return {"ReduceScatter", args.value("axis", "") == "feature" ? "S-1" : x.sequence_axis()};
        return {"AllReduce", "R"};
    } else if (action == "exchange") {
        const bool head = args.at("to") == "head";
        CM_REQUIRE(PartitionError, x.logical.shape.size() == 4 && source == (head ? x.sequence_axis() : "S-2"),
                   "AllToAll expects [B,S,H,D] and matching source");
        return {"AllToAll", head ? "S-2" : x.sequence_axis()};
    }
    return {};
}

// Forward and transpose charge the whole group payload on the unsharded side.
Phase transfer(Phase phase, const std::string& group, const std::string& kind, const LocalTensorSpec& input,
               const LocalTensorSpec& output, const Mesh& mesh) {
    if (kind == "NoOp" || kind == "Slice") {
        View view{phase.reads.at(0).ref};
        if (kind == "Slice") view.strides = strides(input.local(mesh));
        phase.aliases[phase.writes.at(0).ref] = std::move(view);
        phase.reads.clear();
        phase.writes.clear();
        phase.comm = {kind, group, 0, 0};
    } else {
        const auto& full = kind == "AllGather" ? output : input;
        phase.comm = {kind, group, nbytes(full.size(mesh), full.logical.dtype)};
    }
    return phase;
}

struct Boundary final : Op {
    BackwardResult backward(const BackwardContext&) const override { return {{"Backward", {"dY"}, {"dX"}}}; }

    PartitionResult partition(const PartitionContext& c) const override {
        auto r = Op::partition(c);
        const auto& schema = c.op.op.schema;
        auto& y = r.outputs.at("Y");
        r.communication = "NoOp";
        if (schema.reverse == "send") {
            const Int dest = c.mesh.pp > 1 ? c.op.op.args.at("stage").get<Int>() : 0;
            CM_REQUIRE(PartitionError, dest >= 0 && dest < c.mesh.pp, "SendRecv destination ", dest,
                       " is outside pp=", c.mesh.pp);
            if (dest != y.stage) r.communication = "SendRecv";
            y.stage = dest;
        } else if (c.mesh.degree(schema.group) > 1) {
            const auto move = redistribute(c);
            if (!move.placement.empty()) y = y.place(schema.group, move.placement);
            r.communication = move.kind;
        }
        return r;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        if (c.phase.name == "Backward") return c.phase;
        const auto& logical = c.op.op;
        return transfer(c.phase, logical.op.schema.group, c.local.communication, c.op.x(),
                        c.local.outputs.at("Y"), c.op.mesh);
    }
};

std::string reverse_kind(const Schema& schema, const std::string& kind, const LocalTensorSpec& x,
                         const LocalTensorSpec& grad) {
    const auto& action = schema.reverse;
    const auto& group = schema.group;
    const auto incoming = grad.at(group);
    // The same forward g can receive either a partial sum or a complete gradient.
    if ((action == "copy" || action == "g" || action == "headcopy") && incoming == "P") {
        CM_REQUIRE(PartitionError, action != "headcopy" || x.at(group) == "R", "head gradient requires R");
        return x.at(group).starts_with("S") ? "ReduceScatter" : "AllReduce";
    }
    if (kind == "ReduceScatter" || kind == "Slice") return "AllGather";
    if (kind == "AllGather") {
        CM_REQUIRE(PartitionError, incoming == "R", "expected complete incoming gradient after gather");
        return "Slice";
    }
    if (kind == "SendRecv" || kind == "AllToAll") return kind;
    CM_REQUIRE(PartitionError, incoming != "P" || action == "identity", "unexpected Partial gradient");
    return "NoOp";
}

} // namespace

std::pair<LocalTensorSpec, Phase> transpose(const Schema& schema, const std::string& kind,
                                            const LocalTensorSpec& x, const LocalTensorSpec& grad,
                                            const Mesh& mesh, const Phase& declaration) {
    const auto reverse = reverse_kind(schema, kind, x, grad);
    const auto& group = schema.group;
    auto dx = x.at(group) == "P" ? x.place(group, "R") : x;
    for (const auto& [axis, placement] : grad.layout)
        if (axis != group && placement == "P") dx.layout[axis] = "P";
    if (schema.reverse == "identity") dx = grad;
    auto phase = transfer(declaration, group, reverse, grad, dx, mesh);
    return {std::move(dx), std::move(phase)};
}

std::shared_ptr<Op> boundary_op() {
    return std::make_shared<Boundary>();
}

} // namespace costmodel::flow
