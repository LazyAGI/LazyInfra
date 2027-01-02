#include "compiler/builder.hpp"

namespace costmodel::flow {

const char* period_name(Period period) {
    switch (period) {
    case Period::Forward:
        return "Forward";
    case Period::Recompute:
        return "Recompute";
    case Period::Backward:
        return "Backward";
    case Period::Wgrad:
        return "Wgrad";
    }
    CM_THROW(Error, "invalid period");
}

PolicySites declared_sites(const ModelIR& model, const Mesh& mesh) {
    for (const auto* axis : {"cp", "pp", "ep", "etp"}) {
        if (mesh.degree(axis) == 1) continue;
        CM_REQUIRE(PartitionError,
                   std::any_of(model.nodes.begin(), model.nodes.end(),
                               [&](const auto& n) { return n.schema->parallel_axis == axis; }),
                   "no explicit boundary for ", axis);
    }
    PolicySites policies;
    for (const auto& rule : model.communications) {
        Policy key{rule.at(0), rule.at(1), rule.at(2), rule.at(3)};
        CM_CHECK(policies.try_emplace(key).second, "duplicate communication declaration");
        if (mesh.sequence() && mesh.etp > 1 && mesh.tp > mesh.etp && key.group == "tp" &&
            key.role == "grad" && key.kind == "AllReduce") {
            key.group = "expert_replica";
            policies.try_emplace(key);
        }
    }
    return policies;
}

static std::optional<Policy> authorize(const PartitionedIR& ir, const LocalPhase& step) {
    const auto& comm = step.comm;
    if (step.node) {
        const auto& schema = *ir.model->nodes.at(step.node.index).schema;
        if (step.route_gather && comm.group == schema.gather_group && comm.kind == "AllGather") return {};
        const auto& allowed =
            step.period == Period::Backward ? schema.collective_backward : schema.collective_forward;
        CM_CHECK(comm.group == schema.group && has(allowed, comm.kind), step.id(), " has no explicit ",
                 comm.kind, " on ", comm.group);
        return {};
    }
    const char* role = step.period == Period::Wgrad ? "grad" : "weight";
    Policy key{role, comm.kind, comm.group, period_name(step.period)};
    CM_REQUIRE(PartitionError, ir.policies.contains(key), "missing explicit declaration: comm ", role, ":",
               comm.kind, " on ", comm.group, " for ", key.period);
    return key;
}

// The network touches the padded payload. Kernel accesses use logical sizes.
static void account_padding(LocalPhase& step) {
    const bool gather = step.comm.kind == "AllGather";
    auto& access = gather ? step.writes.front() : step.reads.front();
    CM_CHECK(step.comm.bytes >= access.bytes, "collective payload shorter than operand");
    access.padding_bytes = step.comm.bytes - access.bytes;
    access.bytes = step.comm.bytes;
    if (gather) {
        step.write_bytes = checked_add(step.write_bytes, access.padding_bytes);
    } else {
        step.read_bytes = checked_add(step.read_bytes, access.padding_bytes);
        step.comm_scratch_bytes = access.padding_bytes;
    }
}

std::optional<Policy> bind_communication(const PartitionedIR& ir, LocalPhase& step) {
    const auto& op = step.comm;
    const Int p = ir.mesh.degree(op.group);
    CM_CHECK(op.bytes >= 0 && op.count >= 0, step.id(), ": invalid communication volume");
    if (op.kind == "NoOp" || op.kind == "Slice" || p == 1) {
        step.comm.count = 0;
        return {};
    }
    CM_CHECK(op.count > 0, step.id(), ": missing collective participation");
    CM_CHECK(!step.reads.empty() && !step.writes.empty(), step.id(), ": missing endpoints");
    auto policy = authorize(ir, step);
    // ceil(x * (p - 1) / p) = x - floor(x / p), without an overflowing product.
    Int traffic = op.kind == "SendRecv" ? op.bytes : op.bytes - op.bytes / p;
    if (op.kind == "AllReduce") traffic = checked_mul(traffic, 2);
    step.send_bytes = checked_mul(traffic, op.count);
    if (policy && (op.kind == "AllGather" || op.kind == "ReduceScatter")) {
        account_padding(step);
    }
    if (op.kind == "AllReduce" || op.kind == "ReduceScatter") {
        Int elements = ir.value(step.reads.front().ref).elements;
        // One full read and write can feed multiple equal pieces. Repeated
        // full calls carry their own access counts and reduce every element.
        Int shards = op.kind == "ReduceScatter" ? p : 1;
        if (op.count > 1 && step.reads.size() == 1 &&
            step.writes.size() == 1 && step.reads.front().count == 1 && step.writes.front().count == 1 &&
            elements % shards == 0 && elements / shards % op.count == 0 &&
            step.read_bytes % shards == 0 && step.read_bytes / shards == step.write_bytes &&
            step.read_bytes % op.count == 0 && step.read_bytes / op.count == op.bytes) {
            elements /= op.count;
        }
        if (policy && op.kind == "ReduceScatter") {
            elements = checked_mul(ir.value(step.writes.front().ref).elements, p);
        }
        step.compute = combine(std::move(step.compute), cuda(checked_mul(elements - elements / p, op.count)));
    }
    return policy;
}

} // namespace costmodel::flow
