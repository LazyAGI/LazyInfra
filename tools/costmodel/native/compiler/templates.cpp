#include "compiler/passes.hpp"
#include "ir/key.hpp"
#include "rank/observe.hpp"

namespace costmodel::flow {

static void check_partition(const PartitionContext& c, PartitionResult& r, Int stage, const Node& node,
                            const Weights& weights) {
    const bool extension = !node.builtin;
    const auto& logical = c.op.logical;
    auto check = [&](auto& locals, const auto& specs, bool activation) {
        CM_CHECK_EQ(locals.keys(), specs.keys(), "partition changed port order");
        for (auto& [key, t] : locals) {
            if (activation && extension) t.normalize_axes();
            CM_CHECK_EQ(t.logical, specs.at(key), "partition changed global spec ", key);
            CM_CHECK(t.stage >= 0 && t.stage < c.mesh.pp, "stage outside mesh");
            CM_REQUIRE(PartitionError,
                       t.stage == stage ||
                           (c.op.op.schema.reverse == "send" && r.communication == "SendRecv"),
                       "undeclared inter-stage output ", key);
            t.local(c.mesh);
        }
    };
    check(r.outputs, logical.outputs, true);
    check(r.params, logical.params, false);
    check(r.aux, logical.aux, true);
    for (auto& [port, layout] : r.grad_layout) {
        CM_CHECK(c.inputs.contains(port), "unknown gradient input ", port);
        auto grad = c.inputs.at(port);
        grad.layout = layout;
        if (extension) {
            grad.normalize_axes();
            layout = grad.layout;
        }
        grad.local(c.mesh);
    }
    for (const auto& [port, groups] : r.grad_groups) {
        CM_CHECK(r.params.contains(port), "unknown gradient parameter ", port);
        auto grad = r.params.at(port);
        for (const auto& group : groups) {
            CM_CHECK(grad.at(group) == "R", "cannot reduce a sharded parameter on ", group);
            grad.layout[group] = "P";
        }
        grad.local(c.mesh);
    }
    for (auto& [port, w] : r.params) {
        if (r.grad_groups.contains(port)) continue;
        auto& axes = r.grad_groups[port];
        auto data = c.mesh.data_axes();
        auto scatter = weights.scatter_group(node.params.at(port));
        for (auto& group : data) {
            // An assigned microbatch is already local to one DP replica. An
            // explicit gradient collective still applies to its parameters.
            auto* scope = rank::Observe::active;
            if (w.at(group) == "R" && (c.x().at(group).starts_with("S") ||
                (scope && scope->synchronize(c.mesh, group, scatter)))) axes.push_back(group);
        }
        for (auto& [group, p] : c.x().layout)
            if (!has(data, group) && p.starts_with("S") && w.at(group) == "R" && c.mesh.degree(group) > 1)
                axes.push_back(group);
    }
}

std::shared_ptr<const Plan> Templates::bind(const Node& n, const Ports<LocalTensorSpec>& inputs,
                                            const Weights& weights) {
    std::string key;
    // IDs encode the logical inputs, arguments, declarations and gradient ports.
    // Each compiler owns this table for one model, mesh and implementation set.
    if (cache && !n.callbacks && n.logical_id && n.backward_id) {
        Key k;
        k.add(n.backward_id.index);
        k.add(inputs);
        // Identical layers may store the same parameter port differently.
        if (rank::Observe::active)
            for (const auto& [port, id] : n.params) k.add(weights.scatter_group(id));
        key = k.take();
        if (auto it = plans.find(key); it != plans.end()) {
            ++stats.partition.hits;
            stats.workload.hits += 1 + it->second->backward.size();
            return it->second;
        }
    }
    Ports<TensorSpec> specs;
    for (auto& [name, t] : inputs) specs[name] = t.logical;
    InferContext logical{*n.schema, n.args, specs, n.schema};
    BackwardContext gradients{logical, *n.logical, n.need, n.dy, n.logical};
    PartitionContext c{gradients, mesh, inputs};
    const auto data = logical.data_inputs();
    CM_CHECK(!inputs.empty(), "missing all partition inputs");
    const Int stage = (data.empty() ? inputs.begin()->second : inputs.at(data.front())).stage;
    for (auto& [name, t] : inputs) {
        if (!has(data, name)) continue;
        CM_REQUIRE(PartitionError, t.stage == stage, "device mismatch, declare SendRecv");
        t.local(mesh);
        for (auto& [group, p] : t.layout)
            if (p == "P")
                CM_REQUIRE(PartitionError, n.schema->accepts_partial && group == n.schema->group, name,
                           " requires reduced input");
    }
    auto result = std::make_shared<Plan>();
    stats.partition.run(n.callbacks & Partition);
    auto* scope = rank::Observe::active;
    result->local = scope && (n.callbacks & Partition) ? scope->partition(n, c) : n.rule->partition(c);
    result->stage = stage;
    check_partition(c, result->local, stage, n, weights);
    auto bound = n.callbacks & Workload ? n.rule->bind_workload(c, result->local) : Op::Profiler{};
    auto profile = [&](const Phase& declaration) {
        stats.workload.run(n.callbacks & Workload);
        WorkloadContext work{c, result->local, declaration};
        auto p = scope && (n.callbacks & Workload) ? scope->workload(n, work, bound)
                                                   : bound ? bound(declaration) : n.rule->workload(work);
        CM_CHECK(p.name == declaration.name && p.workspace >= 0, "invalid phase ", p.name);
        if (!n.schema->reverse.empty() && declaration.name == "Forward" &&
            (result->local.communication == "NoOp" || result->local.communication == "Slice")) {
            CM_CHECK(p.comm.kind == result->local.communication && p.reads.empty() && p.writes.empty() &&
                         p.aliases.size() == 1 && p.aliases.at("Y").source == "X",
                     "invalid boundary alias");
        } else {
            auto same = [](const auto& a, const auto& b) {
                return a.size() == b.size() &&
                       std::equal(a.begin(), a.end(), b.begin(),
                                  [](auto& x, auto& y) { return x.ref == y.ref && x.count > 0; });
            };
            CM_CHECK(same(p.reads, declaration.reads) && same(p.writes, declaration.writes) &&
                         p.aliases.keys() == declaration.aliases.keys(),
                     "workload changed logical dependencies");
            for (auto& [key, v] : p.aliases)
                CM_CHECK_EQ(v.source, declaration.aliases.at(key).source, "workload changed alias ", key);
        }
        if (declaration.name == "Forward" && !n.schema->reverse.empty())
            CM_CHECK(p.comm.kind == result->local.communication, "boundary transfer mismatch");
        for (auto& [name, count] : p.compute) CM_CHECK(count >= 0, "negative workload ", name);
        if (p.estimate.empty() && p.name == "Forward") p.estimate = n.schema->estimate;
        if (p.estimate.empty() && p.name == "Backward" && n.schema->fused_backward)
            p.estimate = "fused estimate: 2x forward work, input replay, one output pass";
        return p;
    };
    result->forward = profile(n.forward);
    for (auto& phase : *n.backward) result->backward.push_back(profile(phase));
    if (!key.empty()) plans.emplace(std::move(key), result);
    return result;
}

} // namespace costmodel::flow
