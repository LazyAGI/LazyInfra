#include "compiler/templates.hpp"
#include "ir/key.hpp"

namespace costmodel::flow {

static void check_partition(const PartitionContext& c, PartitionResult& r) {
    const auto& logical = c.op.logical;
    auto check = [&](const auto& locals, const auto& specs) {
        CM_CHECK_EQ(locals.keys(), specs.keys(), "partition changed port order");
        for (const auto& [key, t] : locals) {
            CM_CHECK_EQ(t.logical, specs.at(key), "partition changed global spec ", key);
            CM_CHECK(t.stage >= 0 && t.stage < c.mesh.pp, "stage outside mesh");
            t.local(c.mesh);
        }
    };
    check(r.outputs, logical.outputs);
    check(r.params, logical.params);
    check(r.aux, logical.aux);
    for (auto& [port, w] : r.params) {
        if (r.grad_groups.contains(port)) continue;
        auto& axes = r.grad_groups[port];
        auto data = c.mesh.data_axes();
        for (auto& group : data)
            if (c.x().at(group).starts_with("S") && w.at(group) == "R") axes.push_back(group);
        for (auto& [group, p] : c.x().layout)
            if (!has(data, group) && p.starts_with("S") && w.at(group) == "R" && c.mesh.degree(group) > 1)
                axes.push_back(group);
    }
}

std::shared_ptr<const Plan> Templates::bind(const Node& n, const Ports<LocalTensorSpec>& inputs) {
    std::string key;
    // IDs encode the logical inputs, arguments, declarations and gradient ports.
    // Each compiler owns this table for one model, mesh and implementation set.
    if (cache && !n.callbacks && n.logical_id && n.backward_id) {
        Key k;
        k.add(n.backward_id.index);
        k.add(inputs);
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
    for (auto& [name, t] : inputs) {
        CM_REQUIRE(PartitionError, t.stage == c.x().stage, "device mismatch, declare SendRecv");
        t.local(mesh);
        for (auto& [group, p] : t.layout)
            if (p == "P" && has(logical.data_inputs(), name))
                CM_REQUIRE(PartitionError, n.schema->accepts_partial && group == n.schema->group, name,
                           " requires reduced input");
    }
    auto result = std::make_shared<Plan>();
    stats.partition.run(n.callbacks & Partition);
    result->local = n.rule->partition(c);
    check_partition(c, result->local);
    auto bound = n.callbacks & Workload ? n.rule->bind_workload(c, result->local) : Op::Profiler{};
    auto profile = [&](const Phase& declaration) {
        stats.workload.run(n.callbacks & Workload);
        auto p = bound ? bound(declaration) : n.rule->workload({c, result->local, declaration});
        CM_CHECK(p.name == declaration.name && p.workspace >= 0, "invalid phase ", p.name);
        if (n.callbacks & Workload && n.schema->reverse.empty()) {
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
