#include "rank/observe.hpp"
#include "rank/workspace.hpp"
#include "common/text.hpp"
#include "ir/difference.hpp"

namespace costmodel::rank {
namespace {

void describe(Key& key, const flow::Layout& layout) {
    key.add(layout.size());
    for (const auto& [axis, placement] : layout) {
        key.add(axis);
        key.add(placement);
    }
}

void describe(Key& key, const flow::Phase& phase) {
    key.add(phase.name);
    key.add(phase.workspace);
    key.add(phase.estimate);
    key.add(phase.comm.kind);
    key.add(phase.comm.group);
    key.add(phase.comm.bytes);
    key.add(phase.comm.count);
    key.add(phase.compute.size());
    for (const auto& [capability, amount] : phase.compute) {
        key.add(capability);
        key.add(amount);
    }
    for (auto* ports : {&phase.reads, &phase.writes}) {
        key.add(ports->size());
        for (const auto& access : *ports) {
            key.add(access.ref);
            key.add(access.count);
            key.add(access.elements.has_value());
            key.add(access.elements.value_or(0));
            key.add(access.region);
        }
    }
    key.add(phase.aliases.size());
    for (const auto& [name, view] : phase.aliases) {
        key.add(name);
        key.add(view.source);
        key.add(view.offset);
        key.add(view.strides);
    }
    key.add(bool(phase.pre_gather_layout));
    if (phase.pre_gather_layout) describe(key, *phase.pre_gather_layout);
}

void describe(Key& key, const flow::PartitionResult& part) {
    key.add(part.outputs);
    key.add(part.params);
    key.add(part.aux);
    key.add(part.grad_groups);
    key.add(part.communication);
    key.add(part.grad_layout.size());
    for (const auto& [name, layout] : part.grad_layout) {
        key.add(name);
        describe(key, layout);
    }
}

Key arguments(const flow::Node& node, const flow::PartitionContext& c, flow::Method method) {
    Key key;
    key.add(reinterpret_cast<uintptr_t>(node.rule.get()));
    key.add(node.schema->version);
    key.add(node.op);
    key.add(method);
    key.add(node.args.dump());
    key.add(c.op.op.inputs);
    key.add(c.op.logical.outputs);
    key.add(c.op.logical.params);
    key.add(c.op.logical.aux);
    key.add(c.op.logical.routes);
    describe(key, c.op.logical.forward);
    key.add(c.op.need);
    key.add(c.op.dy);
    key.add(c.mesh.portable().dump());
    key.add(c.inputs);
    return key;
}

auto invoke(Observe& frame, string key, const string& site, auto action) {
    struct Suspend {
        Observe* current = Observe::active;
        Suspend() { Observe::active = nullptr; }
        ~Suspend() { Observe::active = current; }
    } suspend;
    auto check = [&]<class T>(const T& result) {
        std::lock_guard lock(frame.workspace.mutex);
        auto [it, fresh] = frame.workspace.callbacks.try_emplace(key, frame.position + site, result);
        auto& first = it->second;
        if (fresh) return;
        string change;
        auto prior = std::get_if<T>(&first.result);
        if constexpr (std::is_same_v<T, std::monostate>) {
            if (!prior) change = "success -> indivisible";
        } else {
            change = prior ? flow::difference(*prior, result) : "indivisible -> success";
        }
        CM_CHECK(change.empty(), "callback changed between ", first.position, " and ", frame.position,
                 site, ", ", change);
    };
    try {
        auto value = action();
        check(value);
        return value;
    } catch (const flow::PartitionError&) {
        check(std::monostate{});
        throw;
    }
}

} // namespace

Observe::Observe(RankWorkspace& workspace, const flow::ModelIR& model, string position)
    : workspace(workspace), model(model), position(std::move(position)) {
    active = this;
}

bool Observe::synchronize(const flow::Mesh& mesh, const string& group, const string& scatter) const {
    if (group == "ep" || mesh.degree(group) == 1) return false;
    using flow::json_text::operator==;
    const char* kind = group == scatter ? "ReduceScatter" : "AllReduce";
    for (const auto& rule : model.communications)
        if (rule.at(0) == "grad" && rule.at(1) == kind && rule.at(2) == group && rule.at(3) == "Wgrad")
            return true;
    return false;
}

flow::PartitionResult Observe::partition(const flow::Node& n, const flow::PartitionContext& c) {
    return invoke(*this, arguments(n, c, flow::Partition).take(), n.path + "/partition",
                  [&] { return n.rule->partition(c); });
}

flow::Phase Observe::workload(const flow::Node& n, const flow::WorkloadContext& c,
                             const flow::Op::Profiler& bound) {
    auto key = arguments(n, c.op, flow::Workload);
    describe(key, c.local);
    describe(key, c.phase);
    return invoke(*this, key.take(), join_text({n.path, "/", c.phase.name}),
                  [&] { return bound ? bound(c.phase) : n.rule->workload(c); });
}

} // namespace costmodel::rank
