#include "compiler/passes.hpp"

namespace costmodel::flow {

static std::vector<bool> select_nodes(const ModelIR& model, const NameSet& names, NameSet rng) {
    const bool all = names.size() == 1 && names.contains("*");
    NameSet scopes, unknown = names;
    for (const auto& [path, flow] : model.flows.items()) {
        const auto& name = flow.at("flow").get_ref<const std::string&>();
        unknown.erase(name);
        unknown.erase(path);
        if (names.contains(name) || names.contains(path)) scopes.insert(path);
    }
    std::vector<bool> selected;
    selected.reserve(model.nodes.size());
    for (const auto& node : model.nodes) {
        rng.erase(node.id);
        unknown.erase(node.id);
        unknown.erase(node.path);
        bool chosen = all || names.contains(node.id) || names.contains(node.path);
        if (!chosen && !scopes.empty()) {
            auto path = node.path;
            while (!chosen) {
                auto slash = path.rfind('/');
                if (slash == std::string::npos) break;
                path.resize(slash);
                chosen = scopes.contains(path);
            }
        }
        selected.push_back(chosen);
    }
    CM_CHECK(all || unknown.empty(), "unknown recompute selector ", *unknown.begin());
    CM_CHECK(rng.empty(), "replay_rng expects node IDs, got ", *rng.begin());
    return selected;
}

static void prune(const PartitionedIRBuilder& builder, std::vector<bool>& live) {
    const auto& ir = builder.graph();
    std::vector<bool> needed(ir.values.size());
    for (const auto& node : ir.model->nodes) {
        for (const auto& refs : node.forward_reads) {
            for (const auto& key : refs) {
                if (ir.model->ids.contains(key)) needed.at(builder.lookup(key).index) = true;
            }
        }
    }
    for (size_t i = live.size(); i-- > 0;) {
        if (!live.at(i)) continue;
        const auto& steps = ir.nodes.at(i).phases;
        const auto& phase = ir.phase(steps.back());
        bool used = false;
        for (const auto& a : phase.writes) used |= needed.at(a.ref.index);
        for (const auto& [dest, src] : phase.aliases) used |= needed.at(dest.index);
        live.at(i) = used;
        if (used) {
            for (auto ref : ir.phase(steps.front()).dependencies) needed.at(ref.index) = true;
        }
    }
}

void recompute(PartitionedIRBuilder& builder, Weights& weights, const Plans& plans) {
    const auto& ir = builder.graph();
    auto names = selection(ir.training, "recompute");
    auto rng = selection(ir.training, "replay_rng");
    if (names.empty() && rng.empty()) return;
    auto live = select_nodes(*ir.model, names, rng);
    prune(builder, live);
    for (size_t i = 0; i < live.size(); ++i) {
        if (!live.at(i)) continue;
        const auto& op = ir.model->nodes.at(i);
        CM_REQUIRE(PartitionError, !op.schema->requires_rng || rng.contains(op.id), op.path, " (", op.id, ")",
                   ": RNG state required for recompute");
        auto refs = builder.replayed_ports(NodeId{i});
        for (const auto* table : {&op.outputs, &op.aux}) {
            for (const auto& [port, key] : *table) {
                if (refs.contains(port)) refs.at(port) = builder.replay(refs.at(port));
            }
        }
        const auto& phase = plans.at(i)->forward;
        weights.bind_reads(NodeId{i}, ir.nodes.at(i).stage, phase, refs, Period::Recompute);
        builder.emit(NodeId{i}, phase, refs, Period::Recompute);
    }
}

} // namespace costmodel::flow
