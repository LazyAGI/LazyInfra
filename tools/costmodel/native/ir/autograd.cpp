#include "ir/model.hpp"
#include "ir/key.hpp"
#include "ir/validation.hpp"

#include <unordered_set>

namespace costmodel::flow {

Json GradientTargets::portable() const {
    Json result = Json::object();
    result["targets"] = targets ? Json(*targets) : Json(nullptr);
    result["inputs"] = inputs;
    result["freeze"] = freeze;
    result["stop"] = stop;
    return result;
}

GradientTargets GradientTargets::from_training(const Json& v) {
    GradientTargets g;
    if (v.contains("targets") && !v.at("targets").is_null()) g.targets = v.at("targets").get<Names>();
    g.inputs = v.value("inputs", Names{});
    g.freeze = v.value("freeze", Names{});
    g.stop = v.value("stop", Names{});
    return g;
}

static std::string resolve(const Node& n, const std::string& port) {
    for (auto* p : {&n.inputs, &n.params, &n.outputs, &n.aux})
        if (p->contains(port)) return p->at(port);
    CM_THROW(Error, n.path, " unknown phase port ", port);
}

static void check_declaration(const Phase& p) {
    CM_CHECK(!p.name.empty() && p.compute.empty() && p.estimate.empty() && !p.workspace &&
                 p.comm == Transfer{} && !p.pre_gather_layout,
             "physical work in logical phase ", p.name);
    for (auto ports : {&p.reads, &p.writes})
        for (auto& a : *ports)
            CM_CHECK(a.count == 1 && !a.elements && a.region == "full", "physical access in ", p.name, ".",
                     a.ref);
}

void finalize(Node& n) {
    n.forward = n.logical->forward;
    CM_CHECK_EQ(n.forward.name, "Forward", "invalid forward phase ", n.path);
    check_declaration(n.forward);
    if (n.need.empty() && n.schema->conditional_aux)
        std::erase_if(n.forward.writes, [&](auto& a) { return n.aux.contains(a.ref); });
    auto data = [&](const std::string& key) {
        for (auto index : n.schema->metadata)
            CM_CHECK(n.schema->inputs.at(index) != key, n.path, " metadata used as data ", key);
    };
    auto source = [&](const auto& key) {
        data(key);
        CM_CHECK((n.inputs.contains(key) && !n.inputs.at(key).empty()) || n.params.contains(key), n.path,
                 " missing forward input ", key);
    };
    for (auto& a : n.forward.reads) source(a.ref);
    Names produced;
    auto output = [&](const auto& key) {
        CM_CHECK((n.outputs.contains(key) || n.aux.contains(key)) && !has(produced, key), n.path,
                 " invalid forward write ", key);
        produced.push_back(key);
    };
    for (auto& a : n.forward.writes) output(a.ref);
    for (auto& [key, view] : n.forward.aliases) {
        source(view.source);
        output(key);
    }
    for (auto& [key, ref] : n.outputs) CM_CHECK(has(produced, key), n.path, " missing output ", key);
    std::unordered_set<std::string> written;
    if (!n.schema->reverse.empty() && !n.need.empty()) {
        CM_CHECK(n.backward->size() == 1 && n.need == Names{"X"} && n.dy == Names{"dY"} &&
                     n.backward->front().reads == accesses({"dY"}) &&
                     n.backward->front().writes == accesses({"dX"}),
                 n.path, " invalid boundary transpose");
    }
    // Only the active adjoints share the backward binding table with forward ports.
    auto check_gradient = [&](const std::string& key) {
        CM_CHECK(!n.inputs.contains(key) && !n.outputs.contains(key) && !n.params.contains(key) &&
                     !n.aux.contains(key), n.path, " gradient port collision ", key);
    };
    for (const auto& key : n.dy) check_gradient(key);
    for (const auto& key : n.need) check_gradient("d" + key);
    Names phases{"Forward"};
    for (auto& phase : *n.backward) {
        check_declaration(phase);
        CM_CHECK(!has(phases, phase.name), n.path, " duplicate phase ", phase.name);
        phases.push_back(phase.name);
        Names refs;
        auto read = [&](const std::string& key) {
            if (has(n.dy, key)) return;
            data(key);
            CM_CHECK(!n.aux.contains(key) || has(produced, key), n.path, " undefined auxiliary ", key);
            auto ref = resolve(n, key);
            CM_CHECK(!ref.empty(), n.path, " absent input ", key);
            refs.push_back(std::move(ref));
        };
        auto write = [&](const std::string& key) {
            CM_CHECK(key.starts_with("d") && has(n.need, key.substr(1)) && written.insert(key).second, n.path,
                     " invalid gradient write ", key);
        };
        for (auto& a : phase.reads) read(a.ref);
        for (auto& a : phase.writes) write(a.ref);
        for (auto& [dest, view] : phase.aliases) {
            read(view.source);
            write(dest);
        }
        n.forward_reads.push_back(std::move(refs));
    }
    CM_CHECK_EQ(written.size(), n.need.size(), n.path, " incomplete gradient declaration");
}

Model ModelIR::with_goals(const GradientTargets& target, bool cache) const {
    auto model = std::make_shared<ModelIR>(*this);
    model->stats = {};
    differentiate(*model, target, cache);
    return model;
}

// The same reachability rules validate a saved graph without invoking any op rule.
static Names walk_targets(ModelIR& m, const GradientTargets& goals, auto visit) {
    Names seeds;
    using Set = std::unordered_set<std::string>;
    Set active, required, stopped(goals.stop.begin(), goals.stop.end());
    for (auto& v : goals.stop) CM_CHECK(m.ids.contains(v), "unknown stop-gradient value ", v);
    for (auto& p : goals.freeze) CM_CHECK(m.parameters.contains(p), "unknown frozen parameter ", p);
    for (auto& p : m.owners)
        if (!has(goals.freeze, p)) active.insert(p);
    for (const auto& name : goals.inputs)
        CM_CHECK(has(m.inputs, "@" + name), "invalid gradient input ", name);
    for (const auto& ref : m.inputs) {
        const auto name = ref.substr(1);
        const auto& spec = m.input_specs.at(name);
        const bool requested = has(goals.inputs, name);
        const bool enabled = spec.value("requires_grad", requested);
        CM_CHECK(!requested || enabled, "conflicting requires_grad for ", name);
        if (enabled) active.insert(ref);
    }
    auto live = [&](const std::string& v) { return active.contains(v) && !stopped.contains(v); };
    for (const auto& n : m.nodes)
        for (auto& [port, keys] : n.logical->routes)
            for (auto& key : keys)
                if (live(resolve(n, key))) {
                    active.insert(n.outputs.at(port));
                    break;
                }

    for (const auto& target : goals.targets ? *goals.targets : m.exports) {
        CM_CHECK(m.outputs.contains(target), "unknown gradient target ", target);
        for (const auto& ref : flatten(m.outputs.at(target))) {
            if (live(ref) && required.insert(ref).second) seeds.push_back(ref);
        }
    }
    for (auto it = m.nodes.rbegin(); it != m.nodes.rend(); ++it) {
        auto& n = *it;
        Names candidates, need, dy;
        for (auto& [port, v] : n.outputs)
            if (required.contains(v)) {
                dy.push_back("d" + port);
                append(candidates, n.logical->routes.at(port));
            }
        for (const auto* table : {&n.inputs, &n.params}) {
            for (auto& [port, v] : *table)
                if (has(candidates, port) && live(v)) {
                    need.push_back(port);
                    required.insert(v);
                }
        }
        visit(n, std::move(need), std::move(dy));
    }
    return seeds;
}

void validate_gradients(ModelIR& m) {
    auto seeds = walk_targets(m, m.goals, [](const Node& n, const Names& need, const Names& dy) {
        CM_CHECK(n.need == need && n.dy == dy, "inconsistent gradient routes at ", n.path);
    });
    CM_CHECK_EQ(seeds, m.seeds, "inconsistent gradient seeds");
}

void differentiate(ModelIR& m, const GradientTargets& goals, bool cache) {
    LogicalCalls observed;
    differentiate_checked(m, goals, cache, observed);
}

void differentiate_checked(ModelIR& m, const GradientTargets& goals, bool cache, LogicalCalls& observed) {
    m.goals = goals;
    TemplatesByKey<BackwardResult> results;
    auto empty = std::make_shared<const BackwardResult>();
    m.seeds = walk_targets(m, goals, [&](Node& n, Names need, Names dy) {
        n.need = std::move(need);
        n.dy = std::move(dy);
        n.forward_reads.clear();
        bool reuse = cache && n.logical_id && !(n.callbacks & (Infer | Backward));
        if (n.need.empty()) {
            n.backward = empty;
            n.backward_id = results.identify(backward_key(n), n.backward, reuse);
        } else {
            n.backward_id = results.resolve(backward_key(n), n.backward, reuse, m.stats.backward, [&] {
                auto xs = logical_inputs(m, n);
                InferContext c{*n.schema, n.args, xs, n.schema};
                m.stats.backward.run(n.callbacks & Backward);
                auto phases =
                    at_node(n, [&] { return n.rule->backward({c, *n.logical, n.need, n.dy, n.logical}); });
                auto result = std::make_shared<const BackwardResult>(std::move(phases));
                if (n.callbacks & Backward) observed.backward(n, xs, result);
                return result;
            });
        }
        finalize(n);
    });
}

} // namespace costmodel::flow
