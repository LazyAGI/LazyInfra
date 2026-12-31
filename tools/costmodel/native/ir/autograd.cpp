#include "ir/model.hpp"
#include "ir/key.hpp"

#include <unordered_set>

namespace costmodel::flow {

Json GradientTargets::portable() const {
    return {{"targets", targets ? Json(*targets) : Json(nullptr)},
            {"inputs", inputs},
            {"freeze", freeze},
            {"stop", stop}};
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
                 p.comm.kind.empty() && !p.pre_gather_layout,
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
    auto source = [&](const auto& key) {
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
    Names phases{"Forward"};
    for (auto& phase : *n.backward) {
        check_declaration(phase);
        CM_CHECK(!has(phases, phase.name), n.path, " duplicate phase ", phase.name);
        phases.push_back(phase.name);
        Names refs;
        auto read = [&](const std::string& key) {
            if (!has(n.dy, key)) refs.push_back(resolve(n, key));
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

void differentiate(ModelIR& m, const GradientTargets& goals, bool cache) {
    m.goals = goals;
    m.seeds.clear();
    using Set = std::unordered_set<std::string>;
    Set active, required, stopped(goals.stop.begin(), goals.stop.end());
    for (auto& v : goals.stop) CM_CHECK(m.ids.contains(v), "unknown stop-gradient value ", v);
    for (auto& p : goals.freeze) CM_CHECK(m.parameters.contains(p), "unknown frozen parameter ", p);
    for (auto& p : m.owners)
        if (!has(goals.freeze, p)) active.insert(p);
    for (auto& name : goals.inputs) {
        auto v = "@" + name;
        CM_CHECK(has(m.inputs, v) && floating(m.spec(v).dtype), "invalid gradient input ", v);
        active.insert(v);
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
        auto refs = flatten(m.outputs.at(target));
        auto can_seed = [&](const auto& v) { return floating(m.spec(v).dtype); };
        if (!goals.targets && std::none_of(refs.begin(), refs.end(), can_seed)) continue;
        for (auto& ref : refs) {
            CM_CHECK(can_seed(ref), "gradient seed must be floating point");
            if (live(ref) && required.insert(ref).second) m.seeds.push_back(ref);
        }
    }
    TemplatesByKey<BackwardResult> results;
    auto empty = std::make_shared<const BackwardResult>();
    for (auto it = m.nodes.rbegin(); it != m.nodes.rend(); ++it) {
        auto& n = *it;
        n.need.clear();
        n.dy.clear();
        n.forward_reads.clear();
        Names candidates;
        for (auto& [port, v] : n.outputs)
            if (required.contains(v)) {
                n.dy.push_back("d" + port);
                append(candidates, n.logical->routes.at(port));
            }
        for (const auto* table : {&n.inputs, &n.params}) {
            for (auto& [port, v] : *table)
                if (has(candidates, port) && live(v)) {
                    n.need.push_back(port);
                    required.insert(v);
                }
        }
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
                return std::make_shared<const BackwardResult>(std::move(phases));
            });
        }
        finalize(n);
    }
}

} // namespace costmodel::flow
