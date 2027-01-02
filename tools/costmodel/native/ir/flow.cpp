#include "ir/model.hpp"

namespace costmodel::flow {

namespace {
Json table(const auto& ports) {
    Json result = Json::object();
    for (auto& [key, value] : ports) {
        if constexpr (std::is_same_v<std::decay_t<decltype(value)>, std::string>) {
            if (value.empty()) {
                result[key] = nullptr;
                continue;
            }
        }
        result[key] = value;
    }
    return result;
}

Json describe(const TensorSpec& t) {
    return {{"shape", t.shape}, {"dtype", t.dtype}, {"uses", Json::array()}};
}

Json phase_ports(const Phase& phase) {
    Names reads, writes;
    for (auto& a : phase.reads) reads.push_back(a.ref);
    for (auto& a : phase.writes) writes.push_back(a.ref);
    for (auto& [dest, v] : phase.aliases) {
        reads.push_back(v.source);
        writes.push_back(dest);
    }
    return {{"reads", reads}, {"writes", writes}};
}

Json aliases(const Phase& p) {
    Json result = Json::array();
    for (auto& [dest, v] : p.aliases) result.push_back({dest, v.source, v.offset, v.strides});
    return result;
}

Json declaration(const Node& n) {
    Json order = Json::array(), views = Json::object();
    if (!n.forward.aliases.empty()) views["Forward"] = aliases(n.forward);
    for (auto& p : *n.backward) {
        order.push_back(p.name);
        if (!p.aliases.empty()) views[p.name] = aliases(p);
    }
    return {{"version", n.schema->version},
            {"params", n.params.keys()},
            {"aux", n.aux.keys()},
            {"inputs", n.inputs.keys()},
            {"outputs", n.outputs.keys()},
            {"forward", phase_ports(n.logical->forward)},
            {"phases", order},
            {"aliases", views}};
}
} // namespace

Json ModelIR::adjoints() const {
    auto rows = Json::object();
    for (const auto& n : nodes) {
        auto& g = rows[n.id];
        g = {{"need", n.need}, {"dy", n.dy}, {"phases", Json::object()}};
        size_t index = 0;
        for (auto& p : *n.backward) {
            auto& b = g["phases"][p.name] = phase_ports(p);
            b["forward_reads"] = n.forward_reads.at(index++);
        }
    }
    return rows;
}

Json ModelIR::portable(bool include_autograd) const {
    Json result = {{"schema", "flow.model.2"},
                   {"entry", entry},
                   {"flows", flows},
                   {"records", records},
                   {"communications", communications},
                   {"inputs", inputs},
                   {"outputs", outputs},
                   {"symbols", symbols},
                   {"input_specs", input_specs},
                   {"arguments", arguments}};
    auto& vs = result["values"] = Json::object();
    auto& ps = result["parameters"] = Json::object();
    auto& ns = result["nodes"] = Json::object();
    if (include_autograd) {
        auto& grad = result["autograd"];
        grad["goals"] = goals.portable();
        grad["seeds"] = seeds;
        grad["nodes"] = adjoints();
    }
    auto& logic = result["logic"] = {{"exports", exports},
                                     {"topology", Json::array()},
                                     {"declarations", Json::array()},
                                     {"segments", Json::object()}};
    for (auto& id : inputs) {
        auto& x = value(id);
        auto& row = vs[id] = describe(x.spec);
        if (!x.spec.segments.empty()) logic["segments"][id] = x.spec.segments;
        row.update({{"origin", "input"}, {"batch", x.batch}, {"sequence_parallel", x.sequence_parallel}});
    }
    for (auto& [id, p] : parameters) {
        auto& row = ps[id] = describe(p.spec);
        row.update({{"owner", p.owner},
                    {"slot", p.slot},
                    {"share", p.share},
                    {"version", p.version},
                    {"numel", prod(p.spec.shape)},
                    {"remat_axis", p.remat_axis ? Json(*p.remat_axis) : Json(nullptr)}});
        if (!p.spec.segments.empty()) logic["segments"][id] = p.spec.segments;
    }
    std::unordered_map<std::string, size_t> declarations;
    std::unordered_map<size_t, size_t> shared;
    for (auto& n : nodes) {
        auto& s = *n.schema;
        Names metadata;
        for (auto i : s.metadata) metadata.push_back(s.inputs.at(i));
        auto& row = ns[n.id];
        row = {{"path", n.path},
               {"layer", n.layer},
               {"op", n.op},
               {"line", n.line},
               {"args", n.args},
               {"parallel_axis", s.parallel_axis.empty() ? Json(nullptr) : Json(s.parallel_axis)},
               {"inputs", table(n.inputs)},
               {"params", table(n.params)},
               {"outputs", table(n.outputs)},
               {"aux", table(n.aux)},
               {"grad_routes", table(n.logical->routes)},
               {"metadata", metadata}};
        if (s.requires_rng) row["requires_rng"] = true;
        if (!s.reverse.empty() || !s.collective_forward.empty() || !s.collective_backward.empty())
            row["communication"] = {{"group", s.group},
                                    {"Forward", s.collective_forward},
                                    {"Recompute", s.collective_forward},
                                    {"Backward", s.collective_backward}};
        for (auto& [key, ref] : n.inputs)
            if (!ref.empty()) vs.at(ref)["uses"].push_back({n.id, key, has(metadata, key) ? "spec" : "port"});
        for (auto& [key, id] : n.params) ps.at(id)["uses"].push_back({n.id, key});
        for (auto ports : {&n.outputs, &n.aux})
            for (auto& [key, ref] : *ports) {
                auto& t = this->spec(ref);
                auto& v = vs[ref] = describe(t);
                v.update(
                    {{"origin", n.id}, {"port", key}, {"kind", ports == &n.outputs ? "outputs" : "aux"}});
                if (!t.segments.empty()) logic["segments"][ref] = t.segments;
            }
        auto [entry, first] = shared.try_emplace(n.backward_id.index);
        if (!n.backward_id || first) {
            auto d = declaration(n);
            auto [it, inserted] = declarations.try_emplace(d.dump(), declarations.size());
            if (inserted) logic["declarations"].push_back(std::move(d));
            entry->second = it->second;
        }
        logic["topology"].push_back({n.id, entry->second});
    }
    return result;
}

} // namespace costmodel::flow
