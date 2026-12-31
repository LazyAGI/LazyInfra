#include "ir/model.hpp"
#include "ir/key.hpp"

namespace costmodel::flow {

Json Stats::report() const {
    auto item = [](const Counter& c) {
        return Json{{"calls", c.calls}, {"hits", c.hits}, {"callbacks", c.callbacks}};
    };
    return {{"infer", item(infer)},
            {"backward", item(backward)},
            {"partition", item(partition)},
            {"workload", item(workload)}};
}

Names flatten(const Json& outputs) {
    Names refs;
    if (outputs.is_string())
        refs.push_back(outputs);
    else if (!outputs.is_null()) {
        CM_CHECK(outputs.is_structured(), "invalid output reference ", outputs);
        for (auto& [key, v] : outputs.items())
            if (key != "$record") append(refs, flatten(v));
    }
    return refs;
}

Ports<TensorSpec> logical_inputs(const ModelIR& m, const Node& n) {
    Ports<TensorSpec> specs;
    for (size_t i = 0; i < n.sources.size(); ++i)
        if (auto v = n.sources[i]) specs[n.schema->inputs.at(i)] = m.tensors.at(v->index).spec;
    return specs;
}

static void complete(LogicalResult& r, const InferContext& c) {
    CM_CHECK_EQ(r.outputs.keys(), c.schema.outputs, "invalid output ports for ", c.schema.name);
    auto candidates = c.data_inputs();
    if (r.forward.reads.empty() && r.forward.writes.empty() && r.forward.aliases.empty()) {
        auto reads = candidates, writes = r.outputs.keys();
        append(reads, r.params.keys());
        append(writes, r.aux.keys());
        r.forward.reads = accesses(reads);
        r.forward.writes = accesses(writes);
    }
    if (r.routes.empty() && !c.schema.no_grad) {
        std::erase_if(candidates,
                      [&](auto& k) { return has(c.schema.nondiff, k) || !floating(c.inputs.at(k).dtype); });
        append(candidates, r.params.keys());
        for (auto& [key, t] : r.outputs)
            if (floating(t.dtype)) r.routes[key] = candidates;
    }
    for (auto& [key, ports] : r.routes) {
        CM_CHECK(r.outputs.contains(key), "unknown gradient output ", key);
        for (auto& p : ports)
            CM_CHECK(c.inputs.contains(p) || r.params.contains(p), "unknown gradient input ", p);
    }
    Names ports = c.schema.inputs;
    for (auto* table : {&r.outputs, &r.params, &r.aux}) {
        for (auto& [key, t] : *table) {
            CM_CHECK(!key.empty() && !has(ports, key), "duplicate port ", key);
            ports.push_back(key);
            t.check();
        }
    }
}

namespace {
struct Build {
    ModelIR& m;
    std::unordered_map<std::string, std::string> wires, shared;
    std::map<std::pair<std::string, std::string>, std::string> owners;
    std::unordered_map<std::string, std::shared_ptr<const LogicalResult>> inferred;

    void value(const std::string& ref, Value value) {
        CM_CHECK(m.ids.emplace(ref, ValueId{m.tensors.size()}).second, "duplicate value ", ref);
        m.tensors.push_back(std::move(value));
    }

    void inputs() {
        CM_CHECK(m.input_specs.size() == m.inputs.size(), "input names must match the entry signature");
        for (auto& ref : m.inputs) {
            auto& desc = m.input_specs.at(ref.substr(1));
            TensorSpec t;
            t.dtype = desc.value("dtype", "bf16");
            CM_CHECK(desc.at("shape").is_array(), "invalid shape for ", ref);
            for (auto& dim : desc.at("shape")) {
                const auto& v = dim.is_string() ? m.symbols.at(dim.get<std::string>()) : dim;
                CM_CHECK(v.is_number_integer(), "invalid dimension ", dim, " of ", ref);
                t.shape.push_back(v.get<Int>());
            }
            t.check();
            wires.emplace(ref, ref);
            value(ref, {t, {}, desc.value("batch", true), desc.value("sequence_parallel", false)});
        }
    }

    void parameter(Node& n, const std::string& slot, const TensorSpec& t) {
        Json share = nullptr;
        std::optional<Int> axis;
        std::string id;
        if (slot == n.schema->primary) {
            if (n.schema->remat_axis) axis = *n.schema->remat_axis;
            if (n.args.contains("share")) share = n.args.at("share");
            if (share == "") share = nullptr;
            if (share.is_object()) {
                auto it = owners.find({share.at("owner"), share.at("slot")});
                CM_CHECK(it != owners.end(), "unknown parameter slot ", share);
                id = it->second;
            } else if (!share.is_null())
                id = shared[share.get<std::string>()];
        }
        if (id.empty()) {
            id = "p" + std::to_string(m.owners.size());
            m.owners.push_back(id);
            m.parameters[id] = {t, n.id, slot, share, 0, axis};
            if (share.is_string()) shared[share.get<std::string>()] = id;
        }
        auto& original = m.parameters.at(id);
        CM_CHECK(original.spec == t && original.slot == slot && original.remat_axis == axis,
                 "shared parameter conflict ", share);
        owners[{n.path, slot}] = id;
        n.params[slot] = id;
        n.weights.push_back({std::stoull(id.substr(1))});
    }

    void bind(Node& n, const Json& call, bool cache) {
        const Schema& s = *n.schema;
        const auto& inputs = call.at("inputs");
        CM_CHECK(inputs.is_array() && inputs.size() == s.inputs.size(), "input arity");
        Ports<TensorSpec> xs;
        for (size_t i = 0; i < s.inputs.size(); ++i) {
            const auto& name = s.inputs[i];
            if (inputs[i].is_null()) {
                CM_CHECK(has(s.optional, i), "missing ", name);
                n.inputs[name] = "";
                n.sources.emplace_back();
                continue;
            }
            const auto& key = inputs[i].get_ref<const std::string&>();
            CM_CHECK(wires.contains(key), "missing wire ", key, " at ", name);
            const auto& ref = wires.at(key);
            n.inputs[name] = ref;
            n.sources.push_back(m.ids.at(ref));
            xs[name] = m.spec(ref);
        }
        n.args = s.bind(call.at("args"));
        std::string key;
        if (cache && !(n.callbacks & Infer)) {
            Key k;
            k.add(n.op);
            k.add(n.args.dump());
            k.add(xs);
            key = k.take();
            if (auto it = inferred.find(key); it != inferred.end()) {
                n.logical = it->second;
                ++m.stats.infer.hits;
            }
        }
        if (!n.logical) {
            InferContext c{s, n.args, xs};
            m.stats.infer.run(n.callbacks & Infer);
            auto result = n.rule->infer(c);
            complete(result, c);
            n.logical = std::make_shared<const LogicalResult>(std::move(result));
            if (!key.empty()) inferred.emplace(std::move(key), n.logical);
        }
        for (auto& [slot, t] : n.logical->params) parameter(n, slot, t);
        auto emit = [&](const Ports<TensorSpec>& specs, Ports<std::string>& ports) {
            for (auto& [name, t] : specs) {
                std::string ref = "v" + std::to_string(m.tensors.size());
                if (&ports == &n.outputs) {
                    auto wire = n.path + ":" + std::to_string(ports.size());
                    CM_CHECK(wires.emplace(wire, ref).second, "duplicate wire ", wire);
                }
                ports[name] = ref;
                n.results.push_back({m.tensors.size()});
                value(ref, {t, NodeId{m.nodes.size()}});
            }
        };
        emit(n.logical->outputs, n.outputs);
        emit(n.logical->aux, n.aux);
    }

    void translate(Json& obj) const {
        if (obj.is_string())
            obj = wires.at(obj.get_ref<const std::string&>());
        else if (obj.is_structured()) {
            for (auto& [key, v] : obj.items())
                if (key != "$record") translate(v);
        }
    }
};
} // namespace

Model ModelIRBuilder::build(Json program, Json inputs, const GradientTargets& goals, Json symbols,
                            Json arguments, bool cache) const {
    auto model = std::make_shared<ModelIR>();
    auto& m = *model;
    m.entry = program.at("entry");
    m.inputs = program.at("inputs").get<Names>();
    m.exports = program.at("exports").get<Names>();
    m.flows = std::move(program.at("flows"));
    m.records = std::move(program.at("records"));
    m.outputs = std::move(program.at("outputs"));
    m.communications = std::move(program.at("communications"));
    m.arguments = std::move(arguments);
    m.symbols = std::move(symbols);
    m.input_specs = std::move(inputs);
    Build build{m};
    build.inputs();
    auto& calls = program.at("operators");
    CM_CHECK(calls.is_array(), "expected ordered operator calls");
    m.nodes.reserve(calls.size());
    for (auto& call : calls) {
        Node n;
        n.id = "n" + std::to_string(m.nodes.size());
        n.path = call.at("path");
        n.op = call.at("op");
        n.line = call.at("line");
        n.layer = m.flows.at(n.path.substr(0, n.path.rfind('/'))).at("layer");
        static_cast<Definition&>(n) = registry.lookup(n.op);
        at_node(n, [&] { build.bind(n, call, cache); });
        m.nodes.push_back(std::move(n));
    }
    for (auto& flow : m.flows)
        for (auto key : {"wires", "inputs", "outputs"}) build.translate(flow.at(key));
    build.translate(m.outputs);
    differentiate(m, goals, cache);
    return model;
}

} // namespace costmodel::flow
