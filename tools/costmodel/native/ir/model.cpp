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
struct Wiring {
    std::unordered_map<std::string, std::string> wires;

    void translate(Json& obj) const {
        if (obj.is_string())
            obj = wires.at(obj.get_ref<const std::string&>());
        else if (obj.is_structured()) {
            for (auto& [key, v] : obj.items())
                if (key != "$record") translate(v);
        }
    }

    void resolve(Json& flows, Json& outputs) const {
        for (auto& flow : flows)
            for (auto key : {"wires", "inputs", "outputs"}) translate(flow.at(key));
        translate(outputs);
    }
};

struct Build : Wiring {
    explicit Build(ModelIR& model) : m(model) {}
    ModelIR& m;
    std::unordered_map<std::string, std::string> shared;
    std::map<std::pair<std::string, std::string>, std::string> owners;
    TemplatesByKey<LogicalResult> inferred;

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
        n.logical_id = inferred.resolve(logical_key(n, xs), n.logical, cache && !(n.callbacks & Infer),
                                        m.stats.infer, [&] {
                                            InferContext c{s, n.args, xs, n.schema};
                                            m.stats.infer.run(n.callbacks & Infer);
                                            auto result = n.rule->infer(c);
                                            complete(result, c);
                                            return std::make_shared<const LogicalResult>(std::move(result));
                                        });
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
    build.resolve(m.flows, m.outputs);
    differentiate(m, goals, cache);
    return model;
}

// Validate the definition once before mixing a supplied graph with newly built specs.
// Reconstruct only wire names. No inference, differentiation or IR serialization.
static void check_definition(const ModelIR& graph, const Json& program, const Registry& registry) {
    const auto& ops = program.at("operators");
    CM_CHECK(Json(graph.entry) == program.at("entry") && Json(graph.inputs) == program.at("inputs") &&
                 Json(graph.exports) == program.at("exports") &&
                 graph.communications == program.at("communications") &&
                 graph.records == program.at("records") && graph.nodes.size() == ops.size(),
             "ModelIR definition differs from program");
    Wiring binding;
    for (const auto& name : graph.inputs) binding.wires.emplace(name, name);
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        const auto& node = graph.nodes[i];
        const auto& call = ops.at(i);
        const auto schema = registry.lookup(node.op).schema;
        CM_CHECK(schema->version == node.schema->version &&
                     schema->implementation == node.schema->implementation,
                 node.path, ": incompatible rule for ", node.op);
        auto inputs = call.at("inputs");
        binding.translate(inputs);
        CM_CHECK(Json(node.path) == call.at("path") && Json(node.op) == call.at("op") &&
                     node.line == call.at("line") && node.schema->bind(call.at("args")) == node.args &&
                     inputs.size() == node.inputs.size(),
                 node.path, ": different ModelIR definition");
        for (size_t j = 0; j < inputs.size(); ++j) {
            const auto& ref = node.inputs.at(node.schema->inputs[j]);
            CM_CHECK(ref.empty() ? inputs[j].is_null() : inputs[j] == ref, node.path, ": different input ",
                     j);
        }
        for (size_t j = 0; j < node.schema->outputs.size(); ++j)
            binding.wires.emplace(node.path + ":" + std::to_string(j),
                                  node.outputs.at(node.schema->outputs[j]));
    }
    auto flows = program.at("flows"), outputs = program.at("outputs");
    binding.resolve(flows, outputs);
    CM_CHECK(graph.flows == flows && graph.outputs == outputs, "ModelIR wiring differs from program");
}

static void check_same_model(const ModelIR& a, const ModelIR& b) {
    CM_CHECK(a.entry == b.entry && a.inputs == b.inputs && a.exports == b.exports &&
                 a.communications == b.communications && a.records == b.records &&
                 a.flows == b.flows && a.outputs == b.outputs && a.nodes.size() == b.nodes.size(),
             "different ModelIR definitions in one request");
    for (size_t i = 0; i < a.nodes.size(); ++i) {
        const auto& x = a.nodes[i];
        const auto& y = b.nodes[i];
        CM_CHECK(x.path == y.path && x.line == y.line && x.op == y.op && x.args == y.args &&
                     x.inputs == y.inputs && x.outputs == y.outputs &&
                     x.schema->version == y.schema->version &&
                     x.schema->implementation == y.schema->implementation,
                 x.path, ": different ModelIR definitions in one request");
    }
}

ModelSet ModelIRBuilder::build_many(const Json& program, const std::vector<LogicalInput>& batches,
                                    const GradientTargets& goals, const Json& arguments,
                                    const std::vector<Model>& existing, bool cache) const {
    CM_CHECK(!batches.empty(), "missing microbatches");
    ModelSet graphs{{}, {}, cache};
    // The program, registry, arguments and targets are fixed for this request.
    for (const auto& graph : existing) {
        CM_CHECK(graph && graph->goals == goals && graph->arguments.dump() == arguments.dump(),
                 "ModelIR arguments or gradient targets differ from request");
        if (graph != existing.front()) check_same_model(*existing.front(), *graph);
    }
    if (!program.is_null() && !existing.empty()) check_definition(*existing.front(), program, registry);
    std::map<std::pair<std::string, std::string>, size_t> built;
    for (const auto& [inputs, symbols] : batches) {
        CM_CHECK(inputs.is_object() && symbols.is_object(), "missing logical inputs or symbols");
        auto key = std::pair{inputs.dump(), symbols.dump()};
        if (auto it = built.find(key); it != built.end()) {
            graphs.by_microbatch.push_back(it->second);
            continue;
        }
        Model model;
        for (const auto& graph : existing) {
            if (graph->input_specs.dump() == key.first && graph->symbols.dump() == key.second) {
                CM_CHECK(!model, "ambiguous prebuilt ModelIR for microbatch ", graphs.by_microbatch.size());
                model = graph;
            }
        }
        if (!model) {
            CM_CHECK(!program.is_null(), "missing ModelIR or definition for microbatch ",
                     graphs.by_microbatch.size());
            model = build(program, inputs, goals, symbols, arguments, cache);
        }
        if (cache && std::none_of(model->nodes.begin(), model->nodes.end(),
                                  [](const Node& n) { return n.callbacks != 0; }))
            built.emplace(std::move(key), graphs.models.size());
        graphs.by_microbatch.push_back(graphs.models.size());
        graphs.models.push_back(std::move(model));
    }
    return graphs;
}

} // namespace costmodel::flow
