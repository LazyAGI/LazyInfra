#include "common/inputs.hpp"
#include "ir/key.hpp"

namespace costmodel {
namespace {

using flow::Json;
using flow::ModelIR;
using flow::Names;

void check_specs(const flow::LogicalInput& input) {
    const auto& [specs, symbols] = input;
    CM_CHECK(specs.is_object() && !specs.empty() && symbols.is_object(), "missing logical inputs");
    for (const auto& [key, bound] : symbols.items()) {
        CM_CHECK(!key.empty() && bound.is_number_integer() &&
                     (!bound.is_number_unsigned() || bound.get<Index>() <= Index(INT64_MAX)),
                 "invalid symbol ", key);
    }
    for (const auto& [name, spec] : specs.items()) {
        CM_CHECK(!name.empty() && spec.is_object() && spec.at("shape").is_array(), "invalid input ", name);
        for (const auto& dim : spec.at("shape")) {
            const auto& value = dim.is_string() ? symbols.at(dim.get_ref<const std::string&>()) : dim;
            CM_CHECK(value.is_number_integer() && value.get<flow::Int>() > 0, "invalid dimension at ", name);
        }
        for (auto flag : {"batch", "sequence_parallel"})
            CM_CHECK(!spec.contains(flag) || spec.at(flag).is_boolean(), "invalid ", flag, " at ", name);
        flow::bits(spec.value("dtype", "bf16"));
    }
}

// Walk backwards through shape-preserving operations. Only uses on declared built-in
// ports can exclude an input from sequence inference.
struct Ports {
    PortFacts uses;

    void visit(const flow::Definition& def, const Names& inputs, const std::string& output) {
        CM_CHECK(owned(def.schema) && owned(def.rule), "missing operator definition");
        const auto& schema = *def.schema;
        CM_CHECK(inputs.size() == schema.inputs.size(), "invalid arity of ", schema.name);
        auto& op = schema.name;
        bool builtin = def.builtin && schema.version == "1" && schema.implementation == op;
        bool projection = builtin && (op == "Linear" || op == "GroupedLinear" || op == "RMSNorm" ||
                          op == "UpProj" || op == "DownProj" || op == "OutProj" || op == "LMHead" ||
                          op == "LayerNorm" || op == "QKV");
        bool preserves = builtin && (op == "Add" || op == "SiLU" || op == "Sigmoid" || op == "GELU" ||
                         op == "Scale" || op == "Clamp" || op == "g" || op == "f" || op == "NoOp");
        auto next = uses[output];
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i].empty()) continue;
            auto& use = uses[inputs[i]];
            bool auxiliary = builtin && ((op == "FlashAttention" && i == 3 && schema.inputs[i] == "Mask") ||
                                         (op == "PackedAttention" && i >= 3));
            use.auxiliary |= auxiliary;
            use.data |= !auxiliary;
            use.feature |= (projection && schema.inputs[i] == "X") || (preserves && next.feature);
        }
    }

    PortFacts external(const Names& names) {
        PortFacts result;
        for (auto& name : names)
            CM_CHECK(name.starts_with('@') && result.emplace(name.substr(1), uses[name]).second,
                     "invalid or duplicate input ", name);
        return result;
    }
};

void same_network(const ModelIR& a, const ModelIR& b, size_t index) {
    CM_CHECK(a.entry == b.entry && a.inputs == b.inputs && a.seeds == b.seeds && a.exports == b.exports &&
                 a.owners == b.owners && a.goals == b.goals && a.nodes.size() == b.nodes.size() &&
                 same_json(a.flows, b.flows) && same_json(a.records, b.records) &&
                 same_json(a.outputs, b.outputs) && same_json(a.communications, b.communications) &&
                 same_json(a.arguments, b.arguments) && a.parameters == b.parameters,
             "different ModelIR definition at model ", index);
    for (const auto& [id, parameter] : a.parameters)
        CM_CHECK(same_json(parameter.share, b.parameters.at(id).share),
                 "different parameter owner at model ", index, " ", id);
    for (size_t i = 0; i < a.nodes.size(); ++i) {
        const auto& x = a.nodes[i];
        const auto& y = b.nodes[i];
        CM_CHECK(x.path == y.path && x.op == y.op && x.layer == y.layer && x.line == y.line &&
                     x.inputs == y.inputs && x.outputs == y.outputs && x.params == y.params && x.aux == y.aux &&
                     x.builtin == y.builtin && (x.builtin || original(x.rule, y.rule)) &&
                     x.schema->version == y.schema->version &&
                     x.schema->implementation == y.schema->implementation && same_json(x.args, y.args),
                 "different ModelIR at model ", index, " node ", i, " ", x.path);
    }
}

// Non-cacheable custom calls still have to agree for identical arguments.
struct LogicalCalls {
    std::unordered_map<std::string, const flow::LogicalResult*> inferred;
    std::unordered_map<std::string, const flow::BackwardResult*> backward;

    void check(const ModelIR& model) {
        for (const auto& node : model.nodes) {
            if (!(node.callbacks & (flow::Infer | flow::Backward))) continue;
            auto key = flow::logical_key(node, flow::logical_inputs(model, node));
            auto [prior, first] = inferred.try_emplace(key, node.logical.get());
            CM_CHECK(first || *prior->second == *node.logical, "inconsistent infer at ", node.path);
            if (!(node.callbacks & flow::Backward) || node.need.empty()) continue;
            flow::Key full;
            full.add(key);
            full.add(node.need);
            full.add(node.dy);
            auto [old, initial] = backward.try_emplace(full.take(), node.backward.get());
            CM_CHECK(initial || *old->second == *node.backward, "inconsistent backward at ", node.path);
        }
    }
};

} // namespace

PortFacts port_facts(const Json& program, const flow::Registry& registry) {
    Ports ports;
    const auto& operators = program.at("operators");
    CM_CHECK(operators.is_array(), "missing operator list");
    for (auto it = operators.rbegin(); it != operators.rend(); ++it) {
        Names inputs;
        for (const auto& wire : it->at("inputs"))
            inputs.push_back(wire.is_null() ? "" : wire.get<std::string>());
        ports.visit(registry.lookup(it->at("op")), inputs, it->at("path").get<std::string>() + ":0");
    }
    for (auto& ref : flow::flatten(program.at("outputs"))) ports.uses[ref].data = true;
    return ports.external(program.at("inputs").get<Names>());
}

PortFacts port_facts(const ModelIR& model) {
    Ports ports;
    for (auto it = model.nodes.rbegin(); it != model.nodes.rend(); ++it) {
        Names inputs;
        for (auto& [name, wire] : it->inputs) inputs.push_back(wire);
        ports.visit(*it, inputs, it->outputs.empty() ? "" : it->outputs.begin()->second);
    }
    for (auto& ref : flow::flatten(model.outputs)) ports.uses[ref].data = true;
    return ports.external(model.inputs);
}

std::optional<std::pair<Index, Index>> check_ports(const flow::LogicalInput& input,
                                                    const PortFacts& facts, const BatchFacts* lengths) {
    check_specs(input);
    CM_CHECK_EQ(facts.size(), input.inputs.size(), "input names must match the entry signature");
    using Axes = std::pair<bool, std::optional<size_t>>;
    struct Choice {
        Axes axes;
        Index count, limit;
    };
    int highest = -1;
    std::vector<Choice> top;
    for (const auto& [name, use] : facts) {
        CM_CHECK(input.inputs.contains(name), "missing external port ", name);
        const auto& spec = input.inputs.at(name);
        const auto& dims = spec.at("shape");
        const auto shape = flow::read_shape(dims, input.symbols);
        if ((use.auxiliary && !use.data) || shape.empty()) continue;
        bool batch = spec.value("batch", true);
        bool batched = batch && (dims.size() >= 3 ||
                                (dims.size() == 2 && (dims[0] == "B" || dims[1] == "S" ||
                                                      !flow::floating(spec.value("dtype", "bf16")))));
        auto symbol = std::find(dims.begin(), dims.end(), "S");
        bool symbolic = symbol != dims.end();
        size_t axis = symbolic ? size_t(symbol - dims.begin()) : size_t(batched);
        bool feature = use.feature && axis + 1 == shape.size();
        CM_CHECK(!symbolic || (std::find(symbol + 1, dims.end(), "S") == dims.end() &&
                               !(batched && axis == 0) && !feature),
                 "invalid sequence axis S at ", name);
        int priority = 2 * int(batch) + int(symbolic);
        if (priority < highest) continue;
        if (priority > highest) top.clear();
        highest = priority;
        Axes axes{batched, feature ? std::nullopt : std::optional<size_t>(axis)};
        top.push_back({axes, batched ? Index(shape[0]) : 1, feature ? 1 : Index(shape.at(axis))});
    }
    CM_CHECK(!top.empty(), "missing sequence input");
    if (!lengths) {
        const auto& first = top.front();
        for (const auto& c : top)
            CM_CHECK(c.axes.second && c.axes == first.axes && c.count == first.count &&
                         c.limit == first.limit, "ambiguous token dimensions, specify sequence_lengths");
        return std::pair{first.count, first.limit};
    }
    std::optional<Axes> meaning;
    for (const auto& c : top) {
        if (c.count != lengths->count || c.limit < lengths->maximum) continue;
        CM_CHECK(!meaning || *meaning == c.axes, "ambiguous sequence axis");
        meaning = c.axes;
    }
    CM_CHECK(meaning, "sequence lengths exceed input dimensions");
    return {};
}

ValidatedInputs validate_inputs(const Workload& workload) {
    ValidatedInputs result;
    CM_CHECK(!workload.microbatches.empty(), "missing microbatches");
    for (const auto& batch : workload.microbatches) {
        auto& input = result.logical.emplace_back(batch.inputs, batch.symbols);
        check_specs(input);
        CM_CHECK(!batch.sequence_lengths.empty(), "missing sequence lengths");
        Index total = 0, maximum = 0;
        for (Index n : batch.sequence_lengths) {
            CM_CHECK(n, "invalid sequence length");
            total = count_sum(total, n);
            maximum = std::max(maximum, n);
        }
        CM_CHECK(batch.effective_tokens <= total, "invalid effective_tokens");
        result.tokens_per_step = count_sum(result.tokens_per_step, batch.effective_tokens);
        result.batches.push_back({flow::input_key(batch.inputs, batch.symbols),
                                  batch.sequence_lengths.size(), maximum, total, batch.effective_tokens});
    }
    return result;
}

void match_inputs(const ValidatedInputs& inputs, const flow::ModelSet& models) {
    CM_CHECK(!models.models.empty() && inputs.logical.size() == models.by_microbatch.size() &&
                 inputs.batches.size() == inputs.logical.size(), "invalid model mapping");
    std::vector<std::string> keys;
    std::vector<PortFacts> uses;
    LogicalCalls calls;
    for (const auto& model : models.models) {
        CM_CHECK(owned(model), "missing model or ownership");
        flow::check_model(*model);
        keys.push_back(flow::input_key(model->input_specs, model->symbols));
        uses.push_back(port_facts(*model));
        if (keys.size() > 1) same_network(*models.models.front(), *model, keys.size() - 1);
        calls.check(*model);
        for (auto& ref : model->inputs) {
            const auto& bound = model->value(ref);
            auto expected = flow::input_value(*model, ref);
            CM_CHECK(bound.spec == expected.spec && bound.batch == expected.batch &&
                         bound.sequence_parallel == expected.sequence_parallel,
                     "incorrect binding of ", ref, " in model ", keys.size() - 1);
        }
    }
    std::vector<bool> covered(keys.size());
    for (size_t i = 0; i < models.by_microbatch.size(); ++i) {
        size_t j = models.by_microbatch[i];
        CM_CHECK(j < keys.size() && keys[j] == inputs.batches[i].key,
                 "mismatched input key at microbatch ", i, " model ", j);
        try {
            check_ports(inputs.logical[i], uses[j], &inputs.batches[i]);
        } catch (const flow::Error& e) {
            CM_THROW(flow::Error, "microbatch ", i, " model ", j, " ", e.what());
        }
        covered[j] = true;
    }
    CM_CHECK(std::ranges::all_of(covered, [](bool used) { return used; }), "unused model");
}

void prepare_models(const PredictRequest& request, const flow::Registry& registry, RequestContext& ctx) {
    CM_CHECK(owned(request.workload), "missing workload or ownership");
    for (const auto& model : request.models) CM_CHECK(owned(model), "missing prebuilt model or ownership");
    ctx.inputs = validate_inputs(*request.workload);
    ctx.models = flow::ModelIRBuilder(registry).build_many(request.program, ctx.inputs.logical, request.goals,
                                                           request.arguments, request.models, request.cache);
    match_inputs(ctx.inputs, ctx.models);
    ctx.validated_workload = request.workload.get();
}

} // namespace costmodel
