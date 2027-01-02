#include "common/inputs.hpp"
#include "ir/key.hpp"
#include "ir/validation.hpp"

#include <array>
#include <string_view>
#include <typeinfo>

namespace costmodel {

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
        CM_CHECK(!name.empty() && spec.contains("shape") && spec.at("shape").is_array(),
                 "invalid shape at ", name);
        for (const auto& dim : spec.at("shape")) {
            CM_CHECK(!dim.is_string() || symbols.contains(dim.get_ref<const std::string&>()),
                     "unbound dimension ", dim, " at ", name);
            const auto& value = dim.is_string() ? symbols.at(dim.get_ref<const std::string&>()) : dim;
            CM_CHECK(value.is_number_integer() &&
                         (!value.is_number_unsigned() || value.get<Index>() <= Index(INT64_MAX)) &&
                         value.get<flow::Int>() > 0,
                     "invalid dimension at ", name);
        }
        for (auto flag : {"batch", "sequence_parallel"})
            CM_CHECK(!spec.contains(flag) || spec.at(flag).is_boolean(), "invalid ", flag, " at ", name);
        if (spec.contains("dtype")) {
            CM_CHECK(spec.at("dtype").is_string(), "invalid dtype at ", name);
            try {
                flow::bits(spec.at("dtype").get_ref<const std::string&>());
            } catch (const flow::Error& e) {
                CM_THROW(flow::Error, "invalid dtype at ", name, " ", e.what());
            }
        }
    }
}

namespace {

// A metadata port never supplies sequence capacity. Some masks, indices and
// routing tables are real reads but only guide the operator's data ports.
PortUse input_use(const flow::Definition& def, size_t i, PortUse next) {
    const auto& schema = *def.schema;
    const auto& op = schema.name;
    const auto& port = schema.inputs[i];
    // Includes zero-override aliases registered with the native Linear rule.
    const auto& rule = *def.rule;
    if (i == 0 && port == "X" && typeid(rule) == typeid(flow::Linear))
        return {.data = true, .feature = true};
    if (!def.builtin || schema.version != "1" || schema.implementation != op) return {.data = true};
    if (!schema.reverse.empty()) return next;

    static constexpr auto guided = std::to_array<std::string_view>({
        "FlashAttention", "PackedAttention", "IndexedAttention", "SparseAttention", "ApplyMask",
        "ImageRouter", "MaskImageGate", "ReplaceImages", "Select", "ApplyRoPE",
        "Dispatch", "Combine", "GroupedLinear"});
    // EngramHash disables the entire backward pass, so it has no nondiff list.
    if (flow::has(schema.metadata, static_cast<int>(i)) ||
        (op == "EngramHash" && i == 1 && port == "Mask") ||
        (flow::has(guided, op) && flow::has(schema.nondiff, port)))
        return {.auxiliary = true};

    // These rules constrain the last axis directly, even if the result changes
    // shape. Unary activations and aligned arithmetic inherit it from consumers.
    static constexpr auto features = std::to_array<std::string_view>({
        "QKV", "GroupLinear", "GroupedLinear", "MatMul", "RMSNorm", "LayerNorm", "GatedNorm",
        "Router", "ImageRouter", "PositionAdd", "DepthConv", "Conv2D", "BranchLinear", "LogDecay",
        "ExpandHC", "HCMixes", "HCPre", "HCPost", "HCMean", "WeightedMean", "Inject", "SignedRootGate",
        "BranchAdd", "ReplaceImages", "Split", "SplitQKV", "SplitAxes", "Concat", "Concat3",
        "FlattenHeads", "JoinAxes", "RoPE", "Sample",
        "ApplyRoPE", "SelfAttention", "FlashAttention", "PackedAttention", "SparseAttention",
        "IndexedAttention", "IndexScores", "WeightedScores", "GatedDeltaRule"});
    static constexpr auto preserves = std::to_array<std::string_view>({
        "Add", "Mul", "SiLU", "Sigmoid", "GELU", "Scale", "Clamp", "Softmax", "Quant",
        "Cast", "CastLike", "ApplyMask", "MaskImageGate", "CausalMask"});
    return {.data = true, .feature = flow::has(features, op) || (next.feature && flow::has(preserves, op))};
}

struct Ports {
    PortFacts uses;

    explicit Ports(const Json& outputs) {
        for (auto& ref : flow::flatten(outputs)) uses[ref].data = true;
    }

    void visit(const flow::Definition& def, const Names& inputs, const std::string& output) {
        CM_CHECK(owned(def.schema) && owned(def.rule), "missing operator definition");
        const auto& schema = *def.schema;
        CM_CHECK(inputs.size() == schema.inputs.size(), "invalid arity of ", schema.name);
        auto next = uses[output];
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i].empty()) continue;
            auto& use = uses[inputs[i]];
            auto current = input_use(def, i, next);
            use.auxiliary |= current.auxiliary;
            use.data |= current.data;
            use.feature |= current.feature;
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

} // namespace

PortFacts port_facts(const Json& program, const flow::Registry& registry) {
    Ports ports(program.at("outputs"));
    const auto& operators = program.at("operators");
    CM_CHECK(operators.is_array(), "missing operator list");
    for (auto it = operators.rbegin(); it != operators.rend(); ++it) {
        Names inputs;
        for (const auto& wire : it->at("inputs"))
            inputs.push_back(wire.is_null() ? "" : wire.get<std::string>());
        const auto& path = it->at("path").get_ref<const std::string&>();
        ports.visit(registry.lookup(it->at("op")), inputs, flow::output_wire(path, 0));
    }
    return ports.external(program.at("inputs").get<Names>());
}

PortFacts port_facts(const ModelIR& model) {
    Ports ports(model.outputs);
    for (auto it = model.nodes.rbegin(); it != model.nodes.rend(); ++it) {
        Names inputs;
        CM_CHECK(owned(it->schema) && it->inputs.size() == it->schema->inputs.size(),
                 "invalid input ports at ", it->path);
        for (const auto& name : it->schema->inputs) inputs.push_back(it->inputs.at(name));
        ports.visit(*it, inputs, it->outputs.empty() ? "" : it->outputs.begin()->second);
    }
    return ports.external(model.inputs);
}

std::optional<std::pair<Index, Index>> check_ports(const flow::LogicalInput& input,
                                                    const PortFacts& facts, const BatchFacts* lengths) {
    using flow::json_text::operator==;
    const auto sequence = flow::json_text::equal_to("S");
    check_specs(input);
    CM_CHECK_EQ(facts.size(), input.inputs.size(), "input names must match the entry signature");
    using Axes = std::pair<flow::Int, std::optional<flow::Int>>;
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
        if (spec.contains("batch_axis") || spec.contains("sequence_axis")) {
            const auto [batch, seq] = flow::input_axes(spec);
            if (highest < 4) top.clear();
            highest = 4;
            Axes axes{batch, seq};
            if (seq < 0 && !spec.contains("sequence_axis")) axes.second.reset();
            top.push_back({axes, batch < 0 ? 1 : Index(shape.at(batch)), seq < 0 ? 1 : Index(shape.at(seq))});
            continue;
        }
        bool batch = spec.value("batch", true);
        bool batched = batch && (dims.size() >= 3 ||
                                (dims.size() == 2 && (dims[0] == "B" || dims[1] == "S" ||
                                                      !flow::floating(spec.value("dtype", "bf16")))));
        auto symbol = std::find_if(dims.begin(), dims.end(), sequence);
        bool symbolic = symbol != dims.end();
        size_t axis = symbolic ? size_t(symbol - dims.begin()) : size_t(batched);
        bool feature = use.feature && axis + 1 == shape.size();
        CM_CHECK(!symbolic || (std::find_if(symbol + 1, dims.end(), sequence) == dims.end() &&
                               !(batched && axis == 0) && !feature),
                 "invalid sequence axis S at ", name);
        int priority = 2 * int(batch) + int(symbolic);
        if (priority < highest) continue;
        if (priority > highest) top.clear();
        highest = priority;
        Axes axes{batched ? 0 : -1, feature ? std::nullopt : std::optional<flow::Int>(axis)};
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
    if (lengths->packed) return {};
    std::optional<Axes> meaning;
    for (const auto& c : top) {
        if (c.count != lengths->count || c.limit < lengths->maximum) continue;
        CM_CHECK(!meaning || *meaning == c.axes, "ambiguous sequence axis");
        meaning = c.axes;
    }
    CM_CHECK(meaning, "sequence lengths exceed input dimensions");
    return {};
}

void validate_batch(ValidatedInputs& result, const Microbatch& batch) {
    auto& input = result.logical.emplace_back(batch.inputs, batch.symbols);
    try {
        check_specs(input);
        CM_CHECK(!batch.sequence_lengths.empty(), "missing sequence lengths");
        Index total = 0, maximum = 0;
        for (Index n : batch.sequence_lengths) {
            CM_CHECK(n, "invalid sequence length");
            total = count_sum(total, n);
            maximum = std::max(maximum, n);
        }
        LengthReads::add("walk", batch.sequence_lengths.size());
        CM_CHECK(batch.format == "Padded" || batch.format == "Packed", "unknown microbatch format ", batch.format);
        CM_CHECK(batch.format == "Packed" || batch.effective_tokens <= total, "invalid effective_tokens");
        result.tokens_per_step = count_sum(result.tokens_per_step, batch.effective_tokens);
        result.batches.push_back({flow::input_key(batch.inputs, batch.symbols),
                                  batch.sequence_lengths.size(), maximum, total, batch.effective_tokens,
                                  batch.format == "Packed"});
    } catch (const flow::Error& e) {
        CM_THROW(flow::Error, "microbatch ", result.batches.size(), " ", e.what());
    }
}

ValidatedInputs validate_inputs(const Workload& workload) {
    ValidatedInputs result;
    CM_CHECK(!workload.microbatches.empty(), "missing microbatches");
    for (const auto& batch : workload.microbatches) validate_batch(result, batch);
    return result;
}

static void match_bindings(const ValidatedInputs& inputs, const flow::ModelSet& models) {
    CM_CHECK(!models.models.empty() && inputs.logical.size() == models.by_microbatch.size() &&
                 inputs.batches.size() == inputs.logical.size(), "invalid model mapping");
    std::vector<std::string> keys;
    std::vector<PortFacts> uses;
    for (const auto& model : models.models) {
        keys.push_back(flow::input_key(model->input_specs, model->symbols));
        uses.push_back(port_facts(*model));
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

// Standalone search and compilation can receive an independently assembled set.
// The real request builder already checks these declarations as it builds.
void match_inputs(const ValidatedInputs& inputs, const flow::ModelSet& models) {
    flow::LogicalCalls calls;
    for (const auto& model : models.models) calls.prebuilt(model);
    match_bindings(inputs, models);
}

void prepare_models(const PredictRequest& request, const flow::Registry& registry, RequestContext& ctx) {
    CM_CHECK(owned(request.workload), "missing workload or ownership");
    for (const auto& model : request.models) CM_CHECK(owned(model), "missing prebuilt model or ownership");
    // The real assembler can already have validated the exact immutable
    // workload while checking its ports. Independent native entry points
    // start without that owner and must always collect their own facts.
    if (!original(ctx.validated_workload, request.workload)) {
        ctx.validated_workload.reset();
        ctx.inputs = validate_inputs(*request.workload);
    }
    ctx.models = flow::ModelIRBuilder(registry).build_many(request.program, ctx.inputs.logical, request.goals,
                                                           request.arguments, request.models, request.cache);
    match_bindings(ctx.inputs, ctx.models);
    ctx.validated_workload = request.workload;
}

} // namespace costmodel
