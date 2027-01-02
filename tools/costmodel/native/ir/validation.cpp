#include "ir/validation.hpp"

#include "common/value_identity.hpp"
#include "ir/difference.hpp"
#include "ir/key.hpp"

namespace costmodel::flow {
namespace {

bool same_schema(const Schema& x, const Schema& y) {
    return x.name == y.name && x.version == y.version && x.implementation == y.implementation &&
           x.inputs == y.inputs && x.outputs == y.outputs && x.nondiff == y.nondiff &&
           x.metadata == y.metadata && x.optional == y.optional && x.primary == y.primary &&
           x.group == y.group && x.parallel_axis == y.parallel_axis && x.reverse == y.reverse &&
           x.estimate == y.estimate && x.collective_forward == y.collective_forward &&
           x.collective_backward == y.collective_backward && x.no_grad == y.no_grad &&
           x.requires_rng == y.requires_rng && x.accepts_partial == y.accepts_partial &&
           x.conditional_aux == y.conditional_aux && x.remat_axis == y.remat_axis &&
           x.fused_backward == y.fused_backward && x.gather_group == y.gather_group &&
           same_json(x.options, y.options);
}

} // namespace

bool same_definition(const Definition& x, const Definition& y) {
    if (!owned(x.schema) || !owned(y.schema) || !owned(x.rule) || !owned(y.rule) ||
        x.builtin != y.builtin || x.callbacks != y.callbacks)
        return false;
    if (!x.builtin && !original(x.rule, y.rule)) return false;
    if (x.schema != y.schema && !same_schema(*x.schema, *y.schema)) return false;
    if (x.components == y.components) return true;
    if (!owned(x.components) || !owned(y.components)) return false;
    return std::ranges::equal(*x.components, *y.components, [](const Component& a, const Component& b) {
        return a.capability == b.capability && same_json(a.parameters, b.parameters);
    });
}

void LogicalCalls::check_network(const Model& graph) {
    if (!reference) {
        reference = graph;
        return;
    }
    if (graph == reference) return;
    const auto& a = *reference;
    const auto& b = *graph;
    CM_CHECK(a.entry == b.entry && a.inputs == b.inputs && a.seeds == b.seeds && a.exports == b.exports &&
                 a.owners == b.owners && a.goals == b.goals && a.nodes.size() == b.nodes.size() &&
                 same_json(a.flows, b.flows) && same_json(a.records, b.records) &&
                 same_json(a.outputs, b.outputs) && same_json(a.communications, b.communications) &&
                 same_json(a.arguments, b.arguments),
             "different ModelIR definition at model ", model);
    CM_CHECK(a.parameters == b.parameters, "different ModelIR at model ", model,
             ": inconsistent microbatch parameters");
    for (const auto& [id, parameter] : a.parameters)
        CM_CHECK(same_json(parameter.share, b.parameters.at(id).share),
                 "different parameter owner at model ", model, " ", id);
    for (size_t i = 0; i < a.nodes.size(); ++i) {
        const auto& x = a.nodes[i];
        const auto& y = b.nodes[i];
        CM_CHECK(x.path == y.path && x.op == y.op && x.layer == y.layer && x.line == y.line &&
                     x.inputs == y.inputs && x.outputs == y.outputs && x.params == y.params && x.aux == y.aux &&
                     same_definition(x, y) && same_json(x.args, y.args),
                 "different ModelIR at model ", model, " node ", i, " ", x.path);
    }
}

void LogicalCalls::infer(const Node& node, const Ports<TensorSpec>& inputs) {
    if (!(node.callbacks & (Infer | Backward))) return;
    CM_CHECK(owned(node.logical), "missing logical result at ", node.path);
    auto [prior, first] = inferred.try_emplace(logical_key(node, inputs), node.logical, model, node.path);
    CM_CHECK(first || *prior->second.result == *node.logical, "inconsistent infer at model ", model,
             " ", node.path, ", first at model ", prior->second.model, " ", prior->second.path,
             ", ", difference(*prior->second.result, *node.logical));
}

void LogicalCalls::backward(const Node& node, const Ports<TensorSpec>& inputs,
                            const std::shared_ptr<const BackwardResult>& result) {
    CM_CHECK(owned(result), "missing backward result at ", node.path);
    Key key;
    key.add(logical_key(node, inputs));
    key.add(node.need);
    key.add(node.dy);
    auto [prior, first] = gradients.try_emplace(key.take(), result, model, node.path);
    CM_CHECK(first || *prior->second.result == *result, "inconsistent backward at model ", model,
             " ", node.path, ", first at model ", prior->second.model, " ", prior->second.path,
             ", ", difference(*prior->second.result, *result));
}

void LogicalCalls::prebuilt(const Model& graph) {
    CM_CHECK(owned(graph), "missing model or ownership");
    check_model(*graph);
    check_network(graph);
    for (const auto& node : graph->nodes) {
        if (!(node.callbacks & (Infer | Backward))) continue;
        CM_CHECK(owned(node.schema) && owned(node.rule), "missing operator definition at ", node.path);
        infer(node, logical_inputs(*graph, node));
    }
    for (auto it = graph->nodes.rbegin(); it != graph->nodes.rend(); ++it)
        if ((it->callbacks & Backward) && !it->need.empty())
            backward(*it, logical_inputs(*graph, *it), it->backward);
    ++model;
}

void LogicalCalls::built(const Model& graph) {
    check_network(graph);
    ++model;
}

} // namespace costmodel::flow
