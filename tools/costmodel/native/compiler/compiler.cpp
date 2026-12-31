#include "compiler/passes.hpp"

#include <future>
#include <thread>

namespace costmodel::flow {

NameSet selection(const Json& training, const std::string& option) {
    NameSet names;
    if (!training.contains(option)) return names;
    const auto& requested = training.at(option);
    CM_CHECK(requested.is_array(), option, " expects a list of names");
    for (const auto& item : requested) {
        CM_CHECK(item.is_string(), option, " expects a list of names");
        names.insert(item.get<std::string>());
    }
    return names;
}

static void bind_inputs(PartitionedIRBuilder& builder) {
    const auto& model = *builder.graph().model;
    const auto& mesh = builder.graph().mesh;
    for (const auto& key : model.inputs) {
        const auto& input = model.value(key);
        LocalTensorSpec spec{input.spec};
        if (input.batch) {
            for (const auto& g : mesh.data_axes()) {
                if (mesh.degree(g) > 1) spec.layout[g] = "S0";
            }
        }
        if (mesh.sequence() && input.sequence_parallel) {
            spec.layout["tp"] = spec.logical.shape.size() >= 3 ? "S1" : "S0";
        }
        builder.declare(key, std::move(spec), Origin::Input);
    }
}

static bool produced(const Phase& phase, const std::string& port) {
    if (phase.aliases.contains(port)) return true;
    return std::any_of(phase.writes.begin(), phase.writes.end(),
                       [&](const auto& a) { return a.ref == port && a.count; });
}

static std::shared_ptr<const Plan> forward(PartitionedIRBuilder& builder, Templates& templates,
                                           Weights& weights, NodeId id) {
    const auto& op = builder.graph().model->nodes.at(id.index);
    Bindings refs;
    Ports<LocalTensorSpec> inputs;
    for (const auto& [port, key] : op.inputs) {
        LocalId ref = key.empty() ? LocalId{} : builder.lookup(key);
        refs[port] = ref;
        if (ref) inputs[port] = builder.value(ref).spec;
    }
    auto plan = templates.bind(op, inputs);
    const auto& local = plan->local;
    for (const auto& [port, key] : op.params) {
        refs[port] = weights.register_owner(op, port, local.params.at(port));
    }
    for (const auto& [port, key] : op.outputs) {
        refs[port] = builder.declare(key, local.outputs.at(port));
    }
    for (const auto& [port, key] : op.aux) {
        if (produced(plan->forward, port)) refs[port] = builder.declare(key, local.aux.at(port));
    }
    Int stage = inputs.at(op.schema->inputs.at(0)).stage;
    weights.bind_reads(id, stage, plan->forward, refs, Period::Forward);
    builder.node(id, stage, std::move(refs));
    builder.emit(id, plan->forward, builder.graph().nodes.at(id.index).ports, Period::Forward);
    return plan;
}

std::shared_ptr<const PartitionedIR> partition(Model model, const Mesh& mesh, const Json& training, bool cache) {
    CM_CHECK(model && training.is_object(), "expected ModelIR and training options");
    mesh.check();
    Json options = training;
    auto defaults = GradientTargets{}.portable();
    auto goals = model->goals.portable();
    for (auto& [key, value] : goals.items()) {
        CM_CHECK(!training.contains(key) || training.at(key) == value,
                 "gradient targets changed, rebuild the logical graph");
        if (defaults.at(key) != value) options[key] = value;
    }
    PartitionedIRBuilder builder(model, mesh, options);
    Weights weights(builder);
    bind_inputs(builder);
    Stats stats;
    Templates templates(mesh, cache, stats);
    Plans plans;
    plans.reserve(model->nodes.size());
    for (const auto& op : model->nodes) {
        at_node(op, [&] { plans.push_back(forward(builder, templates, weights, NodeId{plans.size()})); });
    }
    for (const auto& key : flatten(model->outputs)) {
        for (const auto& [group, place] : builder.value(builder.lookup(key)).spec.layout) {
            CM_REQUIRE(PartitionError, place != "P", key, ": exported Partial on ", group,
                       ", declare a reduction");
        }
    }
    recompute(builder, weights, plans);
    bind_gradients(builder, weights, plans);
    return builder.publish(std::move(weights).finish(), stats);
}

std::vector<std::shared_ptr<const PartitionedIR>> partition_batch(Model model, const std::vector<Mesh>& meshes,
                                                              const Json& training, bool cache) {
    CM_CHECK(model, "expected ModelIR");
    std::vector<std::shared_ptr<const PartitionedIR>> results(meshes.size());
    // Keep stateful callbacks ordered. Bound simultaneous compiler scratch space.
    size_t workers = std::min<size_t>({meshes.size(), std::thread::hardware_concurrency(), 4});
    if (workers < 2 ||
        std::any_of(model->nodes.begin(), model->nodes.end(), [](auto& n) { return n.callbacks != 0; }))
        workers = 1;
    auto compile = [&](size_t first) {
        for (size_t i = first; i < meshes.size(); i += workers)
            results[i] = partition(model, meshes[i], training, cache);
    };
    std::vector<std::future<void>> tasks;
    for (size_t i = 1; i < workers; ++i) tasks.push_back(std::async(std::launch::async, compile, i));
    compile(0);
    for (auto& task : tasks) task.get();
    return results;
}

} // namespace costmodel::flow
