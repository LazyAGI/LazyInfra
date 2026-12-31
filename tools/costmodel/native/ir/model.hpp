#pragma once

#include <unordered_map>
#include <limits>

#include "ops/registry.hpp"

namespace costmodel::flow {

struct Counter {
    Int calls = 0, hits = 0, callbacks = 0;
    void run(bool python) {
        ++calls;
        callbacks += python;
    }
};
struct Stats {
    Counter infer, backward, partition, workload;
    Json report() const;
};

template <class Tag> struct Id {
    static constexpr size_t absent = std::numeric_limits<size_t>::max();
    size_t index = absent;
    explicit operator bool() const { return index != absent; }
    auto operator<=>(const Id&) const = default;
};
using NodeId = Id<struct Node>;
using ValueId = Id<struct Value>;
using ParameterId = Id<struct Parameter>;

struct GradientTargets {
    std::optional<Names> targets;
    Names inputs, freeze, stop;
    Json portable() const;
    static GradientTargets from_training(const Json&);
    bool operator==(const GradientTargets&) const = default;
};

struct Node : Definition {
    std::string id, path, op, layer;
    Int line;
    Json args;
    Ports<std::string> inputs, outputs, params, aux;
    std::shared_ptr<const LogicalResult> logical;
    std::shared_ptr<const BackwardResult> backward;
    Id<LogicalResult> logical_id;
    Id<BackwardResult> backward_id;
    Names need, dy;
    std::vector<std::optional<ValueId>> sources;
    std::vector<ParameterId> weights;
    std::vector<ValueId> results;
    std::vector<Names> forward_reads;
    Phase forward;
};

struct Value {
    TensorSpec spec;
    std::optional<NodeId> producer;
    bool batch = true, sequence_parallel = false;
};

struct Parameter {
    TensorSpec spec;
    std::string owner, slot;
    Json share;
    Int version;
    std::optional<Int> remat_axis;
};

struct ModelIR {
    std::string entry;
    std::vector<Node> nodes;
    std::vector<Value> tensors;
    Names inputs, seeds, exports, owners;
    Json flows, outputs, communications;
    GradientTargets goals;
    std::map<std::string, Parameter> parameters;
    Json records, arguments, symbols, input_specs;
    Stats stats;
    std::unordered_map<std::string, ValueId> ids;
    const Value& value(const std::string& ref) const { return tensors.at(ids.at(ref).index); }
    const TensorSpec& spec(const std::string& ref) const { return value(ref).spec; }
    Json portable(bool include_autograd = true) const;
    Json adjoints() const;
    std::shared_ptr<const ModelIR> with_goals(const GradientTargets&, bool cache) const;
};

Names flatten(const Json& outputs);
Ports<TensorSpec> logical_inputs(const ModelIR&, const Node&);
void differentiate(ModelIR&, const GradientTargets&, bool cache);
void finalize(Node&);

template <class F> decltype(auto) at_node(const Node& node, F&& action) {
    try {
        return action();
    } catch (const ShapeError& e) {
        CM_THROW(ShapeError, node.path, " (line ", node.line, ", ", node.op, "): ", e.what());
    } catch (const Error& e) {
        CM_THROW(Error, node.path, " (line ", node.line, ", ", node.op, "): ", e.what());
    } catch (const std::out_of_range& e) {
        CM_THROW(ShapeError, node.path, " (line ", node.line, ", ", node.op, "): ", e.what());
    } catch (const Json::exception& e) {
        CM_THROW(Error, node.path, " (line ", node.line, ", ", node.op, "): ", e.what());
    }
}
using Model = std::shared_ptr<const ModelIR>;

class ModelIRBuilder {
    const Registry& registry;

public:
    explicit ModelIRBuilder(const Registry& registry) : registry(registry) {}
    ModelIRBuilder(Registry&&) = delete;
    Model build(Json program, Json inputs, const GradientTargets& goals = {}, Json symbols = Json::object(),
                Json arguments = Json::object(), bool cache = true) const;
    Model load(Json stored, std::optional<GradientTargets> goals = {}, bool cache = true) const;
};

} // namespace costmodel::flow
