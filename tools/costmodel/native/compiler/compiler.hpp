#pragma once

#include "ir/model.hpp"

namespace costmodel::flow {

using LocalId = Id<struct LocalValue>;
using StepId = Id<struct LocalPhase>;
using AllocationId = Id<struct LocalStorage>;

enum class Origin { Pending, Input, Parameter, Seed, Phase };
enum class Period { Forward, Recompute, Backward, Wgrad };
enum class UseKind { Read, Alias, Spec };

const char* period_name(Period);

struct LocalUse {
    StepId phase;
    std::string port;
    UseKind kind;
    NodeId node;  // Metadata uses refer to a node instead of a phase.
};

struct LocalValue {
    std::string name;
    LocalTensorSpec spec;
    Shape local, strides;
    Int elements = 0, bytes = 0, offset = 0;
    Origin origin = Origin::Pending;
    StepId producer;
    AllocationId storage;
    LocalId alias_of, parameter, gradient_of, gradient, replay_of, replay;
    std::vector<LocalUse> uses;
};

struct LocalStorage {
    LocalId owner;
    Int capacity, stage, version = 0;
};

struct LocalAccess {
    std::string port;
    LocalId ref;
    Int count;
    std::string region;
    Int elements, bytes, padding_bytes = 0;
};

struct LocalPhase {
    std::string owner, name;
    Period period;
    NodeId node;
    std::vector<LocalAccess> reads, writes;
    std::vector<std::pair<LocalId, LocalId>> aliases;
    std::vector<LocalId> dependencies;
    Compute compute;
    std::string estimate;
    Int workspace = 0, stage = 0, read_bytes = 0, write_bytes = 0;
    Transfer comm;
    Int send_bytes = 0, comm_scratch_bytes = 0;

    std::string id() const { return owner + "/" + name; }
    bool barrier() const { return send_bytes && comm.kind != "SendRecv"; }
};

struct LocalNode {
    Int stage;
    Ports<LocalId> ports;
    std::vector<StepId> phases;
};

struct Restoration {
    LocalId ref;
    std::string scope, epoch;
};

struct LocalParameter {
    LocalId resident, compute;
    std::string group;
    std::optional<Int> axis;
    LocalTensorSpec operand;
    Int degree, payload_bytes, optimizer_elements;
    bool needs_gradient, trainable, retain;
    std::vector<Restoration> restorations;
    std::vector<LocalId> copies;
};

struct Policy {
    std::string role, kind, group, period;
    auto operator<=>(const Policy&) const = default;
};

using PolicySites = std::map<Policy, std::vector<StepId>>;

struct StaticIR {
    std::shared_ptr<const ModelIR> model;
    Mesh mesh;
    Json training;
    Stats stats;
    // Local node order matches the immutable model's topological order.
    std::vector<LocalNode> nodes;
    std::vector<LocalValue> values;
    std::vector<LocalStorage> storage;
    std::vector<LocalPhase> phases;
    std::vector<LocalParameter> parameters;
    PolicySites policies;

    const LocalValue& value(LocalId id) const { return values.at(id.index); }
    const LocalPhase& phase(StepId id) const { return phases.at(id.index); }
    Json summary() const;
    Json portable() const { return encode(nullptr); }
    std::string dump() const;

private:
    Json encode(std::string* stream) const;
    Json summarize(Json* details) const;
};

std::shared_ptr<const StaticIR> distribute(std::shared_ptr<const ModelIR> model, const Mesh& mesh,
                                           const Json& training, bool cache = true);

}  // namespace costmodel::flow
