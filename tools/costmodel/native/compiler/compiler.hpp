#pragma once

#include <mutex>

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
    bool operator==(const LocalUse&) const = default;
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
    bool operator==(const LocalValue&) const = default;
};

struct LocalStorage {
    LocalId owner;
    Int capacity, stage, version = 0;
    bool operator==(const LocalStorage&) const = default;
};

struct LocalAccess {
    std::string port;
    LocalId ref;
    Int count;
    std::string region;
    Int elements, bytes, padding_bytes = 0;
    bool operator==(const LocalAccess&) const = default;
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
    bool route_gather = false;
    bool communicates() const { return !comm.kind.empty() && comm.count > 0; }
    bool barrier() const { return communicates() && comm.bytes > 0 && comm.kind != "SendRecv"; }
    bool operator==(const LocalPhase&) const = default;
};

struct LocalNode {
    Int stage;
    Ports<LocalId> ports;
    std::vector<StepId> phases;
    bool operator==(const LocalNode&) const = default;
};

struct Restoration {
    LocalId ref;
    std::string scope, epoch;
    bool operator==(const Restoration&) const = default;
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
    bool operator==(const LocalParameter&) const = default;
};

struct Policy {
    std::string role, kind, group, period;
    auto operator<=>(const Policy&) const = default;
};

using PolicySites = std::map<Policy, std::vector<StepId>>;

struct PartitionedIR {
    PartitionedIR(Model model, Mesh mesh, Json training)
        : model(std::move(model)), mesh(mesh), training(std::move(training)) {}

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
    size_t phase_index(const std::string&) const;
    size_t value_index(const std::string&) const;
    bool operator==(const PartitionedIR&) const;
    const Json& summary() const;
    Json section(const std::string& key) const;
    Json portable() const { return encode(nullptr); }
    std::string dump() const;

private:
  Json encode(std::string* stream, std::string_view only = {}) const;
  Json summarize(Json* details) const;
  struct Queries {
      Queries() = default;
      Queries(const Queries&) {} // A graph copy starts with its own uninitialized caches.
      std::once_flag report, phase_names, value_names;
      Json summary;
      std::unordered_map<std::string, size_t> phases, values;
  };
  mutable Queries queries;
};

void check_policy(const Json&, const std::string& path);
Json effective_policy(const ModelIR&, Json policy);
std::shared_ptr<const PartitionedIR> partition_traced(Model, const Mesh&, const Json&, bool cache, Stats&);
std::shared_ptr<const PartitionedIR> partition(std::shared_ptr<const ModelIR> model, const Mesh& mesh,
                                           const Json& training, bool cache = true);

std::vector<std::shared_ptr<const PartitionedIR>> partition_batch(Model, const std::vector<Mesh>&,
                                                              const Json& training, bool cache = true);

using StaticIR = PartitionedIR;

inline auto distribute(Model model, const Mesh& mesh, const Json& training, bool cache = true) {
    return partition(std::move(model), mesh, training, cache);
}

inline auto distribute_batch(Model model, const std::vector<Mesh>& meshes, const Json& training, bool cache = true) {
    return partition_batch(std::move(model), meshes, training, cache);
}

}  // namespace costmodel::flow
