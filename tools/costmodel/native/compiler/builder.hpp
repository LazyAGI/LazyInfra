#pragma once

#include <unordered_map>
#include <unordered_set>
#include <variant>

#include "compiler/compiler.hpp"

namespace costmodel::flow {

using Bindings = Ports<LocalId>;
using PhaseOwner = std::variant<NodeId, LocalId>;

PolicySites declared_sites(const ModelIR&, const Mesh&);
std::optional<Policy> bind_communication(const PartitionedIR&, LocalPhase&);

// The only writer of the local graph. An error discards the entire unpublished graph.
class PartitionedIRBuilder {
public:
    PartitionedIRBuilder(std::shared_ptr<const ModelIR>, const Mesh&, const Json& training);

    const PartitionedIR& graph() const { return ir; }
    const LocalValue& value(LocalId id) const { return ir.value(id); }
    LocalId lookup(const std::string& name) const;
    LocalId declare(std::string name, LocalTensorSpec spec, Origin origin = Origin::Pending);
    LocalId new_gradient(LocalId target, LocalTensorSpec spec, bool seed = false);
    void gradient(LocalId target, LocalId result);
    void parameter(LocalId ref, LocalId owner, Int version);
    LocalId replay(LocalId original);
    Bindings replayed_ports(NodeId node) const;
    void node(NodeId id, Int stage, Bindings refs);
    void emit(PhaseOwner owner, const Phase&, const Bindings&, Period);
    void sum(LocalId target, const std::vector<LocalId>& inputs, LocalId result);
    std::shared_ptr<const PartitionedIR> publish(std::vector<LocalParameter>, Stats);

private:
    PartitionedIR ir;
    std::unordered_map<std::string, LocalId> names;
    std::unordered_set<std::string> phase_ids;
    size_t gradients = 0;

    void allocate(LocalId ref, Origin, StepId producer = {});
    void alias(LocalId ref, LocalId source, const View&, StepId producer);
    void access(LocalPhase&, const Access&, LocalId, bool write);
    void record(LocalPhase);
};

using DistributedIRBuilder = PartitionedIRBuilder;

}  // namespace costmodel::flow
