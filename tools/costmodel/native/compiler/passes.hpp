#pragma once

#include "compiler/builder.hpp"
#include "compiler/templates.hpp"

namespace costmodel::flow {

using Plans = std::vector<std::shared_ptr<const Plan>>;
using NameSet = std::unordered_set<std::string>;

NameSet selection(const Json& training, const std::string& option);

class Weights {
public:
    explicit Weights(PartitionedIRBuilder&);
    std::string scatter_group(const std::string& id) const;
    LocalId register_owner(const Node&, const std::string& port, const LocalTensorSpec&);
    void bind_reads(NodeId, Int stage, const Phase&, Bindings&, Period);
    LocalId synchronize(LocalId owner, LocalId grad, Names groups);
    std::vector<LocalParameter> finish() && { return std::move(parameters); }

private:
    PartitionedIRBuilder& builder;
    const Mesh& mesh;
    NameSet unsharded, retain, release, frozen, required;
    std::string storage_group(const std::string& id) const;
    std::vector<LocalParameter> parameters;
    std::unordered_map<std::string, size_t> indices;
    // Each owner fixes the version, TP slice, storage and restore group.
    using RestoreKey = std::tuple<LocalId, std::string, std::string, Int>;
    std::map<RestoreKey, LocalId> restorations;

    LocalId restore(LocalParameter&, const std::string& layer, Period, Int stage);
};

void recompute(PartitionedIRBuilder&, Weights&, const Plans&);
void bind_gradients(PartitionedIRBuilder&, Weights&, const Plans&);

}  // namespace costmodel::flow
