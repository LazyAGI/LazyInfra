#pragma once

#include "common/request.hpp"

namespace costmodel {

struct PortUse {
    bool auxiliary = false;
    bool data = false;
    bool feature = false;
};
using PortFacts = std::map<std::string, PortUse>;

void check_specs(const flow::LogicalInput&);
void validate_batch(ValidatedInputs& result, const Microbatch& batch);
PortFacts port_facts(const flow::Json& program, const flow::Registry& registry);
PortFacts port_facts(const flow::ModelIR&);
std::optional<std::pair<Index, Index>> check_ports(const flow::LogicalInput&, const PortFacts&,
                                                    const BatchFacts* lengths = nullptr);

} // namespace costmodel
