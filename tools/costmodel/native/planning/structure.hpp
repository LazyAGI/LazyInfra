#pragma once

#include <span>

#include "planning/schedule.hpp"

namespace costmodel::planning {

// Borrows the graph. Cycles are a scheduling decision, not a structural error.
struct Structure {
    const DistributedIR* g;
    std::vector<std::vector<Index>> pred, succ;
    std::vector<std::optional<Index>> exchange, reg;
    std::vector<Index> root;
};

struct Invalid : flow::Error {
    std::string table;
    Index index;

    Invalid(const DistributedIR&, std::string table, Index index, std::string reason);
};

Structure inspect(const DistributedIR& graph);
void check_rows(const Structure& structure, std::span<const Submission> rows);

}  // namespace costmodel::planning
