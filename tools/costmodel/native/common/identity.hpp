#pragma once

#include "common/value_identity.hpp"
#include "simulation/evaluation.hpp"

namespace costmodel {

inline bool same_workload(const Workload& a, const Workload& b) {
    if (a.workload_id != b.workload_id || a.microbatches.size() != b.microbatches.size()) return false;
    for (size_t i = 0; i < a.microbatches.size(); ++i) {
        const auto& x = a.microbatches[i];
        const auto& y = b.microbatches[i];
        const auto& lengths = x.sequence_lengths;
        if (lengths.size() != y.sequence_lengths.size()) return false;
        auto mismatch = std::mismatch(lengths.begin(), lengths.end(), y.sequence_lengths.begin()).first;
        // Both operands are read, including the pair that differs.
        LengthReads::add("compare", 2 * ((mismatch - lengths.begin()) + (mismatch != lengths.end())));
        if (mismatch != lengths.end() || x.effective_tokens != y.effective_tokens || x.format != y.format ||
            !same_json(x.inputs, y.inputs) || !same_json(x.symbols, y.symbols))
            return false;
    }
    return true;
}

inline void check_observation(const SimulationResult& row) {
    CM_CHECK(row.status == Status::feasible || row.status == Status::out_of_memory ||
                 row.status == Status::blocked || row.status == Status::incomplete,
             "unknown simulation status");
    CM_CHECK(owned(row.plan) && owned(row.plan->graph), "unowned plan or graph");
    row.check();
}

} // namespace costmodel
