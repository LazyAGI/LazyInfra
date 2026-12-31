#pragma once

#include <limits>
#include <string>
#include <vector>

#include "ir/model.hpp"
#include "common/types.hpp"

namespace costmodel {

struct Microbatch {
    std::vector<Index> sequence_lengths;
    Index effective_tokens;
    flow::Json inputs = flow::Json::object(), symbols = flow::Json::object();
    bool operator==(const Microbatch&) const = default;
};

struct Workload {
    std::string workload_id;
    std::vector<Microbatch> microbatches;
    bool operator==(const Workload&) const = default;

    std::vector<flow::LogicalInput> logical_inputs() const {
        std::vector<flow::LogicalInput> result;
        for (const auto& m : microbatches) {
            CM_CHECK(!m.sequence_lengths.empty(), "missing sequence lengths");
            Index total = 0;
            for (auto length : m.sequence_lengths) {
                CM_CHECK(length && length <= std::numeric_limits<Index>::max() - total,
                         "invalid sequence length");
                total += length;
            }
            CM_CHECK(m.effective_tokens <= total, "invalid effective_tokens");
            result.push_back({m.inputs, m.symbols});
        }
        return result;
    }

    Index tokens_per_step() const {
        Index total = 0;
        for (const auto& batch : microbatches) {
            CM_CHECK(batch.effective_tokens <= std::numeric_limits<Index>::max() - total,
                     "step token count overflow");
            total += batch.effective_tokens;
        }
        return total;
    }
};

}  // namespace costmodel
