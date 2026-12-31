#pragma once

#include <limits>
#include <string>
#include <vector>

#include "common/check.hpp"
#include "common/types.hpp"

namespace costmodel {

struct Microbatch {
    std::vector<Index> sequence_lengths;
    Index effective_tokens;
    bool operator==(const Microbatch&) const = default;
};

struct Workload {
    std::string workload_id;
    std::vector<Microbatch> microbatches;
    bool operator==(const Workload&) const = default;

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
