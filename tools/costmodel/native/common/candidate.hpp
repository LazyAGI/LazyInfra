#pragma once

#include "common/value_identity.hpp"
#include "planning/search.hpp"

namespace costmodel::prediction {

inline bool same_candidate(const ParallelCandidate& a, const ParallelCandidate& b) {
    return a.candidate_id == b.candidate_id && a.mesh == b.mesh && a.device_by_rank == b.device_by_rank &&
           a.stage_by_layer == b.stage_by_layer && a.replica_by_microbatch == b.replica_by_microbatch &&
           a.estimated_bytes_by_rank == b.estimated_bytes_by_rank && a.estimated_step_ns == b.estimated_step_ns &&
           a.rejection == b.rejection && same_json(a.policy, b.policy);
}

// Only active seeds may acquire placement, estimates or a new rejection.
inline bool preserves_seed(const ParallelCandidate& in, const ParallelCandidate& out) {
    if (!in.rejection.empty()) return same_candidate(in, out);
    return in.candidate_id == out.candidate_id && in.mesh == out.mesh && same_json(in.policy, out.policy) &&
           in.stage_by_layer == out.stage_by_layer &&
           (in.device_by_rank.empty() || in.device_by_rank == out.device_by_rank) &&
           (in.replica_by_microbatch.empty() || in.replica_by_microbatch == out.replica_by_microbatch);
}

} // namespace costmodel::prediction
