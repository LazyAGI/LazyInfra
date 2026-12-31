#include "bindings/domain.hpp"
#include "planning/search.hpp"
#include "simulation/evaluation.hpp"

namespace costmodel {

void bind_domain(pybind11::module_& m) {
    using namespace binding;
    record(m, "Device", CM_FIELD(Device, device_id), CM_FIELD(Device, nvlink_domain),
           CM_FIELD(Device, available_bytes), CM_FIELD(Device, sm_count),
           CM_FIELD(Device, ops_per_ns), CM_FIELD(Device, hbm_bytes_per_ns));
    record(m, "Link", CM_FIELD(Link, source), CM_FIELD(Link, destination),
           CM_FIELD(Link, resource_id), CM_FIELD(Link, bytes_per_ns), CM_FIELD(Link, latency_ns));
    record(m, "HardwareModel", CM_FIELD(HardwareModel, devices), CM_FIELD(HardwareModel, links));
    record(m, "Measurement", CM_FIELD(Measurement, resource_id), CM_FIELD(Measurement, operation),
           CM_FIELD(Measurement, units), CM_FIELD(Measurement, elapsed_ns));
    record(m, "Microbatch", CM_FIELD(Microbatch, sequence_lengths), CM_FIELD(Microbatch, effective_tokens));
    record(m, "Workload", CM_FIELD(Workload, workload_id), CM_FIELD(Workload, microbatches))
        .def_property_readonly("tokens_per_step", &Workload::tokens_per_step);
    record(m, "SearchConstraints", CM_FIELD(SearchConstraints, allowed_degrees),
           CM_FIELD(SearchConstraints, domain_local_axes), CM_FIELD(SearchConstraints, state_bytes_per_parameter),
           CM_FIELD(SearchConstraints, reserve_bytes_per_rank));
    record(m, "ParallelCandidate", CM_FIELD(ParallelCandidate, candidate_id), CM_FIELD(ParallelCandidate, mesh),
           CM_FIELD(ParallelCandidate, device_by_rank), CM_FIELD(ParallelCandidate, stage_by_layer),
           CM_FIELD(ParallelCandidate, replica_by_microbatch), CM_FIELD(ParallelCandidate, estimated_bytes_by_rank),
           CM_FIELD(ParallelCandidate, estimated_step_ns));

    bind_runtime(m);
    record(m, "Evaluation", CM_FIELD(Evaluation, result), CM_FIELD(Evaluation, tokens_per_second));
    record(m, "Ranking", CM_FIELD(Ranking, feasible), CM_FIELD(Ranking, best_by_candidate),
           CM_FIELD(Ranking, rejected));
    record(m, "Prediction", CM_FIELD(Prediction, ranking), CM_FIELD(Prediction, elapsed_ns),
           CM_FIELD(Prediction, stage_ns), CM_FIELD(Prediction, cache_hits), CM_FIELD(Prediction, cache_misses));
}

}  // namespace costmodel
