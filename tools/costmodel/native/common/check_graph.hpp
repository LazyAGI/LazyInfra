#pragma once

#include "common/candidate.hpp"
#include "predict.hpp"

namespace costmodel::prediction {

inline void check_graph_inputs(const DistributedIR& graph, const ParallelCandidate& candidate,
                               const flow::ModelSet& models, const PredictRequest& request) {
    const auto& id = candidate.candidate_id;
    CM_CHECK(owned(graph.candidate) && same_candidate(*graph.candidate, candidate) &&
                 original(graph.hardware, request.hardware) && original(graph.workload, request.workload) &&
                 graph.workload_id == request.workload->workload_id,
             "compiler returned a mismatched graph for ", id);
    CM_CHECK(graph.by_microbatch == models.by_microbatch && graph.partitions.size() == models.models.size(),
             "compiler returned a mismatched microbatch mapping for ", id);
    for (size_t i = 0; i < models.models.size(); ++i) {
        const auto& part = graph.partitions[i];
        CM_CHECK(owned(part) && original(part->model, models.models[i]) && part->mesh == candidate.mesh &&
                     same_json(part->training, flow::effective_policy(*part->model, candidate.policy)),
                 "compiler returned a mismatched partition for ", id);
    }
    CM_CHECK(graph.partitions.size() == 1 ? original(graph.static_ir, graph.partitions[0]) : !graph.static_ir,
             "compiler returned a mismatched static_ir for ", id);
}

} // namespace costmodel::prediction
