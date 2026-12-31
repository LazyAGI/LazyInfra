#include "compiler/distributed.hpp"

namespace costmodel {

static void check_stages(const flow::PartitionedIR& ir, const ParallelCandidate& candidate) {
    if (candidate.stage_by_layer.empty()) return;
    auto remaining = candidate.stage_by_layer;
    for (size_t i = 0; i < ir.nodes.size(); ++i) {
        const auto& node = ir.model->nodes[i];
        auto entry = candidate.stage_by_layer.find(node.layer);
        if (entry == candidate.stage_by_layer.end()) continue;
        remaining.erase(node.layer);
        auto stage = ir.nodes[i].stage;
        CM_REQUIRE(CandidateRejected, stage >= 0 && Index(stage) == entry->second, "layer ", node.layer,
                   " at ", node.path, " uses stage ", stage, " from explicit SendRecv boundaries, requested ",
                   entry->second);
    }
    CM_REQUIRE(CandidateRejected, remaining.empty(), "unknown pipeline layer ", remaining.begin()->first);
}

Graph DistributedCompiler::compile(const flow::ModelSet& graphs, std::shared_ptr<const Workload> workload,
                                   std::shared_ptr<const HardwareModel> hardware,
                                   const ParallelCandidate& candidate, Graph previous) const {
    CM_CHECK(workload && hardware && graphs.by_microbatch.size() == workload->microbatches.size(),
             "missing workload, hardware or logical inputs");
    auto graph = std::make_shared<DistributedIR>();
    graph->mock = true;
    graph->candidate_id = candidate.candidate_id;
    graph->workload_id = workload->workload_id;
    graph->hardware = std::move(hardware);
    graph->workload = std::move(workload);
    graph->candidate = std::make_shared<ParallelCandidate>(candidate);
    graph->by_microbatch = graphs.by_microbatch;
    for (const auto& model : graphs.models) {
        CM_CHECK(model, "null ModelIR");
        auto goals = model->goals.portable();
        for (const auto& [key, value] : goals.items()) {
            CM_REQUIRE(CandidateRejected,
                       !candidate.policy.contains(key) || candidate.policy.at(key) == value,
                       "candidate policy ", key, " conflicts with ModelIR gradient targets");
        }
        try {
            std::shared_ptr<const flow::PartitionedIR> part;
            // Only successful candidates of this request participate. Placement and schedule
            // are outside the static template. A declared stage must still match its boundaries.
            if (graphs.cache && previous && previous->candidate &&
                previous->partitions.size() == graphs.models.size() &&
                previous->candidate->mesh == candidate.mesh &&
                previous->candidate->policy == candidate.policy) {
                const auto& cached = previous->partitions[graph->partitions.size()];
                if (cached && cached->model == model &&
                    std::none_of(model->nodes.begin(), model->nodes.end(),
                                 [](const auto& op) { return op.callbacks; }))
                    part = cached;
            }
            if (!part) part = partition(model, candidate.mesh, candidate.policy, graphs.cache);
            check_stages(*part, candidate);
            graph->partitions.push_back(std::move(part));
        } catch (const flow::PartitionError& e) {
            throw CandidateRejected(e.what());
        }
    }
    if (graph->partitions.size() == 1) graph->static_ir = graph->partitions.front();
    return graph;
}

} // namespace costmodel
