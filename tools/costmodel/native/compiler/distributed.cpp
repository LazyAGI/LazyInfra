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
    const auto unused = graphs.models.size();
    std::vector<size_t> mapping(graphs.models.size(), unused);
    auto graph = std::make_shared<DistributedIR>();
    const auto inputs = workload->logical_inputs();
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto index = graphs.by_microbatch[i];
        CM_CHECK(index < graphs.models.size() && graphs.models[index], "invalid microbatch model index");
        auto& model = *graphs.models[index];
        const auto& [spec, symbols] = inputs[i];
        CM_CHECK(flow::input_key(spec, symbols) == flow::input_key(model.input_specs, model.symbols),
                 "microbatch input differs from ModelIR");
        mapping[index] = 0;
    }
    CM_CHECK(!inputs.empty(), "missing logical models");
    // Keep the original order for callers supplying a ModelSet out of microbatch order.
    size_t used = 0;
    for (auto& index : mapping)
        if (index != unused) index = used++;
    for (auto index : graphs.by_microbatch) graph->by_microbatch.push_back(mapping[index]);
    graph->mock = true;
    graph->candidate_id = candidate.candidate_id;
    graph->workload_id = workload->workload_id;
    graph->hardware = std::move(hardware);
    graph->workload = std::move(workload);
    graph->candidate = std::make_shared<ParallelCandidate>(candidate);
    std::vector<flow::Stats> attempts;
    try {
        for (size_t index = 0; index < graphs.models.size(); ++index) {
            if (mapping[index] == unused) continue;
            const auto& model = graphs.models[index];
            auto policy = flow::effective_policy(*model, candidate.policy);
            std::shared_ptr<const flow::PartitionedIR> part;
            // Only successful candidates of this request participate. Placement and schedule
            // are outside the static template. A declared stage must still match its boundaries.
            if (graphs.cache && previous && previous->candidate &&
                previous->partitions.size() == used && previous->candidate->mesh == candidate.mesh) {
                const auto& cached = previous->partitions[graph->partitions.size()];
                if (cached && cached->model == model && cached->mesh == candidate.mesh &&
                    cached->training == policy &&
                    std::none_of(model->nodes.begin(), model->nodes.end(),
                                 [](const auto& op) { return op.callbacks; }))
                    part = cached;
            }
            if (!part)
                part = flow::partition_traced(model, candidate.mesh, policy, graphs.cache,
                                              attempts.emplace_back());
            check_stages(*part, candidate);
            graph->partitions.push_back(std::move(part));
        }
    } catch (const flow::PartitionError& e) {
        CandidateRejected rejection(e.what());
        rejection.attempts = std::move(attempts);
        throw rejection;
    } catch (CandidateRejected& e) {
        e.attempts = std::move(attempts);
        throw;
    }
    if (graph->partitions.size() == 1) graph->static_ir = graph->partitions.front();
    return graph;
}

} // namespace costmodel
