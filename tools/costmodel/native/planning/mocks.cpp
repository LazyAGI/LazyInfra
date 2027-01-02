#include "predict.hpp"

namespace costmodel {

std::vector<ParallelCandidate> ParallelPlanner::search(const flow::ModelSet&,
                                                       std::shared_ptr<const Workload> workload,
                                                       std::shared_ptr<const HardwareModel> hardware,
                                                       const std::vector<ParallelCandidate>& space) const {
    auto candidates = space;
    for (auto& item : candidates) {
        if (!item.rejection.empty()) continue;
        if (item.device_by_rank.empty()) {
            for (const auto& device : hardware->devices) item.device_by_rank.push_back(device.device_id);
        }
        if (item.replica_by_microbatch.empty())
            item.replica_by_microbatch.resize(workload->microbatches.size());
        item.check_replicas(*workload);
    }
    return candidates;
}

Plan MockStrategy::schedule(Graph graph) const {
    return std::make_shared<ExecutablePlan>(std::move(graph), name, name, std::vector<Submission>{}, true);
}

std::vector<SimulationResult> MockSimulator::run_batch(std::span<const Plan> plans) const {
    std::vector<SimulationResult> results;
    results.reserve(plans.size());
    for (const auto& plan : plans) {
        CM_CHECK(plan, "missing simulation plan");
        results.push_back({plan,
                           Status::incomplete,
                           {},
                           {},
                           {},
                           "Mock: rank work, physical costs and simulation are unavailable",
                           true});
    }
    return results;
}

} // namespace costmodel
