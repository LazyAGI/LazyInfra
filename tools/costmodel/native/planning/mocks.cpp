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
        CM_CHECK_EQ(item.replica_by_microbatch.size(), workload->microbatches.size(), item.candidate_id,
                    ": expected one replica assignment per microbatch");
    }
    return candidates;
}

Plan MockStrategy::schedule(Graph graph) const {
    return std::make_shared<ExecutablePlan>(std::move(graph), name, name, std::vector<Submission>{}, true);
}

std::vector<Scheduled> Scheduler::generate_plans(Graph graph, const Strategies& selected) const {
    std::vector<Scheduled> scheduled;
    for (const auto& strategy : selected) {
        CM_CHECK(strategy && graph, "missing strategy or graph");
        try {
            auto plan = strategy->schedule(graph);
            CM_CHECK(plan && plan->graph == graph, "strategy returned a plan for another graph");
            // A strategy can be selected more than once or even return the same sample.
            auto instance = std::make_shared<ExecutablePlan>(*plan);
            instance->plan_id = graph->candidate_id + "/" + std::to_string(scheduled.size());
            instance->mock = true;
            scheduled.push_back({std::move(instance), {}});
        } catch (const StrategyRejected& e) {
            scheduled.push_back({nullptr, *e.what() ? e.what() : "strategy rejected"});
        }
    }
    return scheduled;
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

void PlanEvaluator::add_rejection(Outcome record) {
    report.outcomes.push_back(std::move(record));
}

void PlanEvaluator::add_results(std::vector<Outcome> records) {
    for (auto& record : records) {
        CM_CHECK(record.result && record.result->plan, "result has no plan");
        report.ranking.rejected.push_back(record.result);
        report.outcomes.push_back(std::move(record));
    }
}

Prediction PlanEvaluator::finish() {
    std::ranges::sort(report.outcomes, {}, &Outcome::order);
    report.mock = true;
    return std::move(report);
}

} // namespace costmodel
