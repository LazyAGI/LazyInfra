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

static void check_rejection(const Outcome& row) {
    CM_CHECK(!row.result && !row.reason.empty() && row.stage != "simulate", "invalid rejection");
}

void PlanEvaluator::add_rejection(Outcome record) {
    check_rejection(record);
    CM_CHECK(orders.insert(record.order).second, "duplicate outcome order");
    report.outcomes.push_back(std::move(record));
}

void PlanEvaluator::add_rejections(std::vector<Outcome> records) {
    std::set<Index> pending;
    for (const auto& row : records) {
        check_rejection(row);
        CM_CHECK(!orders.contains(row.order) && pending.insert(row.order).second, "duplicate outcome order");
    }
    for (auto& row : records) add_rejection(std::move(row));
}

void PlanEvaluator::add_results(std::vector<Outcome> records) {
    std::set<Index> pending;
    std::vector<Evaluation> feasible;
    for (const auto& row : records) {
        CM_CHECK(row.result, "missing simulation result");
        row.result->check();
        const auto& graph = *row.result->plan->graph;
        CM_CHECK(row.stage == "simulate" && graph.candidate_id == row.candidate_id, "invalid result origin");
        CM_CHECK(!orders.contains(row.order) && pending.insert(row.order).second, "duplicate outcome order");
        if (row.result->status == Status::feasible && graph.workload) {
            Exact rate = Exact(graph.workload->tokens_per_step()) * 1000000000 / *row.result->step_ns;
            feasible.push_back({row.result, std::move(rate)});
        }
    }
    orders.merge(pending);
    for (auto& entry : feasible) report.ranking.feasible.push_back(std::move(entry));
    for (auto& row : records) {
        if (row.result->status != Status::feasible) report.ranking.rejected.push_back(row.result);
        report.outcomes.push_back(std::move(row));
    }
}

Prediction PlanEvaluator::finish() {
    std::ranges::sort(report.outcomes, {}, &Outcome::order);
    auto& rank = report.ranking;
    std::stable_sort(rank.feasible.begin(), rank.feasible.end(),
                     [](auto& a, auto& b) { return a.tokens_per_second > b.tokens_per_second; });
    for (auto& entry : rank.feasible)
        rank.best_by_candidate.try_emplace(entry.result->plan->graph->candidate_id, entry);
    report.mock = true;
    orders.clear();
    return std::exchange(report, {});
}

} // namespace costmodel
