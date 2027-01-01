#include "predict.hpp"
#include "common/check_evaluation.hpp"

#include <chrono>
#include <map>
#include <mutex>
#include <unordered_set>

namespace costmodel {
namespace {

using Clock = std::chrono::steady_clock;
Index elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

void count(Prediction& report, const std::string& name, const flow::Counter& counter) {
    report.calls[name] += counter.calls;
    report.calls["op_callbacks"] += counter.callbacks;
    report.cache_hits[name] += counter.hits;
    report.cache_misses[name] += counter.calls;
}

void check_graph(const Graph& graph, const ParallelCandidate& candidate, const flow::ModelSet& models,
                 const PredictRequest& request) {
    const auto& id = candidate.candidate_id;
    CM_CHECK(graph && graph->mock && graph->candidate_id == id && graph->candidate &&
                 *graph->candidate == candidate && graph->hardware == request.hardware &&
                 graph->workload == request.workload && graph->workload_id == request.workload->workload_id,
             "compiler returned a mismatched graph for ", id);
    CM_CHECK(graph->by_microbatch == models.by_microbatch && graph->partitions.size() == models.models.size(),
             "compiler returned a mismatched microbatch mapping for ", id);
    for (size_t i = 0; i < models.models.size(); ++i) {
        const auto& part = graph->partitions[i];
        CM_CHECK(part && part->model == models.models[i] && part->mesh == candidate.mesh &&
                     part->training == flow::effective_policy(*part->model, candidate.policy),
                 "compiler returned a mismatched partition for ", id);
    }
    CM_CHECK(graph->static_ir == (graph->partitions.size() == 1 ? graph->partitions[0] : nullptr),
             "compiler returned a mismatched static_ir for ", id);
}

void check_request(const PredictRequest& request) {
    std::unordered_set<std::string> devices, candidates;
    for (const auto& device : request.hardware->devices)
        CM_CHECK(!device.device_id.empty() && devices.insert(device.device_id).second,
                 "empty or duplicate device id ", device.device_id);
    for (const auto& link : request.hardware->links)
        CM_CHECK(devices.contains(link.source) && devices.contains(link.destination),
                 "unknown link endpoint");
    for (const auto& item : request.search_space)
        CM_CHECK(!item.candidate_id.empty() && candidates.insert(item.candidate_id).second,
                 "empty or duplicate candidate id ", item.candidate_id);
    for (const auto& strategy : request.strategies) CM_CHECK(strategy, "missing schedule strategy");
}

void check_search(const PredictRequest& request, const std::vector<ParallelCandidate>& candidates) {
    CM_CHECK_EQ(candidates.size(), request.search_space.size(), "expected one decision per candidate");
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& in = request.search_space[i];
        const auto& out = candidates[i];
        CM_CHECK(
            in.candidate_id == out.candidate_id && in.mesh == out.mesh && in.policy == out.policy &&
                in.stage_by_layer == out.stage_by_layer &&
                (in.rejection.empty() || in.rejection == out.rejection) &&
                (in.device_by_rank.empty() || in.device_by_rank == out.device_by_rank) &&
                (in.replica_by_microbatch.empty() || in.replica_by_microbatch == out.replica_by_microbatch),
            "planner changed candidate ", in.candidate_id, " at index ", i);
        if (out.rejection.empty()) out.check_replicas(*request.workload);
    }
}

// A scheduler may reject a slot without consulting its strategy. Keep the call
// record local to this candidate even if a strategy is reused in several slots.
struct StrategyCall final : ScheduleStrategy {
    std::shared_ptr<const ScheduleStrategy> rule;
    mutable std::mutex mutex;
    mutable Index calls = 0;
    mutable Plan last;
    explicit StrategyCall(std::shared_ptr<const ScheduleStrategy> rule) : rule(std::move(rule)) {}
    Plan schedule(Graph graph) const override {
        {
            std::lock_guard lock(mutex);
            ++calls;
        }
        auto plan = rule->schedule(std::move(graph));
        std::lock_guard lock(mutex);
        last = plan;
        return plan;
    }
};

} // namespace

Prediction CostModel::predict(const PredictRequest& request) const {
    const auto start = Clock::now();
    const auto& workload = request.workload;
    const auto& hardware = request.hardware;
    CM_CHECK(workload && hardware && !hardware->devices.empty(), "missing workload or hardware");
    CM_CHECK(request.batch_size > 0, "batch_size must be positive");
    CM_CHECK(registry && planner && compiler && scheduler && simulator && make_evaluator, "missing backend");

    check_request(request);
    Prediction summary;
    summary.cache = request.cache;
    for (auto key : {"build", "prebuilt", "compile", "partition", "strategy", "plans", "run_batch", "results",
                     "op_callbacks"})
        summary.calls[key] = 0;
    auto timed = [&](const char* name, auto fn) {
        ++summary.calls[name];
        auto begin = Clock::now();
        if constexpr (std::is_void_v<decltype(fn())>) {
            fn();
            summary.stage_ns[name] += elapsed(begin);
        } else {
            auto value = fn();
            summary.stage_ns[name] += elapsed(begin);
            return value;
        }
    };
    Index tokens_per_step = 0;
    auto graphs = timed("build_many", [&] {
        auto inputs = workload->logical_inputs();
        tokens_per_step = workload->tokens_per_step();
        return flow::ModelIRBuilder(*registry).build_many(request.program, inputs, request.goals,
                                                          request.arguments, request.models, request.cache);
    });
    summary.cache_hits["model"] = graphs.by_microbatch.size() - graphs.models.size();
    if (request.prepared) {
        count(summary, "prepare_infer", request.prepared->stats.infer);
        count(summary, "prepare_backward", request.prepared->stats.backward);
    }
    std::unordered_set<flow::Model> supplied(request.models.begin(), request.models.end());
    for (const auto& model : graphs.models) {
        if (supplied.contains(model)) {
            ++summary.calls["prebuilt"];
            continue;
        }
        ++summary.calls["build"];
        count(summary, "infer", model->stats.infer);
        count(summary, "backward", model->stats.backward);
    }

    summary.cache_misses["model"] = summary.calls["build"];
    auto evaluation = make_evaluator(workload, hardware);
    CM_CHECK(owned(evaluation), "missing evaluator");
    evaluation->bind_request({}, 0);
    auto candidates =
        timed("search", [&] { return planner->search(graphs, workload, hardware, request.search_space); });

    check_search(request, candidates);
    auto reject = [&](Outcome row) {
        summary.outcomes.push_back(row);
        timed("add_rejection", [&] { evaluation->add_rejection(std::move(row)); });
    };
    auto record_partition = [&](const flow::Stats& stats) {
        ++summary.calls["partition"];
        count(summary, "op_partition", stats.partition);
        count(summary, "workload", stats.workload);
    };

    std::vector<Plan> plans;
    std::vector<Outcome> pending;
    Index order = 0;
    auto submit = [&] {
        if (plans.empty()) return;
        auto results = timed("run_batch", [&] { return simulator->run_batch(plans); });
        CM_CHECK_EQ(results.size(), plans.size(), "expected one simulation result per plan");
        for (size_t i = 0; i < plans.size(); ++i) {
            auto& result = results[i];
            CM_CHECK(original(result.plan, plans[i]), "unexpected simulation plan at index ", i);
            check_observation(result);
            result.mock = true;
            pending[i].reason = result.diagnostic;
            pending[i].result = std::make_shared<SimulationResult>(std::move(result));
            summary.outcomes.at(pending[i].order) = pending[i];
        }
        summary.batch_sizes.push_back(plans.size());
        summary.calls["results"] += results.size();
        timed("add_results", [&] { evaluation->add_results(std::move(pending)); });
        pending.clear();
        plans.clear();
    };

    std::unordered_set<std::string> plan_ids;
    std::unordered_set<const flow::PartitionedIR*> seen;
    std::map<std::pair<flow::Mesh, std::string>, Graph> compiled;
    if (candidates.empty()) reject({order++, {}, "search", "no candidates"});
    for (const auto& candidate : candidates) {
        const auto& id = candidate.candidate_id;
        if (!candidate.rejection.empty()) {
            reject({order++, id, "search", candidate.rejection});
            continue;
        }
        Graph graph;
        auto begin = Clock::now();
        ++summary.calls["compile"];
        try {
            auto policy = flow::effective_policy(*graphs.models.front(), candidate.policy);
            auto key = std::pair{candidate.mesh, request.cache ? policy.dump() : std::string{}};
            const auto match = compiled.find(key);
            graph = compiler->compile(graphs, workload, hardware, candidate,
                                      match == compiled.end() ? nullptr : match->second);
            check_graph(graph, candidate, graphs, request);
            if (request.cache) compiled.try_emplace(std::move(key), graph);
        } catch (const flow::PartitionError& e) {
            summary.stage_ns["compile"] += elapsed(begin);
            reject({order++, id, "compile", e.what()});
            continue;
        } catch (const CandidateRejected& e) {
            for (auto& stats : e.attempts) record_partition(stats);
            summary.stage_ns["compile"] += elapsed(begin);
            reject({order++, id, "compile", *e.what() ? e.what() : "candidate rejected"});
            continue;
        }
        summary.stage_ns["compile"] += elapsed(begin);
        summary.graphs.push_back(graph);
        for (const auto& part : graph->partitions) {
            if (!seen.insert(part.get()).second) {
                ++summary.cache_hits["partitioned_ir"];
                continue;
            }
            record_partition(part->stats);
        }
        Scheduler::Strategies tracked;
        for (auto& strategy : request.strategies) tracked.push_back(std::make_shared<StrategyCall>(strategy));
        auto scheduled = timed("generate_plans", [&] { return scheduler->generate_plans(graph, tracked); });
        CM_CHECK_EQ(scheduled.size(), request.strategies.size(), "expected one decision per strategy");
        if (scheduled.empty()) reject({order++, id, "schedule", "no strategies"});
        for (size_t i = 0; i < scheduled.size(); ++i) {
            auto& [plan, rejection] = scheduled[i];
            const auto& slot = static_cast<const StrategyCall&>(*tracked[i]);
            {
                std::lock_guard lock(slot.mutex);
                summary.calls["strategy"] += slot.calls;
                CM_CHECK(!plan || !slot.last || slot.last->strategy == plan->strategy,
                         "strategy mismatch at slot ", i);
            }
            CM_CHECK(!plan || rejection.empty(), "strategy returned both a plan and a rejection for ", id);
            if (!rejection.empty()) {
                reject({order++, id, "schedule", rejection, i});
                continue;
            }
            CM_CHECK(owned(plan) && plan->mock && original(plan->graph, graph) && !plan->plan_id.empty() &&
                         plan_ids.insert(plan->plan_id).second,
                     "invalid or duplicate plan for ", id);
            summary.outcomes.push_back({order++, id, "simulate", {}, i});
            pending.push_back(summary.outcomes.back());
            plans.push_back(std::move(plan));
            ++summary.calls["plans"];
            if (plans.size() == request.batch_size) submit();
        }
    }
    submit();
    summary.cache_misses["partitioned_ir"] = summary.calls["partition"];
    auto result = timed("finish", [&] {
        auto report = evaluation->finish();
        check_evaluation(summary.outcomes, tokens_per_step, report);
        return report;
    });
    summary.ranking = std::move(result.ranking);
    summary.mock = true;
    summary.models = std::move(graphs.models);
    summary.by_microbatch = std::move(graphs.by_microbatch);
    summary.elapsed_ns = elapsed(start);
    return summary;
}

} // namespace costmodel
