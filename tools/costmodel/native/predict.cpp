#include "predict.hpp"

#include <chrono>
#include <map>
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
        CM_CHECK(part && part->model == models.models[i] && part->mesh == candidate.mesh,
                 "compiler returned a mismatched partition for ", id);
    }
    CM_CHECK(graph->static_ir == (graph->partitions.size() == 1 ? graph->partitions[0] : nullptr),
             "compiler returned a mismatched static_ir for ", id);
}

} // namespace

Prediction CostModel::predict(const PredictRequest& request) const {
    const auto start = Clock::now();
    const auto& workload = request.workload;
    const auto& hardware = request.hardware;
    CM_CHECK(workload && hardware && !hardware->devices.empty(), "missing workload or hardware");
    CM_CHECK(request.batch_size > 0, "batch_size must be positive");
    CM_CHECK(registry && planner && compiler && scheduler && simulator && make_evaluator, "missing backend");

    Prediction summary;
    summary.cache = request.cache;
    for (auto key : {"build", "prebuilt", "compile", "partition", "strategy", "plans", "run_batch", "results",
                     "op_callbacks"})
        summary.calls[key] = 0;
    auto timed = [&](const char* name, auto fn) {
        ++summary.calls[name];
        auto begin = Clock::now();
        auto value = fn();
        summary.stage_ns[name] += elapsed(begin);
        return value;
    };
    auto graphs = timed("build_many", [&] {
        return flow::ModelIRBuilder(*registry).build_many(request.program, workload->logical_inputs(),
                                                          request.goals, request.arguments, request.models,
                                                          request.cache);
    });
    summary.cache_hits["model"] = graphs.by_microbatch.size() - graphs.models.size();
    for (const auto& model : graphs.models) {
        if (std::ranges::find(request.models, model) != request.models.end()) {
            ++summary.calls["prebuilt"];
            continue;
        }
        ++summary.calls["build"];
        count(summary, "infer", model->stats.infer);
        count(summary, "backward", model->stats.backward);
    }

    summary.cache_misses["model"] = summary.calls["build"];
    auto evaluation = make_evaluator(workload, hardware);
    CM_CHECK(evaluation, "missing evaluator");
    auto candidates =
        timed("search", [&] { return planner->search(graphs, workload, hardware, request.search_space); });

    std::vector<Plan> plans;
    std::vector<Outcome> pending;
    Index order = 0;
    auto submit = [&] {
        if (plans.empty()) return;
        auto results = timed("run_batch", [&] { return simulator->run_batch(plans); });
        CM_CHECK_EQ(results.size(), plans.size(), "expected one simulation result per plan");
        for (size_t i = 0; i < plans.size(); ++i) {
            auto& result = results[i];
            CM_CHECK_EQ(result.plan, plans[i], "unexpected simulation plan at index ", i);
            result.mock = true;
            pending[i].reason = result.diagnostic;
            pending[i].result = std::make_shared<SimulationResult>(std::move(result));
        }
        summary.batch_sizes.push_back(plans.size());
        summary.calls["results"] += results.size();
        evaluation->add_results(std::move(pending));
        pending.clear();
        plans.clear();
    };

    std::unordered_set<std::string> ids;
    std::unordered_set<const flow::PartitionedIR*> seen;
    std::map<std::pair<flow::Mesh, std::string>, Graph> compiled;
    if (candidates.empty()) evaluation->add_rejection({order++, {}, "search", "no candidates"});
    for (const auto& candidate : candidates) {
        const auto& id = candidate.candidate_id;
        CM_CHECK(!id.empty() && ids.insert(id).second, "empty or duplicate candidate id: ", id);
        if (!candidate.rejection.empty()) {
            evaluation->add_rejection({order++, id, "search", candidate.rejection});
            continue;
        }
        Graph graph;
        auto begin = Clock::now();
        ++summary.calls["compile"];
        try {
            auto key = std::pair{candidate.mesh, request.cache ? candidate.policy.dump() : std::string{}};
            const auto match = compiled.find(key);
            graph = compiler->compile(graphs, workload, hardware, candidate,
                                      match == compiled.end() ? nullptr : match->second);
            check_graph(graph, candidate, graphs, request);
            if (request.cache) compiled.try_emplace(std::move(key), graph);
        } catch (const CandidateRejected& e) {
            summary.stage_ns["compile"] += elapsed(begin);
            evaluation->add_rejection({order++, id, "compile", *e.what() ? e.what() : "candidate rejected"});
            continue;
        }
        summary.stage_ns["compile"] += elapsed(begin);
        summary.graphs.push_back(graph);
        for (const auto& part : graph->partitions) {
            if (!seen.insert(part.get()).second) {
                ++summary.cache_hits["partitioned_ir"];
                continue;
            }
            ++summary.calls["partition"];
            count(summary, "op_partition", part->stats.partition);
            count(summary, "workload", part->stats.workload);
        }
        auto scheduled =
            timed("generate_plans", [&] { return scheduler->generate_plans(graph, request.strategies); });
        CM_CHECK_EQ(scheduled.size(), request.strategies.size(), "expected one decision per strategy");
        if (scheduled.empty()) evaluation->add_rejection({order++, id, "schedule", "no strategies"});
        summary.calls["strategy"] += scheduled.size();
        std::unordered_set<std::string> plan_ids;
        for (size_t i = 0; i < scheduled.size(); ++i) {
            auto& [plan, rejection] = scheduled[i];
            CM_CHECK(!plan || rejection.empty(), "strategy returned both a plan and a rejection for ", id);
            if (!rejection.empty()) {
                evaluation->add_rejection({order++, id, "schedule", rejection, i});
                continue;
            }
            CM_CHECK(plan && plan->mock && plan->graph == graph && !plan->plan_id.empty() &&
                         plan_ids.insert(plan->plan_id).second,
                     "invalid or duplicate plan for ", id);
            pending.push_back({order++, id, "simulate", {}, i});
            plans.push_back(std::move(plan));
            ++summary.calls["plans"];
            if (plans.size() == request.batch_size) submit();
        }
    }
    submit();
    summary.cache_misses["partitioned_ir"] = summary.calls["partition"];
    auto result = timed("finish", [&] { return evaluation->finish(); });
    summary.ranking = std::move(result.ranking);
    summary.outcomes = std::move(result.outcomes);
    summary.mock = true;
    summary.models = std::move(graphs.models);
    summary.by_microbatch = std::move(graphs.by_microbatch);
    summary.elapsed_ns = elapsed(start);
    return summary;
}

} // namespace costmodel
