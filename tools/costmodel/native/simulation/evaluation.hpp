#pragma once

#include <map>

#include "planning/workload.hpp"
#include "simulation/simulator.hpp"

namespace costmodel {

// The ranking and candidate index keep handles to the same immutable timelines.
using Result = std::shared_ptr<const SimulationResult>;

struct Evaluation {
    Result result;
    Exact tokens_per_second;
    bool operator==(const Evaluation&) const = default;
};

struct Ranking {
    std::vector<Evaluation> feasible;
    std::map<std::string, Evaluation> best_by_candidate;
    std::vector<Result> rejected;
    bool operator==(const Ranking&) const = default;
};

struct Evaluator {
    virtual ~Evaluator() = default;
    virtual Ranking rank(const Workload& workload, std::span<const Result> results) const = 0;
};

struct Outcome {
    Index order;
    std::string candidate_id, stage, reason;
    std::optional<Index> strategy_index;
    Result result;
    bool operator==(const Outcome&) const = default;
};

struct Prediction {
    Ranking ranking;
    Index elapsed_ns = 0;
    std::map<std::string, Index> stage_ns, cache_hits, cache_misses;
    bool mock = false, cache = true;
    std::vector<flow::Model> models;
    std::vector<size_t> by_microbatch;
    std::vector<Graph> graphs;
    std::vector<Outcome> outcomes;
    std::vector<Index> batch_sizes;
    std::map<std::string, Index> calls;
    bool operator==(const Prediction&) const = default;
};

// A new collector belongs to one prediction. Diagnostics need no placeholder plan.
class PlanEvaluator {
    Prediction report;

  public:
    virtual ~PlanEvaluator() = default;
    virtual void add_rejection(Outcome record);
    void add_rejections(std::vector<Outcome> records) {
        for (auto& record : records) add_rejection(std::move(record));
    }
    virtual void add_results(std::vector<Outcome> records);
    virtual Prediction finish();
};

}  // namespace costmodel
