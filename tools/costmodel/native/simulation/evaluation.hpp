#pragma once

#include <atomic>
#include <map>
#include <set>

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

namespace prediction {
struct EvaluatorBinding;
}

// A new collector belongs to one prediction. Diagnostics need no placeholder plan.
class PlanEvaluator {
    std::vector<Outcome> outcomes;
    std::set<Index> orders;
    alignas(std::atomic_ref<bool>::required_alignment) bool claimed = false;
    std::shared_ptr<const Workload> bound;
    std::optional<Index> tokens;
    std::optional<size_t> first_result;
    friend struct CollectorState;
    friend class CostModel;
    friend struct prediction::EvaluatorBinding;

    void bind_request(std::shared_ptr<const Workload> w, Index count) {
        CM_CHECK(!std::atomic_ref<bool>(claimed).exchange(true), "evaluator already claimed");
        CM_CHECK(orders.empty(), "evaluator already contains records");
        CM_CHECK(w ? w.use_count() > 0 : count == 0, "invalid workload binding");
        bound = std::move(w);
        if (bound) tokens = count;
    }

  public:
    virtual ~PlanEvaluator() = default;
    virtual void add_rejection(Outcome record);
    void add_rejections(std::vector<Outcome> records);
    virtual void add_results(std::vector<Outcome> records);
    virtual Prediction finish();
};

}  // namespace costmodel
