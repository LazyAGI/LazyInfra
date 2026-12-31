#pragma once

#include <filesystem>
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

struct Prediction {
    Ranking ranking;
    Index elapsed_ns;
    std::map<std::string, Index> stage_ns, cache_hits, cache_misses;
    bool operator==(const Prediction&) const = default;
};

struct CostModel {
    virtual ~CostModel() = default;
    virtual Prediction predict(const std::filesystem::path& config) const = 0;
};

}  // namespace costmodel
