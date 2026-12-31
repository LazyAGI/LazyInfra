#pragma once

#include "common/request.hpp"

namespace costmodel::prediction {

struct Backends {
    std::shared_ptr<const flow::Registry> registry;
    std::shared_ptr<const ParallelPlanner> planner;
    std::shared_ptr<const DistributedCompiler> compiler;
    std::shared_ptr<const Scheduler> scheduler;
    std::shared_ptr<const Simulator> simulator;
    CostModel::EvaluatorFactory make_evaluator;
};

struct RequestBoundary {
    RequestBoundary();
    ~RequestBoundary();
    RequestBoundary(const RequestBoundary&) = delete;
  private:
    struct State;
    std::unique_ptr<State> state;
};

RequestContext* active_request();
bool same_candidate(const ParallelCandidate&, const ParallelCandidate&);
std::vector<ParallelCandidate> plan(RequestContext&, const flow::ModelSet&, std::shared_ptr<const Workload>,
                                     Hardware, const std::vector<ParallelCandidate>&);
Graph compile(RequestContext&, const flow::ModelSet&, std::shared_ptr<const Workload>, Hardware,
              const ParallelCandidate&, Graph);
Prediction drive(const PredictRequest&, const Backends&, RequestContext&);
Prediction submit_plans(std::shared_ptr<const Workload>, std::vector<Plan>,
                        std::shared_ptr<const Simulator>, RequestContext&);

} // namespace costmodel::prediction
