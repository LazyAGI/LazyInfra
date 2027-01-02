#pragma once

#include <functional>

#include "compiler/distributed.hpp"
#include "simulation/evaluation.hpp"

namespace costmodel {

struct PredictRequest {
    flow::Json program;
    flow::Json arguments = flow::Json::object();
    flow::GradientTargets goals;
    std::vector<flow::Model> models;
    std::shared_ptr<const Workload> workload;
    std::shared_ptr<const HardwareModel> hardware;
    std::vector<ParallelCandidate> search_space;
    Scheduler::Strategies strategies;
    Index batch_size = 4;
    bool cache = true;
    flow::Model prepared; // Loaded by this request, including any required legacy gradient upgrade.
};

struct MockStrategy : ScheduleStrategy {
    std::string name;
    explicit MockStrategy(std::string name) : name(std::move(name)) {}
    Plan schedule(Graph graph) const override;
};

struct MockSimulator : Simulator {
    std::vector<SimulationResult> run_batch(std::span<const Plan> plans) const override;
};

class CostModel {
    std::shared_ptr<const flow::Registry> registry;

    explicit CostModel(std::shared_ptr<const flow::Registry> registry) : registry(std::move(registry)) {}

  public:
    static CostModel
    mock(std::shared_ptr<const flow::Registry> registry = std::make_shared<flow::Registry>()) {
        return CostModel(std::move(registry));
    }

    std::shared_ptr<const ParallelPlanner> planner = std::make_shared<ParallelPlanner>();
    std::shared_ptr<const DistributedCompiler> compiler = std::make_shared<DistributedCompiler>();
    std::shared_ptr<const Scheduler> scheduler = std::make_shared<Scheduler>();
    std::shared_ptr<const Simulator> simulator = std::make_shared<MockSimulator>();
    using EvaluatorFactory = std::function<std::shared_ptr<PlanEvaluator>(
        std::shared_ptr<const Workload>, std::shared_ptr<const HardwareModel>)>;
    EvaluatorFactory make_evaluator = [](auto, auto) { return std::make_shared<PlanEvaluator>(); };

    Prediction predict(const PredictRequest&) const;
};

} // namespace costmodel
