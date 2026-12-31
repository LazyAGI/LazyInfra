#pragma once

#include "planning/distributed.hpp"

namespace costmodel {

struct HardwareModel;

struct Submission {
    Index phase;
    Index stream;  // local to the phase's rank
    std::vector<Index> waits;  // additional phase completions required by this strategy
};

struct ExecutablePlan {
    Graph graph;
    std::string plan_id;
    std::string strategy;
    std::vector<Submission> submissions;  // order within each stream follows this table
};

using Plan = std::shared_ptr<const ExecutablePlan>;

class ScheduleStrategy {
public:
    virtual ~ScheduleStrategy() = default;
    virtual Plan schedule(Graph graph) const = 0;
};

struct Scheduler {
    virtual ~Scheduler() = default;
    virtual std::vector<std::shared_ptr<const ScheduleStrategy>> strategies(
        Graph graph, const HardwareModel& hardware) const = 0;

    std::vector<Plan> plans(Graph graph, const HardwareModel& hardware) const {
        std::vector<Plan> result;
        for (const auto& strategy : strategies(graph, hardware))
            result.push_back(strategy->schedule(graph));
        return result;
    }
};

}  // namespace costmodel
