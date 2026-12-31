#pragma once

#include "common/check.hpp"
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
    using Strategies = std::vector<std::shared_ptr<const ScheduleStrategy>>;
    virtual ~Scheduler() = default;
    virtual Strategies strategies(Graph graph, const HardwareModel& hardware) const = 0;

    static std::vector<Plan> apply(Graph graph, const Strategies& selected) {
        std::vector<Plan> result;
        result.reserve(selected.size());
        for (const auto& strategy : selected) {
            CM_CHECK(strategy, "missing schedule strategy");
            result.push_back(strategy->schedule(graph));
        }
        return result;
    }

    std::vector<Plan> plans(Graph graph, const HardwareModel& hardware) const {
        return apply(graph, strategies(graph, hardware));
    }
};

}  // namespace costmodel
