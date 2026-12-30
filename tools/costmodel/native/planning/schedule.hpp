#pragma once

#include "planning/distributed.hpp"

namespace costmodel {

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

}  // namespace costmodel
