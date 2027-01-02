#pragma once

#include "common/check.hpp"
#include "planning/distributed.hpp"

#include <string_view>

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
    bool mock = false;
};

using Plan = std::shared_ptr<const ExecutablePlan>;

class ScheduleStrategy {
public:
    virtual ~ScheduleStrategy() = default;
    virtual Plan schedule(Graph graph) const = 0;
    virtual std::shared_ptr<const ScheduleStrategy> wrapped() const { return {}; }
};

struct StrategyRejected : flow::Error {
    using Error::Error;
    explicit StrategyRejected(const std::string& text) : flow::Error(text) {
        if (text.find('\0') != std::string::npos) full = std::make_shared<const std::string>(text);
    }
    std::string_view message() const noexcept {
        if (full) return *full;
        return what();
    }

  private:
    // what() alone cannot represent an embedded null in a strategy's text.
    std::shared_ptr<const std::string> full;
};

struct Scheduled {
    Plan plan;
    std::string rejection;
};

struct Scheduler {
    using Strategies = std::vector<std::shared_ptr<const ScheduleStrategy>>;
    virtual ~Scheduler() = default;
    virtual Strategies strategies(Graph, const HardwareModel&) const { return {}; }
    virtual std::vector<Scheduled> generate_plans(Graph graph, const Strategies& selected) const;

    static std::vector<Plan> apply(Graph graph, const Strategies& selected);

    std::vector<Plan> plans(Graph graph, const HardwareModel& hardware) const {
        return apply(graph, strategies(graph, hardware));
    }
};

}  // namespace costmodel
