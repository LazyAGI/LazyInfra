#pragma once

#include <span>

#include "planning/schedule.hpp"

namespace costmodel {

// One instance per rank per run. Exchanges and shared links are coordinated across ranks.
struct RankState {
    std::vector<Index> stream_cursors;
    std::vector<Index> missing_predecessors;
    std::vector<Exact> remaining_work;
    std::vector<Index> remaining_uses;
    Bytes live_bytes = 0;
    Bytes peak_bytes = 0;
};

struct RunState {
    Plan plan;
    TimeNs now_ns = 0;
    std::vector<RankState> ranks;
    std::vector<std::vector<Index>> ready_endpoints;  // per exchange
    std::vector<std::vector<Index>> active_phases;    // per physical resource
};

struct TimelineEvent {
    TimeNs at_ns;
    Index rank;
    Index phase;
    std::string kind;
    std::optional<Index> resource;
    std::optional<Index> allocation;
    Exact amount;
};

enum class Status { feasible, out_of_memory, blocked, incomplete };

struct SimulationResult {
    Plan plan;
    Status status;
    std::optional<TimeNs> step_ns;  // present only for a completed step
    std::vector<Bytes> peak_bytes;
    std::vector<TimelineEvent> timeline;
    std::string diagnostic;
    bool mock = false;

    void check() const {
        CM_CHECK(plan && plan->graph, "simulation result has no plan");
        if (status == Status::feasible)
            CM_CHECK(step_ns && *step_ns > 0, "feasible simulation requires positive step_ns");
        else
            CM_CHECK(!step_ns && !diagnostic.empty(), "failed simulation needs a diagnostic and no step_ns");
        if (status == Status::incomplete)
            CM_CHECK(peak_bytes.empty() && timeline.empty(), "incomplete simulation has measurements");
    }
};

class Simulator {
public:
    virtual ~Simulator() = default;

    // Fresh state for each plan. Return one result per plan in input order.
    virtual std::vector<SimulationResult> run_batch(std::span<const Plan> plans) const = 0;
};

}  // namespace costmodel
