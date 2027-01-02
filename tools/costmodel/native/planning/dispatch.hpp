#pragma once

#include "planning/schedule.hpp"

namespace costmodel {

struct PredictRequest;
struct RequestContext;

namespace planning {
struct GateScope;
struct Frame;
}

// Nested requests start before any callback, including Python input assembly.
class ScheduleBoundary {
    planning::GateScope* gate;
    planning::Frame* frame;

  public:
    ScheduleBoundary() noexcept;
    ScheduleBoundary(const ScheduleBoundary&) = delete;
    ScheduleBoundary& operator=(const ScheduleBoundary&) = delete;
    ~ScheduleBoundary();
};

std::shared_ptr<const ScheduleStrategy> make_strategy(bool split = true);
std::shared_ptr<const Scheduler> make_scheduler();
std::vector<Scheduled> schedule_checked(const PredictRequest&, const Scheduler&, RequestContext&, Graph);

} // namespace costmodel
