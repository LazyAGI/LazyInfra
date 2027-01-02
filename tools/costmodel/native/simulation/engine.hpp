#pragma once

#include "common/budget.hpp"
#include "simulation/simulator.hpp"

#include <functional>

namespace costmodel {
struct RequestContext;

namespace simulation {

struct Spec;
std::vector<SimulationResult> delegate(const Simulator& simulator, RequestContext& ctx);

enum class Event : unsigned char {
    ready, arrive, meet, wait_slot, start, launch_end, done,
    slot_take, slot_free, allocate, free, workspace_take, workspace_free,
    join, leave, rate
};

struct Action {
    Event kind;
    Index phase, item;  // Resource or allocation index, unused on boundaries.
};

struct Receipt {
    Index batch_id, attempt, index;
    Plan plan;
    std::shared_ptr<const Spec> spec;
    std::vector<Action> actions;
    std::vector<std::pair<Index, TimeNs>> clocks;
    // (action offset, independently checked head). Phase count means drained.
    std::vector<std::pair<Index, Index>> admissions;
};

}  // namespace simulation

struct BatchStorage {
    Index batch_id, size, attempt = 0;
    std::vector<simulation::Receipt> receipts;
    // Private diagnostic hook, invoked before growing a direct timeline.
    std::function<void(const simulation::Receipt&)> before_growth;
    explicit BatchStorage(Index batch_id, Index size) : batch_id(batch_id), size(size), taken(size) {}

    // Controlled dynamic storage retains its lease in the allocation header.
    Lease take(size_t i) {
        CM_CHECK(i < size && !taken[i], "invalid or repeated result transfer");
        taken[i] = true;
        return {};
    }

  private:
    std::vector<bool> taken;
};

std::shared_ptr<const Simulator> make_simulator();
std::vector<SimulationResult> run(std::span<const Plan> plans, RequestContext* ctx);
void verify_batch(std::span<const Plan> plans, std::span<const SimulationResult> rows,
                  RequestContext& ctx);

}  // namespace costmodel
