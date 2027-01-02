#pragma once

#include "common/budget.hpp"
#include "planning/dispatch.hpp"
#include "planning/structure.hpp"

#include <functional>

namespace costmodel::planning {

// Native callers can enter directly, outside any prediction or Python binding.
struct EntryBudget {
    std::optional<BudgetScope> local;
    EntryBudget() {
        if (!BudgetScope::current()) local.emplace();
    }
};

struct Base {
    Graph graph;
    Structure structure;
    std::vector<Index> submit, position;
    std::string refusal;
};

// The prediction driver keeps the verified graph alive across this handoff.
// Independent calls supply no structure and must inspect their input.
Base prepare_schedule(Graph graph, Structure verified = {});
std::vector<Scheduled> schedule_verified(const PredictRequest&, const Scheduler&, RequestContext&,
                                         Graph, Structure);
void check_plan(const Base&, const Plan&, bool builtin = false);
std::string slot_id(std::string_view candidate, Index slot, std::string_view raw);

using Positions = std::vector<std::vector<size_t>>;
using FillRange = std::function<void(size_t, size_t)>;
class FillPool;
bool builtin_table(const Scheduler&, const Scheduler::Strategies&);

struct Work {
    const Base base;
    const bool reuse;
    const size_t workers;
    Ledger& ledger = active_ledger();
    std::shared_ptr<Account> account = BudgetScope::current()->account;
    std::atomic<Index> hits[2]{}, misses[2]{};
    std::once_flag located[2];
    Positions waits[2];
    std::mutex permit;
    size_t active = 0;
    const bool retain;
    bool serial;
    std::unique_ptr<FillPool> pool;

    Work(Base&&, bool reuse, size_t workers, bool retain = false);
    ~Work();
    const Positions& positions(bool split);
    void fill(Index slot, const FillRange&);
    bool release_idle();
};

// Only the exact invoked target can inherit a slot and mark a built-in plan.
struct Frame {
    Work& work;
    Index slot;
    const ScheduleStrategy* target;
    std::weak_ptr<const ExecutablePlan> built;
    Frame* outer;

    Frame(Work&, Index, const ScheduleStrategy*);
    ~Frame();
};

extern thread_local Frame* current;
struct CallGate;

// Covers the full delegation, including argument and return conversion. Slot
// invocations are counted separately when a wrapped strategy actually runs.
class BindingCall {
    std::shared_ptr<CallGate> gate;
    bool bad = false, accepted = false;
    void attach(const std::shared_ptr<CallGate>&);

  public:
    explicit BindingCall(bool subtable = true);
    BindingCall(const BindingCall&) = delete;
    ~BindingCall();
    void attach(const ScheduleStrategy*);
    void check_sources() const;
    std::shared_ptr<Work> check_table(const Graph&, const Scheduler::Strategies&) const;
    void accept() { accepted = true; }
};

} // namespace costmodel::planning
