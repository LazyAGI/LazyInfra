#pragma once

#include "common/budget.hpp"
#include "planning/dispatch.hpp"
#include "planning/structure.hpp"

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

Base prepare_schedule(Graph graph);
void check_plan(const Base&, const Plan&, bool builtin = false);
std::string slot_id(std::string_view candidate, Index slot, std::string_view raw);

using Positions = std::vector<std::vector<size_t>>;
class FillPool;

struct Work {
    const Base base;
    const bool reuse;
    const size_t workers;
    Ledger& ledger = active_ledger();
    std::shared_ptr<Account> account = BudgetScope::current()->account;
    std::atomic<Index> hits[2]{}, misses[2]{};
    std::once_flag located[2], started;
    Positions waits[2];
    std::unique_ptr<FillPool> pool;

    Work(Base&&, bool reuse, size_t workers);
    ~Work();
    const Positions& positions(bool split);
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
