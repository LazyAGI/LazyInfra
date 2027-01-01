#include "planning/scheduling.hpp"

#include "common/request.hpp"
#include "common/text.hpp"
#include "progress.hpp"

#include <algorithm>

namespace costmodel::planning {

using Strategies = Scheduler::Strategies;
using Rule = std::shared_ptr<const ScheduleStrategy>;

enum class State { idle, running, returned, rejected, failed };

struct CallRecord {
    Rule rule;
    State state = State::idle;
    Plan last;
    std::exception_ptr rejection;
};

struct Snapshot {
    std::shared_ptr<Work> work;
    std::vector<CallRecord> records;
    bool invalid = false;
};

struct CallGate {
    std::mutex mutex;
    std::shared_ptr<Work> work;
    std::vector<CallRecord> records;
    size_t active = 0;
    bool closed = false, failed = false, invalid = false;

    CallGate(std::shared_ptr<Work> work, const Strategies& selected)
        : work(std::move(work)), records(selected.size()) {
        for (size_t i = 0; i < selected.size(); ++i) {
            CM_CHECK(owned(selected[i]), "missing schedule strategy at slot ", i);
            records[i].rule = selected[i];
        }
    }

    bool bind_budget() const {
        auto& scope = *BudgetScope::current();
        if (&scope.ledger != &work->ledger) return false;
        if (scope.account && work->account && scope.account != work->account) return false;
        if (!scope.account && work->account) scope.bind_account(work->account);
        return true;
    }

    void finish(Index slot, State state, Plan plan = {}, std::exception_ptr rejection = {}) {
        std::lock_guard guard(mutex);
        --active;
        if (closed) return;
        auto& record = records[slot];
        record.state = state;
        record.last = std::move(plan);
        record.rejection = std::move(rejection);
        if (state == State::failed) failed = true;
    }

    void seal() noexcept {
        std::lock_guard guard(mutex);
        if (!closed) {
            closed = true;
            invalid = failed || active != 0;
        }
    }

    Snapshot detach() noexcept {
        Snapshot out;
        std::lock_guard guard(mutex);
        out.work.swap(work);
        out.records.swap(records);
        out.invalid = invalid;
        return out;
    }
};

thread_local GateScope* current_gate = nullptr;

struct GateScope {
    const std::shared_ptr<CallGate> gate;
    GateScope* outer;

    explicit GateScope(std::shared_ptr<CallGate> gate)
        : gate(std::move(gate)), outer(std::exchange(current_gate, this)) {}
    ~GateScope() {
        gate->seal();
        current_gate = outer;
        // A retained wrapper keeps just a closed gate. Drop Python callbacks,
        // plans and the pool outside the lock, even on exceptional exits.
        gate->detach();
    }
};

struct StrategyCall final : ScheduleStrategy {
    const std::shared_ptr<CallGate> gate;
    const Index slot;

    StrategyCall(std::shared_ptr<CallGate> gate, Index slot) : gate(std::move(gate)), slot(slot) {}

    Plan schedule(Graph graph) const override {
        EntryBudget budget;
        std::shared_ptr<Work> work;
        Rule rule;
        {
            std::lock_guard guard(gate->mutex);
            if (!gate->closed) {
                auto& record = gate->records[slot];
                // Idle is the only state from which a call can start.
                if (record.state == State::idle && gate->bind_budget() &&
                    original(graph, gate->work->base.graph)) {
                    record.state = State::running;
                    ++gate->active;
                    work = gate->work;
                    rule = record.rule;
                } else {
                    gate->failed = true;
                }
            }
        }
        CM_CHECK(work, "invalid or closed strategy call at slot ", slot);
        try {
            Frame frame(*work, slot, rule.get());
            Plan plan = rule->schedule(graph);
            CM_CHECK(owned(plan), "missing plan at slot ", slot);
            if (frame.outer && frame.outer->target == this && frame.outer->slot == slot &&
                &frame.outer->work == work.get())
                frame.outer->built = frame.built;
            gate->finish(slot, State::returned, plan);
            return plan;
        } catch (const StrategyRejected&) {
            gate->finish(slot, State::rejected, {}, std::current_exception());
            throw;
        } catch (...) {
            gate->finish(slot, State::failed);
            throw;
        }
    }
};

BindingCall::BindingCall(bool subtable) {
    if (subtable && current_gate) attach(current_gate->gate);
}

BindingCall::~BindingCall() {
    if (!gate) return;
    std::lock_guard guard(gate->mutex);
    --gate->active;
    if (!accepted && !gate->closed) gate->failed = true;
}

void BindingCall::attach(const ScheduleStrategy* rule) {
    if (auto call = dynamic_cast<const StrategyCall*>(rule)) attach(call->gate);
}

void BindingCall::attach(const std::shared_ptr<CallGate>& source) {
    // Scan all origins, including those after an expired wrapper. Never
    // acquire two candidate locks at once.
    std::lock_guard guard(source->mutex);
    if (source->closed) {
        bad = true;
    } else if (bad || (gate && gate != source) || !source->bind_budget()) {
        bad = source->failed = true;
    } else if (!gate) {
        gate = source;
        ++gate->active;
    }
}

void BindingCall::check_sources() const {
    CM_CHECK(!bad, "mixed, expired or foreign schedule slots");
}

std::shared_ptr<Work> BindingCall::check_table(const Graph& graph, const Strategies& selected) const {
    if (!gate) return {};
    std::shared_ptr<Work> work;
    {
        std::lock_guard guard(gate->mutex);
        if (!gate->closed && original(graph, gate->work->base.graph)) work = gate->work;
    }
    CM_CHECK(work, "invalid or closed schedule delegation");
    for (const auto& rule : selected) CM_CHECK(owned(rule), "missing schedule strategy");
    return work;
}

std::shared_ptr<Work> resolve(BindingCall& entry, const Graph& graph, const Strategies& selected) {
    for (const auto& rule : selected)
        if (owned(rule)) entry.attach(rule.get());
    entry.check_sources();
    return entry.check_table(graph, selected);
}

std::string reason(const std::string& candidate, Index slot, const StrategyRejected& error) {
    if (auto text = error.message(); !text.empty()) return std::string(text);
    return join_text({candidate, " slot ", std::to_string(slot), " 策略拒绝执行"});
}

bool same_rows(const Plan& a, const Plan& b) {
    return std::ranges::equal(a->submissions, b->submissions, [](const Submission& x, const Submission& y) {
        return x.phase == y.phase && x.stream == y.stream && x.waits == y.waits;
    });
}

Index verify_slots(const Graph& graph, const Strategies& tracked, std::span<const Scheduled> decisions,
                   std::unordered_set<std::string>& ids) {
    const auto& gate = current_gate->gate;
    auto snapshot = gate->detach();
    CM_CHECK(!snapshot.invalid && snapshot.work && original(graph, snapshot.work->base.graph),
             "failed or unfinished schedule calls for ", graph->candidate_id);
    CM_CHECK(decisions.size() == snapshot.records.size() && tracked.size() == decisions.size(),
             "expected one decision per strategy");

    std::unordered_set<std::string> fresh;
    Index calls = 0;
    for (Index i = 0; i < decisions.size(); ++i) {
        auto call = dynamic_cast<const StrategyCall*>(tracked[i].get());
        CM_CHECK(call && call->gate == gate && call->slot == i, "mismatched strategy wrapper at slot ", i);
        auto& record = snapshot.records[i];
        const auto& [plan, rejection] = decisions[i];
        CM_CHECK(record.state != State::running && record.state != State::failed, "failed strategy ", i);
        if (record.state != State::idle) ++calls;
        // A discarded strategy result must be executable too.
        if (record.state == State::returned) check_plan(snapshot.work->base, record.last);
        if (!plan) {
            CM_CHECK(!rejection.empty(), "missing rejection at slot ", i);
            if (record.state == State::rejected) {
                try {
                    std::rethrow_exception(record.rejection);
                } catch (const StrategyRejected& error) {
                    CM_CHECK(rejection == reason(graph->candidate_id, i, error), "changed rejection at slot ", i);
                }
            }
        } else {
            CM_CHECK(rejection.empty(), "both a plan and a rejection at slot ", i);
            CM_CHECK(record.state == State::returned && owned(plan), "unverified plan at slot ", i);
            const auto& last = record.last;
            if (!original(plan, last)) {
                CM_CHECK(plan.get() != last.get() && original(plan->graph, last->graph) &&
                         plan->plan_id == slot_id(graph->candidate_id, i, last->plan_id) &&
                         plan->mock == last->mock && plan->strategy == last->strategy && same_rows(plan, last),
                         "changed strategy plan at slot ", i);
            }
            CM_CHECK(!ids.contains(plan->plan_id) && fresh.insert(plan->plan_id).second,
                     "duplicate plan id ", plan->plan_id);
        }
        record.last.reset();
    }
    const auto required = count_sum(ids.size(), fresh.size());
    if (required > ids.bucket_count()) ids.reserve(std::max(required, count_sum(ids.size(), ids.size())));
    try {
        ids.merge(fresh);
    } catch (...) {
        for (const auto& row : decisions)
            if (row.plan) ids.erase(row.plan->plan_id);
        throw;
    }
    return calls;
}

} // namespace costmodel::planning

namespace costmodel {

ScheduleBoundary::ScheduleBoundary() noexcept
    : gate(std::exchange(planning::current_gate, nullptr)), frame(std::exchange(planning::current, nullptr)) {}
ScheduleBoundary::~ScheduleBoundary() {
    planning::current_gate = gate;
    planning::current = frame;
}

std::shared_ptr<const Scheduler> make_scheduler() {
    return std::make_shared<Scheduler>();
}

std::vector<Plan> Scheduler::apply(Graph graph, const Strategies& selected) {
    planning::EntryBudget budget;
    planning::BindingCall entry;
    planning::resolve(entry, graph, selected);
    CM_CHECK(selected.empty() || owned(graph), "missing graph");
    std::vector<Plan> result;
    result.reserve(selected.size());
    for (const auto& rule : selected) {
        CM_CHECK(owned(rule), "missing schedule strategy");
        Plan plan;
        try {
            plan = rule->schedule(graph);
        } catch (const StrategyRejected&) {
            entry.accept();
            throw;
        }
        CM_CHECK(owned(plan) && original(plan->graph, graph), "strategy returned an invalid plan");
        result.push_back(std::move(plan));
    }
    entry.accept();
    return result;
}

std::vector<Scheduled> Scheduler::generate_plans(Graph graph, const Strategies& selected) const {
    using namespace planning;
    EntryBudget budget;
    BindingCall entry;
    auto work = resolve(entry, graph, selected);
    CM_CHECK(owned(graph), "missing graph");
    if (!work && !graph->mock) {
        for (const auto& rule : selected) CM_CHECK(owned(rule), "missing schedule strategy");
        work = std::make_shared<Work>(prepare_schedule(graph), true, 1);
    }
    std::vector<Scheduled> scheduled;
    scheduled.reserve(selected.size());
    for (Index i = 0; i < selected.size(); ++i) {
        const auto& rule = selected[i];
        CM_CHECK(owned(rule), "missing schedule strategy");
        auto call = dynamic_cast<const StrategyCall*>(rule.get());
        const Index slot = call ? call->slot : i;
        std::optional<Frame> frame;
        if (work) frame.emplace(*work, slot, rule.get());
        Plan plan;
        try {
            plan = rule->schedule(graph);
        } catch (const StrategyRejected& error) {
            auto message = graph->mock && error.message().empty() ? "strategy rejected"
                                                                 : reason(graph->candidate_id, slot, error);
            scheduled.push_back({{}, std::move(message)});
            continue;
        }
        if (graph->mock) {
            CM_CHECK(owned(plan) && original(plan->graph, graph), "strategy returned a plan for another graph");
            auto copy = std::make_shared<ExecutablePlan>(*plan);
            copy->plan_id = join_text({graph->candidate_id, "/", std::to_string(slot)});
            copy->mock = true;
            plan = std::move(copy);
        } else if (!original(plan, frame->built.lock())) {
            check_plan(work->base, plan);
            auto copy = std::make_shared<ExecutablePlan>(*plan);
            copy->plan_id = slot_id(graph->candidate_id, slot, plan->plan_id);
            plan = std::move(copy);
        }
        scheduled.push_back({std::move(plan), {}});
    }
    entry.accept();
    return scheduled;
}

std::vector<Scheduled> schedule_checked(const PredictRequest& request, const Scheduler& scheduler,
                                        RequestContext& ctx, Graph graph) {
    return planning::schedule_verified(request, scheduler, ctx, std::move(graph), {});
}

std::vector<Scheduled> planning::schedule_verified(const PredictRequest& request, const Scheduler& scheduler,
                                                    RequestContext& ctx, Graph graph, Structure verified) {
    EntryBudget budget;
    if (ctx.account) BudgetScope::current()->bind_account(ctx.account);
    auto base = prepare_schedule(graph, std::move(verified));
    CM_CHECK(base.refusal.empty(), base.refusal);
    auto work = std::make_shared<Work>(std::move(base), request.cache, ctx.workers,
                                      builtin_table(scheduler, request.strategies));
    auto gate = std::make_shared<CallGate>(work, request.strategies);
    GateScope scope(gate);
    Strategies tracked;
    tracked.reserve(request.strategies.size());
    for (Index i = 0; i < request.strategies.size(); ++i)
        tracked.push_back(std::make_shared<StrategyCall>(gate, i));
    std::vector<Scheduled> rows;
    try {
        rows = scheduler.generate_plans(graph, tracked);
        gate->seal();
    } catch (...) {
        gate->seal();
        throw;
    }
    if (work->retain) work->release_idle();
    auto& count = ctx.report.calls["strategy"];
    count = count_sum(count, verify_slots(graph, tracked, rows, ctx.ids));
    for (bool split : {false, true}) {
        auto name = split ? "schedule_two_stream" : "schedule_fifo";
        auto& hits = ctx.report.cache_hits[name];
        auto& misses = ctx.report.cache_misses[name];
        hits = count_sum(hits, work->hits[split]);
        misses = count_sum(misses, work->misses[split]);
        prediction::progress(name, "verified", rows.size(), request.cache, hits, misses);
    }
    return rows;
}

} // namespace costmodel
