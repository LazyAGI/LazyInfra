#include "simulation/execution.hpp"

#include <chrono>
#include <condition_variable>
#include <list>

#include "common/request.hpp"
#include "common/thread.hpp"
#include "common/workers.hpp"
#include "progress.hpp"

namespace costmodel {
namespace simulation {
namespace {

// A replacement may forward its original plans to a built-in simulator on a
// different thread. Share options and counters only, never direct receipts.
struct Delegation {
    std::shared_ptr<Account> account;
    Index batch;
    size_t workers;
    bool cache;
    std::map<const ExecutablePlan*, Plan> plans;
    Prediction totals;
    std::mutex mutex;

    explicit Delegation(const RequestContext& ctx)
        : account(ctx.account), batch(ctx.batch->batch_id), workers(ctx.workers), cache(ctx.report.cache) {
        for (const auto& plan : ctx.plans) plans.emplace(plan.get(), plan);
    }

    bool includes(const Plan& plan) const {
        auto it = plans.find(plan.get());
        return it != plans.end() && original(it->second, plan);
    }
};

std::mutex registry_mutex;
std::list<std::shared_ptr<Delegation>> active_batches;

std::shared_ptr<Delegation> lookup(std::span<const Plan> plans, const std::shared_ptr<Account>& account) {
    if (plans.empty()) return {};
    std::lock_guard guard(registry_mutex);
    std::shared_ptr<Delegation> found;
    for (auto& batch : active_batches) {
        if (account && batch->account && account != batch->account) continue;
        if (!batch->includes(plans.front())) continue;
        for (auto& plan : plans) CM_CHECK(batch->includes(plan), "mixed simulation batches");
        CM_CHECK(!found, "ambiguous simulation batch");
        found = batch;
    }
    return found;
}

void merge(Prediction& target, const Prediction& from) {
    for (auto member : {&Prediction::cache_hits, &Prediction::cache_misses,
                        &Prediction::stage_ns, &Prediction::calls}) {
        for (const auto& [key, value] : from.*member) {
            auto& count = (target.*member)[key];
            if (member == &Prediction::calls && key.ends_with("_bits"))
                count = std::max(count, value);
            else count = count_sum(count, value);
        }
    }
}

struct Batch {
    std::vector<SimulationResult> rows;
    std::vector<Receipt> receipts;
    std::vector<Counters> counters;
};

size_t admitted_workers(std::span<const Prepared> specs, size_t limit, bool direct) {
    limit = std::min(limit, specs.size());
    if (limit <= 1) return 1;
    // Estimate only to limit parallelism. A short failure prefix can still fit
    // serially even if the complete timeline would exceed the budget.
    Bytes available = active_ledger().available();
    Bytes largest = 0;
    for (const auto& row : specs) {
        Bytes bytes = sizeof(SimulationResult) + sizeof(Counters) + (direct ? sizeof(Receipt) : 0);
        if (row.spec) {
            largest = std::max(largest, row.spec->workspace);
            const Bytes width = sizeof(TimelineEvent) + (direct ? sizeof(Action) : 0);
            bytes = host_bytes(row.spec->index->max_events, width, bytes);
        }
        if (bytes > available) return 1;
        available -= bytes;
    }
    if (largest >= available) return 1;
    const auto extra = host_bytes(1, WorkerThread::stack_bytes(), largest);
    return std::min<size_t>(limit, 1 + (available - largest) / extra);
}

Batch attempt(std::span<const Plan> plans, std::span<const Prepared> specs, size_t workers,
              const BatchStorage* storage, Index number, bool cache, const std::shared_ptr<Account>& account,
              Index& completed) {
    Batch batch;
    batch.rows.resize(plans.size());
    if (storage) batch.receipts.resize(plans.size());
    batch.counters.resize(plans.size());
    auto& ledger = active_ledger();
    const auto batch_id = host_progress.batch;
    std::mutex mutex;
    std::condition_variable changed;
    size_t next = 0;
    bool stopped = false;
    std::vector<std::exception_ptr> errors(workers);
    auto claim = [&](Ticket& work) {
        std::unique_lock guard(mutex);
        while (!stopped && next < plans.size()) {
            if (workers > 1 && specs[next].spec) {
                try {
                    work = ledger.reserve(specs[next].spec->workspace);
                } catch (HostLimit& error) {
                    if (next == completed) {
                        error.at_plan(plans[next]->plan_id, batch_id, next, number, 0);
                        throw;
                    }
                    changed.wait(guard);
                    continue;
                }
            }
            return next++;
        }
        return plans.size();
    };
    auto worker = [&](size_t id) {
        size_t i = plans.size();
        try {
            BudgetScope entry(account, {}, ledger);
            while (true) {
                Ticket work;
                i = claim(work);
                if (i == plans.size()) return;
                BudgetScope scope(account, std::move(work), ledger);
                remember_progress("simulate", "start", i);
                auto& row = batch.rows[i];
                Receipt* receipt = nullptr;
                if (storage) {
                    receipt = &batch.receipts[i];
                    *receipt = {storage->batch_id, number, i, plans[i], specs[i].spec};
                }
                Sink sink(row.timeline, receipt, storage);
                auto end = execute(plans[i], specs[i], sink, batch.counters[i]);
                row.plan = plans[i];
                row.status = end.status;
                row.step_ns = std::move(end.step);
                row.peak_bytes = std::move(end.peaks);
                row.diagnostic = std::move(end.diagnostic);
                if (row.status == Status::incomplete) std::vector<TimelineEvent>().swap(row.timeline);
                row.check();
                scope.ticket = {};
                std::lock_guard guard(mutex);
                prediction::progress("simulate", "done", ++completed, cache, specs[i].reused,
                                     !specs[i].reused, batch_id, number, i);
                changed.notify_all();
                i = plans.size();
            }
        } catch (HostLimit& error) {
            if (i < plans.size())
                error.at_plan(plans[i]->plan_id, batch_id, i, number,
                              batch.rows[i].timeline.size());
            errors[id] = std::current_exception();
        } catch (...) {
            errors[id] = std::current_exception();
        }
        std::lock_guard guard(mutex);
        stopped = true;
        changed.notify_all();
    };

    std::vector<WorkerThread> tasks;
    tasks.reserve(workers - 1);
    {
        // Start dispatch only once every stack has been admitted.
        std::lock_guard guard(mutex);
        try {
            for (size_t id = 1; id < workers; ++id)
                tasks.emplace_back([&, id] { worker(id); });
        } catch (...) {
            stopped = true;
            errors[0] = std::current_exception();
        }
    }
    if (!errors[0]) worker(0);
    for (auto& task : tasks) task.get();

    // A concurrent limit refusal must never mask an unrelated worker error.
    std::exception_ptr refused;
    for (const auto& error : errors) {
        if (!error) continue;
        try {
            std::rethrow_exception(error);
        } catch (const HostLimit&) {
            if (!refused) refused = error;
        }
    }
    if (refused) std::rethrow_exception(refused);
    return batch;
}

struct NativeSimulator final : Simulator {
    std::vector<SimulationResult> run_batch(std::span<const Plan> plans) const override {
        return costmodel::run(plans, nullptr);
    }
};

void collect(Prediction& report, const Counters& counts) {
    auto add = [&](const char* name, Index n) {
        auto& total = report.calls[name];
        total = count_sum(total, n);
    };
    add("sim_requests", counts.requests);
    add("sim_arrivals", counts.arrivals);
    add("sim_slot_checks", counts.slot_checks);
    add("sim_tree_visits", counts.tree_visits);
    add("sim_slot_audits", counts.audited);
    add("sim_rebased", counts.rebased);
    counts.widths.record(report, false);
}

}  // namespace

void Widths::record(Prediction& report, bool audit) const {
    auto maximum = [&](const char* name, Index value) {
        auto& peak = report.calls[name];
        peak = std::max(peak, value);
    };
    maximum(audit ? "sim_audit_numerator_bits" : "sim_numerator_bits", numerator);
    maximum(audit ? "sim_audit_denominator_bits" : "sim_denominator_bits", denominator);
    maximum(audit ? "sim_audit_intermediate_bits" : "sim_intermediate_bits", intermediate);
    maximum(audit ? "sim_audit_clock_product_bits" : "sim_clock_product_bits", clock_product);
}

std::vector<SimulationResult> delegate(const Simulator& simulator, RequestContext& ctx) {
    CM_CHECK(!ctx.direct_simulator && ctx.batch && ctx.batch->size == ctx.plans.size(),
             "invalid replacement simulation context");
    auto batch = std::make_shared<Delegation>(ctx);
    std::vector<SimulationResult> rows;
    {
        struct Registration {
            decltype(active_batches)::iterator it;
            ~Registration() {
                std::lock_guard guard(registry_mutex);
                active_batches.erase(it);
            }
        };
        std::unique_lock guard(registry_mutex);
        Registration registration{active_batches.insert(active_batches.begin(), batch)};
        guard.unlock();
        rows = simulator.run_batch(ctx.plans);
    }
    std::lock_guard guard(batch->mutex);
    CM_CHECK(batch.use_count() == 1, "simulation still running after callback");
    merge(ctx.report, batch->totals);
    return rows;
}
}  // namespace simulation

std::shared_ptr<const Simulator> make_simulator() {
    return std::make_shared<simulation::NativeSimulator>();
}

std::vector<SimulationResult> run(std::span<const Plan> plans, RequestContext* ctx) {
    auto* active = BudgetScope::current();
    auto account = active ? active->account : nullptr;
    if (ctx && ctx->account) account = ctx->account;
    auto delegated = ctx ? nullptr : simulation::lookup(plans, account);
    if (delegated && delegated->account) account = delegated->account;
    BudgetScope scope(account, {}, account ? *account->ledger : active_ledger());
    for (const auto& plan : plans) {
        CM_CHECK(owned(plan), "missing plan ownership");
        CM_CHECK(owned(plan->graph), "missing graph ownership");
    }
    auto* storage = ctx ? ctx->batch : nullptr;
    if (ctx) {
        CM_CHECK(ctx->direct_simulator && storage && storage->size == plans.size() &&
                 storage->attempt == 0 && storage->receipts.empty(), "invalid direct simulation context");
    }
    if (plans.empty()) {
        if (storage) storage->attempt = 1;
        return {};
    }
    if (!account) {
        account = scope.ledger.open();
        scope.bind_account(account);
    }
    const auto batch_id = storage ? storage->batch_id : delegated ? delegated->batch : 0;
    Prediction local;
    auto* report = ctx ? &ctx->report : delegated ? &local : nullptr;
    const bool cache = ctx ? ctx->report.cache : !delegated || delegated->cache;
    host_progress.batch = batch_id;
    remember_progress("sim_prepare", "start", batch_id);
    auto specs = simulation::prepare(plans, cache, report);
    const size_t limit = ctx ? ctx->workers : delegated ? delegated->workers : worker_limit();
    const size_t workers = simulation::admitted_workers(specs, limit, storage != nullptr);
    auto timed = [&](size_t threads, Index number) {
        using namespace std::chrono;
        const auto start = steady_clock::now();
        const char* name = number == 1 ? "sim_attempt" : "sim_retry";
        prediction::progress(name, "start", 0, cache, 0, 0, batch_id, number);
        // Allocate counters before entering the attempt. Recording its elapsed
        // time while unwinding must not replace the original quota exception.
        auto* stage = report ? &report->stage_ns[name] : nullptr;
        if (report) ++report->calls[name];
        auto record = [&] {
            if (!report) return;
            auto ns = duration_cast<nanoseconds>(steady_clock::now() - start).count();
            *stage = count_sum(*stage, ns);
        };
        Index completed = 0;
        try {
            auto result = simulation::attempt(plans, specs, threads, storage, number, cache, account, completed);
            record();
            return result;
        } catch (...) {
            prediction::progress(name, "cancel", completed, cache, 0, 0, batch_id, number);
            record();
            throw;
        }
    };
    simulation::Batch batch;
    Index number = 1;
    try {
        batch = timed(workers, number);
    } catch (const HostLimit&) {
        if (workers == 1) throw;
        CM_CHECK(!storage || (storage->batch_id == batch_id && !storage->attempt && storage->receipts.empty()));
        number = 2;
        batch = timed(1, number);
    }
    if (report)
        for (const auto& counts : batch.counters) simulation::collect(*report, counts);
    if (delegated) {
        std::lock_guard guard(delegated->mutex);
        simulation::merge(delegated->totals, local);
    }
    if (ctx) {
        CM_CHECK(ctx->batch == storage && storage->batch_id == batch_id);
        storage->receipts.swap(batch.receipts);
        storage->attempt = number;
    }
    prediction::progress(number == 1 ? "sim_attempt" : "sim_retry", "commit", plans.size(), cache,
                         0, 0, batch_id, number);
    return std::move(batch.rows);
}

}  // namespace costmodel
