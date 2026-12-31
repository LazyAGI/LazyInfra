#include "simulation/execution.hpp"

#include <chrono>

#include "common/request.hpp"
#include "common/thread.hpp"
#include "common/workers.hpp"
#include "progress.hpp"

namespace costmodel {
namespace simulation {
namespace {

struct Batch {
    std::vector<SimulationResult> rows;
    std::vector<Receipt> receipts;
    std::vector<Counters> counters;
};

Batch attempt(std::span<const Plan> plans, std::span<const Prepared> specs, size_t workers,
              const BatchStorage* storage, Index number, bool cache, const std::shared_ptr<Account>& account) {
    Batch batch;
    batch.rows.resize(plans.size());
    if (storage) batch.receipts.resize(plans.size());
    batch.counters.resize(plans.size());
    auto& ledger = active_ledger();
    std::atomic<size_t> next{0};
    std::atomic<bool> stopped{false};
    std::vector<std::exception_ptr> errors(workers);
    auto worker = [&](size_t id) {
        try {
            BudgetScope scope(account, {}, ledger);
            while (!stopped.load()) {
                const auto i = next.fetch_add(1);
                if (i >= plans.size()) break;
                auto& row = batch.rows[i];
                Receipt* receipt = nullptr;
                if (storage) {
                    receipt = &batch.receipts[i];
                    *receipt = {storage->batch_id, number, i, plans[i], specs[i].spec};
                }
                Sink sink(row.timeline, receipt);
                auto end = execute(plans[i], specs[i], sink, batch.counters[i]);
                row.plan = plans[i];
                row.status = end.status;
                row.step_ns = std::move(end.step);
                row.peak_bytes = std::move(end.peaks);
                row.diagnostic = std::move(end.diagnostic);
                if (row.status == Status::incomplete) std::vector<TimelineEvent>().swap(row.timeline);
                row.check();
                prediction::progress("simulate", "done", i + 1, cache, specs[i].reused, !specs[i].reused);
            }
        } catch (...) {
            stopped.store(true);
            errors[id] = std::current_exception();
        }
    };

    std::vector<WorkerThread> tasks;
    tasks.reserve(workers - 1);
    try {
        for (size_t id = 1; id < workers && !stopped.load(); ++id)
            tasks.emplace_back([&, id] { worker(id); });
    } catch (...) {
        stopped.store(true);
        errors[0] = std::current_exception();
    }
    if (!errors[0]) worker(0);
    for (auto& task : tasks) task.get();

    // A concurrent limit refusal must never mask an unrelated worker error.
    bool refused = false;
    for (const auto& error : errors) {
        if (!error) continue;
        try {
            std::rethrow_exception(error);
        } catch (const HostLimit&) {
            refused = true;
        }
    }
    if (refused) throw HostLimit();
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
}

}  // namespace
}  // namespace simulation

std::shared_ptr<const Simulator> make_simulator() {
    return std::make_shared<simulation::NativeSimulator>();
}

std::vector<SimulationResult> run(std::span<const Plan> plans, RequestContext* ctx) {
    for (const auto& plan : plans) {
        CM_CHECK(owned(plan), "missing plan ownership");
        CM_CHECK(owned(plan->graph), "missing graph ownership");
    }
    auto* storage = ctx ? ctx->batch : nullptr;
    if (ctx) {
        CM_CHECK(ctx->direct_simulator && storage && storage->size == plans.size() &&
                 storage->attempt == 0 && storage->receipts.empty(), "invalid direct simulation context");
    }
    const auto batch_id = storage ? storage->batch_id : 0;
    auto* active = BudgetScope::current();
    auto account = ctx ? ctx->account : active ? active->account : active_ledger().open();
    BudgetScope scope(account, {}, active_ledger());
    const bool cache = !ctx || ctx->report.cache;
    auto specs = simulation::prepare(plans, cache, ctx ? &ctx->report : nullptr);
    const size_t limit = ctx ? ctx->workers : worker_limit();
    const size_t workers = std::max<size_t>(1, std::min(plans.size(), limit));
    auto timed = [&](size_t threads, Index number) {
        using namespace std::chrono;
        const auto start = steady_clock::now();
        auto record = [&] {
            if (!ctx) return;
            auto ns = duration_cast<nanoseconds>(steady_clock::now() - start).count();
            auto& stage = ctx->report.stage_ns[number == 1 ? "sim_attempt" : "sim_retry"];
            stage = count_sum(stage, ns);
            ++ctx->report.calls[number == 1 ? "sim_attempt" : "sim_retry"];
        };
        try {
            auto result = simulation::attempt(plans, specs, threads, storage, number, cache, account);
            record();
            return result;
        } catch (const HostLimit&) {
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
    if (ctx) {
        CM_CHECK(ctx->batch == storage && storage->batch_id == batch_id);
        for (const auto& counts : batch.counters) simulation::collect(ctx->report, counts);
        storage->receipts.swap(batch.receipts);
        storage->attempt = number;
    }
    return std::move(batch.rows);
}

}  // namespace costmodel
