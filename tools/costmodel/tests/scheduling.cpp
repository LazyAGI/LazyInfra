#include "common/request.hpp"
#include "common/thread.hpp"
#include "planning/dispatch.hpp"
#include "planning/scheduling.hpp"

#include <barrier>
#include <latch>
#include <thread>

namespace {
using namespace costmodel;
using Rules = Scheduler::Strategies;
using Decisions = std::vector<Scheduled>;

struct Delegate : Scheduler {
    using Callback = std::function<Decisions(Graph, const Rules&)>;
    Callback callback;
    explicit Delegate(Callback callback) : callback(std::move(callback)) {}
    Decisions generate_plans(Graph g, const Rules& rules) const override { return callback(g, rules); }
};

struct Rule : ScheduleStrategy {
    std::function<Plan(Graph)> callback;
    explicit Rule(std::function<Plan(Graph)> callback) : callback(std::move(callback)) {}
    Plan schedule(Graph g) const override { return callback(g); }
};

void invalid(auto run) {
    try {
        run();
    } catch (const StrategyRejected&) {
        throw;
    } catch (const flow::Error&) {
        return;
    }
    CM_THROW(std::logic_error, "expected backend error");
}

auto graph() {
    auto g = std::make_shared<DistributedIR>();
    g->candidate_id = "handoff";
    g->ranks = {{"gpu0", 128}, {"gpu1", 64}};
    g->profiles = {{0, 0, {}}};
    g->phases = {{0, "a", 0}, {0, "b", 0, {}, {0}}, {0, "c", 0},
                 {0, "d", 0, {}, {1, 4, 1}}, {1, "peer", 0}};
    g->exchanges = {{"group", "SendRecv", {1, 4}}};
    return g;
}

void verify_input() {
    size_t calls = 0;
    Delegate skip([&](Graph, const Rules&) {
        ++calls;
        return Decisions{};
    });
    PredictRequest request;
    RequestContext ctx;
    auto reject = [&](const Graph& g) {
        invalid([&] { schedule_checked(request, skip, ctx, g); });
        if (!g) return;
        // Inspected graphs still require device, hard-edge and rendezvous checks.
        auto structure = planning::inspect(*g);
        invalid([&] { planning::schedule_verified(request, skip, ctx, g, std::move(structure)); });
    };
    auto g = graph();
    g->phases[0].predecessors = {1};
    reject(g);
    g->phases[0].predecessors.clear();
    g->phases[1].predecessors = {4};
    reject(g);
    g = graph();
    g->ranks[1].device = "gpu0";
    reject(g);
    g->ranks[1].device.clear();
    reject(g);
    reject(std::make_shared<DistributedIR>());
    reject({});
    CM_CHECK_EQ(calls, 0);
    CM_CHECK(schedule_checked(request, skip, ctx, graph()).empty());
    CM_CHECK_EQ(calls, 1);

    g = graph();
    auto structure = planning::inspect(*g);
    auto buffer = structure.pred.data();
    auto base = planning::prepare_schedule(g, std::move(structure));
    CM_CHECK(base.structure.pred.data() == buffer);
    invalid([&] { planning::schedule_verified(request, skip, ctx, graph(), std::move(base.structure)); });
    CM_CHECK_EQ(calls, 1);
}

void verify_fill_limits(planning::Work& work) {
    std::mutex mutex;
    std::unordered_set<std::thread::id> workers;
    size_t active = 0, peak = 0;
    std::barrier first_job(2);
    std::latch entered(1), overlap(1);
    auto submit = [&](Index slot) {
        work.fill(slot, [&](size_t begin, size_t end) {
            auto id = std::this_thread::get_id();
            {
                std::lock_guard guard(mutex);
                workers.insert(id);
                peak = std::max(peak, ++active);
            }
            if (slot == 0) {
                first_job.arrive_and_wait();
                if (!begin) {
                    entered.count_down();
                    overlap.wait();
                }
            } else if (!begin) {
                overlap.count_down();
            }
            CM_CHECK(begin == 0 ? end == 3 : (begin == 3 && end == 5));
            work.fill(slot, [&](size_t first, size_t last) {
                CM_CHECK(std::this_thread::get_id() == id && first == 0 && last == 5);
            });
            std::lock_guard guard(mutex);
            --active;
        });
    };
    WorkerThread peer([&] {
        BudgetScope budget(work.account, {}, work.ledger);
        submit(0);
    });
    entered.wait();
    submit(1);
    peer.get();
    CM_CHECK_EQ(peak, 2);
    CM_CHECK_EQ(workers.size(), 2);
    CM_CHECK_EQ(active, 0);
    CM_CHECK(!work.pool);
}

void verify_concurrent_slots(bool cache) {
    PredictRequest request;
    auto split = make_strategy();
    request.strategies = {split, split, make_strategy(false)};
    request.cache = cache;
    RequestContext ctx;
    ctx.workers = 2;
    auto g = graph();
    Delegate concurrent([](Graph g, const Rules& rules) {
        planning::BindingCall entry;
        auto work = entry.check_table(g, rules);
        verify_fill_limits(*work);
        entry.accept();
        Decisions rows(3);
        std::barrier start(2);
        WorkerThread peer([&] {
            start.arrive_and_wait();
            auto slots = Scheduler{}.generate_plans(g, {rules[2], rules[1]});
            rows[2] = slots[0];
            rows[1] = slots[1];
        });
        start.arrive_and_wait();
        rows[0] = Scheduler{}.generate_plans(g, {rules[0]}).front();
        peer.get();
        return rows;
    });
    auto rows = schedule_checked(request, concurrent, ctx, g);
    CM_CHECK_EQ(rows.size(), 3);
    CM_CHECK_EQ(ctx.ids.size(), 3);
    CM_CHECK_EQ(ctx.report.calls.at("strategy"), 3);
    CM_CHECK_EQ(ctx.report.cache_hits.at("schedule_two_stream"), Index(cache));
    CM_CHECK_EQ(ctx.report.cache_misses.at("schedule_two_stream"), 2 - Index(cache));
    CM_CHECK_EQ(ctx.report.cache_misses.at("schedule_fifo"), 1);
    for (Index i = 0; i < rows.size(); ++i) {
        const auto& plan = rows[i].plan;
        const auto reference = request.strategies[i]->schedule(g);
        CM_CHECK(original(plan->graph, g));
        CM_CHECK_EQ(plan->plan_id, "7#handoff1#" + std::to_string(i) + (i == 2 ? "4#fifo" : "10#two-stream"));
        CM_CHECK_EQ(plan->submissions.size(), reference->submissions.size());
        for (size_t j = 0; j < plan->submissions.size(); ++j) {
            auto& a = plan->submissions[j];
            auto& b = reference->submissions[j];
            CM_CHECK(a.phase == b.phase && a.stream == b.stream && a.waits == b.waits);
        }
    }
}

void verify_origins() {
    PredictRequest request;
    auto split = make_strategy();
    request.strategies = {split, split};
    auto g = graph();
    RequestContext ctx;
    auto reject = [&](Delegate::Callback fn) {
        bool returned = false;
        Delegate delegate([&](Graph graph, const Rules& rules) {
            auto rows = fn(graph, rules);
            returned = true;
            return rows;
        });
        invalid([&] { schedule_checked(request, delegate, ctx, g); });
        CM_CHECK(returned);
        CM_CHECK(ctx.ids.empty() && ctx.report.calls["strategy"] == 0);
    };
    auto p = split->schedule(g);
    for (auto alias : {Graph(Graph{}, g.get()), Graph(std::make_shared<int>(), g.get())}) {
        auto copy = std::make_shared<ExecutablePlan>(*p);
        copy->graph = alias;
        auto foreign = std::make_shared<Rule>([&](Graph) { return copy; });
        invalid([&] { Scheduler::apply(g, {foreign}); });
        invalid([&] { Scheduler{}.generate_plans(g, {foreign}); });
        reject([&](Graph, const Rules& rules) {
            invalid([&] { rules[0]->schedule(alias); });
            return Decisions(2, {nullptr, "skipped"});
        });
    }
    auto unowned = std::make_shared<Rule>([&](Graph) { return Plan(Plan{}, p.get()); });
    invalid([&] { Scheduler::apply(g, {unowned}); });
    reject([&](Graph, const Rules&) { return Decisions{{p, ""}, {nullptr, "skipped"}}; });
    reject([](Graph g, const Rules& rules) {
        auto rows = Scheduler{}.generate_plans(g, rules);
        std::swap(rows[0], rows[1]);
        return rows;
    });
    reject([](Graph g, const Rules& rules) {
        auto rows = Scheduler{}.generate_plans(g, rules);
        auto raw = rows[1].plan.get();
        rows[1].plan = Plan(std::make_shared<int>(), raw);
        return rows;
    });
    reject([](Graph g, const Rules& rules) {
        auto rows = Scheduler{}.generate_plans(g, rules);
        invalid([&] { rules[1]->schedule(g); });
        return rows;
    });
    request.strategies[1] = std::make_shared<Rule>([&](Graph) {
        auto copy = std::make_shared<ExecutablePlan>(*p);
        copy->submissions.pop_back();
        return copy;
    });
    reject([](Graph g, const Rules& rules) {
        rules[1]->schedule(g);
        return Decisions{{rules[0]->schedule(g), ""}, {nullptr, "discarded"}};
    });
}

void verify_nested_request() {
    PredictRequest inner;
    inner.program = flow::Json::parse(R"({
        "entry":"Net", "inputs":["@x"], "exports":["y"], "outputs":{"y":"Net/a:0"},
        "records":{}, "communications":[],
        "flows":{"Net":{"layer":"Net","flow":"Net","inputs":["@x"],"outputs":["Net/a:0"],"wires":{}}},
        "operators":[{"path":"Net/a","line":1,"op":"Linear","args":{"out":4},"inputs":["@x"]}]})");
    auto hardware = std::make_shared<HardwareModel>();
    hardware->devices.push_back({"mock"});
    inner.hardware = hardware;
    auto workload = std::make_shared<Workload>();
    workload->microbatches.push_back({{2}, 2, {{"x", {{"shape", {1, 2, 8}}}}}});
    inner.workload = workload;
    inner.search_space.push_back({"single", flow::Mesh{}});
    inner.strategies.push_back(std::make_shared<MockStrategy>("single"));

    auto driver = CostModel::mock();
    Delegate nested([&](Graph g, const Rules& rules) {
        auto report = driver.predict(inner);
        CM_CHECK(report.mock && report.outcomes.size() == 1);
        inner.batch_size = 0;
        invalid([&] { driver.predict(inner); });
        return Scheduler{}.generate_plans(g, rules);
    });
    PredictRequest outer;
    outer.strategies = {make_strategy()};
    RequestContext ctx;
    auto rows = schedule_checked(outer, nested, ctx, graph());
    CM_CHECK_EQ(ctx.ids.size(), 1);
    CM_CHECK_EQ(rows.at(0).plan->plan_id, "7#handoff1#010#two-stream");
}

void verify_inline(size_t workers, size_t bytes, bool single_phase) {
    Ledger ledger(bytes);
    {
        BudgetScope budget(ledger.open(), {}, ledger);
        auto g = graph();
        if (single_phase) {
            g->phases.resize(1);
            g->exchanges.clear();
        }
        planning::Work work(planning::prepare_schedule(g), true, workers, true);
        const auto submitting = std::this_thread::get_id();
        size_t calls = 0;
        auto check = [&](size_t first, size_t last) {
            CM_CHECK(std::this_thread::get_id() == submitting);
            CM_CHECK(first == 0 && last == g->phases.size());
            CM_CHECK(BudgetScope::current()->account == budget.account);
            ++calls;
        };
        work.fill(0, [&](size_t first, size_t last) {
            check(first, last);
            work.fill(1, check);
        });
        CM_CHECK(calls == 2 && !work.pool);
        PredictRequest request;
        request.strategies = {make_strategy(), make_strategy(false)};
        RequestContext ctx;
        ctx.workers = workers;
        auto plans = schedule_checked(request, Scheduler{}, ctx, g);
        CM_CHECK_EQ(plans.size(), 2);
        for (const auto& row : plans) CM_CHECK_EQ(row.plan->submissions.size(), g->phases.size());
    }
    CM_CHECK(!ledger.usage().live && !ledger.usage().pending);
}

void verify_pool_pressure() {
    // Measure actual stack and allocator charges on this host. With enough
    // space for two stacks but little else, later slots must still succeed.
    auto g = graph();
    PredictRequest request;
    request.strategies = {make_strategy(), make_strategy(false), make_strategy(), make_strategy(false)};
    Ledger calibration(64 << 20);
    size_t stacks;
    {
        BudgetScope budget(calibration.open(), {}, calibration);
        planning::Work work(planning::prepare_schedule(g), true, 2, true);
        auto before = calibration.usage().live;
        work.fill(0, [](size_t, size_t) {});
        CM_CHECK(work.pool);
        stacks = calibration.usage().live - before;
        std::latch later(1);
        try {
            work.fill(1, [&](size_t begin, size_t) {
                if (!begin) later.wait();
                else later.count_down();
                throw begin;
            });
            CM_THROW(std::logic_error, "missing fill error");
        } catch (size_t first) {
            CM_CHECK_EQ(first, 0);
        }
        CM_CHECK_EQ(calibration.usage().live, before + stacks);
    }
    for (size_t extra : {0, 2048, 4096, 6144, 8192, 16384}) {
        Ledger ledger(stacks + extra);
        {
            BudgetScope budget(ledger.open(), {}, ledger);
            RequestContext ctx;
            ctx.workers = 2;
            auto plans = schedule_checked(request, Scheduler{}, ctx, g);
            CM_CHECK_EQ(plans.size(), 4);
            CM_CHECK_EQ(ctx.report.calls.at("strategy"), 4);
            CM_CHECK_EQ(ctx.report.cache_hits.at("schedule_two_stream"), 1);
            CM_CHECK_EQ(ctx.report.cache_hits.at("schedule_fifo"), 1);
            for (const auto& row : plans) CM_CHECK_EQ(row.plan->submissions.size(), 5);
        }
        CM_CHECK(!ledger.usage().live && !ledger.usage().pending);
    }
}

void verify_seal(bool unwind) {
    std::latch entered(1), resume(1);
    auto slow = std::make_shared<Rule>([&](Graph g) {
        entered.count_down();
        resume.wait();
        return make_strategy()->schedule(g);
    });
    std::shared_ptr<const ScheduleStrategy> saved;
    std::weak_ptr<const DistributedIR> weak;
    std::optional<WorkerThread> peer;
    {
        PredictRequest request;
        request.strategies = {slow};
        RequestContext ctx;
        auto g = graph();
        weak = g;
        Delegate early([&](Graph g, const Rules& rules) {
            saved = rules[0];
            peer.emplace([&, g] { saved->schedule(g); });
            entered.wait();
            return Decisions{{nullptr, "skipped"}};
        });
        struct Release {
            std::latch& resume;
            ~Release() { resume.count_down(); }
        } release{resume};
        invalid([&] { schedule_checked(request, early, ctx, g); });
        if (unwind) throw std::logic_error("seal assertion");
        CM_CHECK(ctx.ids.empty());
    }
    peer->get();
    CM_CHECK(weak.expired());
    invalid([&] { saved->schedule(graph()); });
}
} // namespace

int main() {
    verify_input();
    verify_concurrent_slots(true);
    verify_concurrent_slots(false);
    verify_origins();
    verify_nested_request();
    verify_inline(1, 64 << 10, false);
    verify_inline(2, 64 << 10, false);
    verify_inline(2, 64 << 20, true);
    verify_pool_pressure();
    verify_seal(false);
    try {
        verify_seal(true);
        CM_THROW(std::logic_error, "expected seal assertion");
    } catch (const std::logic_error& error) {
        CM_CHECK_EQ(std::string_view(error.what()), "seal assertion");
    }
}
