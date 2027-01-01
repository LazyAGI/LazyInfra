#include "common/request.hpp"
#include "common/thread.hpp"
#include "simulation/engine.hpp"

#include <algorithm>
#include <barrier>
#include <bit>

using namespace costmodel;

namespace {

constexpr auto slot = ResourceKind::sm_slots;
constexpr auto hbm = ResourceKind::hbm;

Plan plan(Graph graph, std::vector<Submission> rows) {
    return std::make_shared<ExecutablePlan>(graph, "plan", "manual", std::move(rows));
}

void rejects(auto check) {
    try {
        check();
    } catch (const flow::Error&) {
        return;
    }
    CM_THROW(flow::Error, "invalid evidence accepted");
}

struct Trial {
    std::vector<Plan> plans;
    RequestContext ctx;
    BatchStorage storage;
    std::vector<SimulationResult> results;

    explicit Trial(std::vector<Plan> batch, bool cache = true, size_t workers = 2,
                   decltype(BatchStorage::before_growth) observe = {})
        : plans(std::move(batch)), storage(7, plans.size()) {
        ctx.direct_simulator = true;
        ctx.report.cache = cache;
        ctx.workers = workers;
        ctx.batch = &storage;
        storage.before_growth = std::move(observe);
        results = run(plans, &ctx);
        verify();
        replay();
    }

    void verify() { verify_batch(plans, results, ctx); }

    void replay() {
        RequestContext external;
        BatchStorage fresh(8, plans.size());
        external.batch = &fresh;
        verify_batch(plans, results, external);
        CM_CHECK(external.report.calls["sim_replay"] == plans.size());
    }

    void corrupt(auto edit) {
        auto valid = results.back();
        edit(results.back());
        rejects([&] { verify(); });
        rejects([&] { replay(); });
        results.back() = std::move(valid);
    }
};

Plan transfer() {
    auto graph = std::make_shared<DistributedIR>();
    graph->ranks = {{"a", 31}, {"b", 16}};
    graph->resources = {{"bus", hbm, 4}, {"slots", slot, 2}};
    graph->profiles = {{0, 0, {}}, {0, 15, {{slot, 1}, {hbm, 1}, {hbm, 3}}},
                       {Exact(1, 3), 0, {{slot, 1}, {hbm, 8}}}};
    graph->allocations = {{0, 16, true}, {1, 16, false}};
    graph->phases = {{1, "reply", 2, {1, 0}, {}, {}, {{1, 1, 0, 0, 0}}},
                     {0, "request", 1, {1, 0, 0}, {2, 2}, {{0, 0, 0, 0, 16}}},
                     {0, "resident", 0, {}, {}, {{0, 0, 0, 0, 0}}}};
    graph->exchanges = {{"pair", "SendRecv", {1, 0}}};
    return plan(graph, {{2, 42}, {1, 42, {2}}, {0, 42}});
}

void batch_evidence() {
    auto a = transfer();
    auto b = plan(a->graph, {{2, 42}, {1, 7}, {0, 7}});
    Trial trial({a, b, a});
    CM_CHECK(trial.ctx.report.cache_hits["sim_graph"] == 2 && trial.ctx.report.cache_hits["sim_plan"] == 1);
    CM_CHECK(trial.results.front().step_ns == 3);
    CM_CHECK(trial.results.front().peak_bytes == std::vector<Bytes>({31, 16}));
    for (const auto& row : trial.results) {
        std::vector<std::pair<TimeNs, std::string>> workspace;
        for (const auto& item : row.timeline) {
            if (!item.kind.starts_with("workspace")) continue;
            CM_CHECK(item.phase == 1 && item.rank == 0 && item.amount == 15);
            CM_CHECK(!item.allocation && !item.resource);
            workspace.emplace_back(item.at_ns, item.kind);
        }
        const decltype(workspace) expected{{0, "workspace_take"}, {Exact(5, 3), "workspace_free"}};
        CM_CHECK(workspace == expected);
    }
    auto& proof = trial.storage.receipts;
    std::swap(proof.front(), proof.back());
    rejects([&] { trial.verify(); });
    std::swap(proof.front(), proof.back());
    ++proof.back().attempt;
    rejects([&] { trial.verify(); });
    --proof.back().attempt;
    --proof.back().batch_id;
    rejects([&] { trial.verify(); });
    ++proof.back().batch_id;
    trial.corrupt([](auto& row) { row.timeline.pop_back(); });
    trial.corrupt([](auto& row) { row.timeline.back().kind = "ready"; });
    trial.corrupt([](auto& row) { std::swap(row.timeline[0], row.timeline[1]); });
    trial.corrupt([](auto& row) { row.timeline[1].amount += 1; });
    trial.corrupt([](auto& row) { row.diagnostic = "oom"; });
    trial.corrupt([](auto& row) { row.peak_bytes.pop_back(); });
    trial.corrupt([](auto& row) { row.status = static_cast<Status>(99); });
    trial.corrupt([](auto& row) {
        for (auto& event : row.timeline) ++event.at_ns;
        ++*row.step_ns;
    });
    trial.corrupt([](auto& row) {
        row = {row.plan, Status::out_of_memory, {}, {0, 0}, {}, "oom 0/1 0 0 0 32 31"};
    });
    trial.corrupt([](auto& row) {
        row = {row.plan, Status::incomplete, {}, {}, {}, "incomplete zero"};
    });
    auto other = std::make_shared<int>();
    trial.corrupt([&](auto& row) { row.plan = Plan(other, a.get()); });
    trial.verify();
    proof.pop_back();
    rejects([&] { trial.verify(); });

    auto unowned = plan(Graph(Graph{}, a->graph.get()), {});
    for (bool cache : {false, true}) {
        for (const Plan& invalid : {Plan(Plan{}, a.get()), unowned}) {
            std::vector<Plan> plans{a, invalid, a};
            rejects([&] { make_simulator()->run_batch(plans); });
            rejects([&] { Trial bad(plans, cache); });
        }
    }
    auto retained = [] {
        auto p = transfer();
        std::vector<Plan> batch{p, p};
        return make_simulator()->run_batch(batch).back();
    }();
    CM_CHECK(retained.plan->graph->phases.size() == 3);
}

void corrupt_admission() {
    auto graph = std::make_shared<DistributedIR>();
    graph->ranks = {{"a", 0}};
    graph->profiles = {{1, 0, {}}};
    graph->phases = {{0, "a", 0}, {0, "b", 0}};
    std::vector<Submission> submissions{{0, 0}, {1, 1}};
    auto corrupt = [&](std::vector<Index> order, bool delay) {
        Trial trial({plan(graph, submissions)});
        auto& proof = trial.storage.receipts.front();
        auto& row = trial.results.front();
        CM_CHECK(row.step_ns == 1 && proof.actions.size() == 8);
        const auto actions = proof.actions;
        const auto events = row.timeline;
        for (Index i = 0; i < order.size(); ++i) {
            proof.actions[i] = actions[order[i]];
            row.timeline[i] = events[order[i]];
        }
        if (delay) {
            proof.clocks = {{0, 0}, {3, 1}, {6, 2}};
            row.step_ns = 2;
            for (Index i = 3; i < order.size(); ++i) row.timeline[i].at_ns = i < 6 ? 1 : 2;
        }
        rejects([&] { trial.verify(); });
        rejects([&] { trial.replay(); });
    };
    corrupt({0, 1, 3, 2, 4, 5, 6, 7}, false);  // Simultaneous starts reversed.
    corrupt({0, 2, 1, 3, 4, 5, 6, 7}, false);  // Late readiness.
    corrupt({0, 1, 2, 4, 6, 3, 5, 7}, true);   // Second start delayed to 1 ns.

    graph->resources = {{"slot", slot, 1}};
    graph->profiles[0].demands = {{slot, 1}};
    for (auto& p : graph->phases) p.resources = {0};
    Trial waiting({plan(graph, submissions)});
    auto& proof = waiting.storage.receipts.front();
    auto& events = waiting.results.front().timeline;
    CM_CHECK(events.at(4).kind == "wait_slot");
    events.erase(events.begin() + 4);
    proof.actions.erase(proof.actions.begin() + 4);
    for (auto& [at, time] : proof.clocks)
        if (at > 4) --at;
    rejects([&] { waiting.verify(); });
    rejects([&] { waiting.replay(); });
}

void simultaneous_rates() {
    auto graph = std::make_shared<DistributedIR>();
    graph->ranks = {{"a", 0}, {"b", 0}};
    graph->resources = {{"bus", ResourceKind::link, 4}};
    graph->profiles = {{128, 0, {{ResourceKind::link, 64}}}};
    graph->phases = {{0, "send", 0, {0}}, {1, "reply", 0, {0}}};
    graph->exchanges = {{"pair", "SendRecv", {1, 0}}};
    auto p = plan(graph, {{0, 0}, {1, 0}});
    using Point = std::tuple<TimeNs, Index, std::string, Exact>;
    const std::vector<Point> expected{
        {128, 0, "join", 64}, {128, 0, "rate", 4}, {128, 1, "join", 64}, {128, 1, "rate", 2},
        {160, 0, "leave", 64}, {160, 0, "rate", 4}, {160, 1, "leave", 64}, {160, 1, "rate", 0}};
    for (bool cache : {false, true}) {
        Trial trial({p, p}, cache);
        for (const auto& row : trial.results) {
            CM_CHECK(row.step_ns == 160);
            std::vector<Point> observed;
            for (const auto& event : row.timeline) {
                if (!event.resource) continue;
                CM_CHECK(*event.resource == 0 && !event.allocation && event.rank == event.phase);
                observed.emplace_back(event.at_ns, event.phase, event.kind, event.amount);
            }
            CM_CHECK(observed == expected);
        }
    }
}

void sparse_streams() {
    const auto last = std::numeric_limits<Index>::max();
    auto graph = std::make_shared<DistributedIR>();
    graph->ranks = {{"a", 0}, {"b", 0}};
    graph->profiles = {{Exact(1, 3), 0, {}}, {Exact(2, 6), 0, {}}, {Exact(1, 4), 0, {}}};
    graph->phases = {{0, "tail", 1}, {1, "remote", 0}, {0, "first", 0}, {0, "other", 2}};
    auto p = plan(graph, {{2, last}, {3, 0}, {1, last}, {0, last}});
    for (bool cache : {true, false}) {
        Trial trial({p, p}, cache);
        CM_CHECK(trial.ctx.report.cache_misses["sim_profile"] == (cache ? 2 : 8));
        CM_CHECK(trial.ctx.report.cache_misses["sim_binding"] == (cache ? 2 : 8));
        for (const auto& row : trial.results) {
            CM_CHECK(row.step_ns == Exact(2, 3));
            std::vector<Index> order;
            for (const auto& item : row.timeline)
                if (item.kind == "start") order.push_back(item.phase);
            CM_CHECK(order == std::vector<Index>({1, 2, 3, 0}));
        }
    }
}

void delegated_cache() {
    struct Forward : Simulator {
        std::vector<SimulationResult> run_batch(std::span<const Plan> plans) const override {
            std::vector<SimulationResult> rows;
            WorkerThread worker([&] { rows = make_simulator()->run_batch(plans); });
            worker.get();
            return rows;
        }
    } forward;
    auto simulator = make_simulator();
    auto p = transfer();
    Trial single({p});
    for (bool cache : {false, true}) {
        for (auto* backend : {simulator.get(), static_cast<const Simulator*>(&forward)}) {
            RequestContext ctx;
            ctx.account = active_ledger().open();
            ctx.report.cache = cache;
            for (Index size : {3, 1}) {
                ctx.plans.assign(size, p);
                BatchStorage storage(ctx.next_batch++, size);
                ctx.batch = &storage;
                auto rows = simulation::delegate(*backend, ctx);
                CM_CHECK(!storage.attempt && storage.receipts.empty());
                verify_batch(ctx.plans, rows, ctx);
            }
            for (auto key : {"sim_graph", "sim_plan"}) {
                CM_CHECK(ctx.report.cache_hits[key] == (cache ? 2 : 0));
                CM_CHECK(ctx.report.cache_misses[key] == (cache ? 2 : 4));
            }
            CM_CHECK(ctx.report.calls["sim_attempt"] == 2 && ctx.report.calls["sim_replay"] == 4);
            for (auto name : {"sim_numerator_bits", "sim_denominator_bits", "sim_intermediate_bits",
                              "sim_clock_product_bits"})
                CM_CHECK(ctx.report.calls.at(name) == single.ctx.report.calls.at(name));
        }
    }
    Ledger ledger(1);
    BudgetScope scope({}, {}, ledger);
    CM_CHECK(simulator->run_batch({}).empty() && ledger.usage().peak == 0);
}

void budget_retry() {
    auto p = transfer();
    Ledger narrow(192 * 1024);
    {
        BudgetScope scope(narrow.open(), {}, narrow);
        Trial limited({p, p, p});
        CM_CHECK(limited.storage.attempt == 1 && !limited.ctx.report.calls.contains("sim_retry"));
    }
    CM_CHECK(narrow.usage().peak && !narrow.usage().live && !narrow.usage().pending);
    HostQuota quota{192 * 1024, 0};
    Ledger shared(WorkerThread::stack_bytes() + (1 << 20), &quota);
    {
        BudgetScope scope(shared.open(), {}, shared);
        Trial limited({p, p, p});
        CM_CHECK(limited.storage.attempt == 1 && !limited.ctx.report.calls.contains("sim_retry"));
    }
    CM_CHECK(!quota.used && shared.available() == quota.limit);

    Ledger ledger(WorkerThread::stack_bytes() + (1 << 20));
    {
        BudgetScope scope(ledger.open(), {}, ledger);
        // Position 0 must have finished before both remaining instances can
        // reach a timeline growth with their own live states and receipts.
        std::barrier together(2);
        bool unrelated = false;
        std::atomic<int> joined = 0;
        auto pressure = [&](const simulation::Receipt& proof) {
            if (proof.attempt != 1 || !proof.index || proof.actions.size() != 9) return;
            ++joined;
            together.arrive_and_wait();
            if (unrelated && proof.index == 2) throw ThreadError("parallel failure", EINVAL);
            auto growth = ledger.reserve(ledger.usage().limit);
        };
        Trial large({p, p, p}, true, 2, pressure);
        CM_CHECK(joined == 2 && large.ctx.report.calls["sim_attempt"] == 1);
        CM_CHECK(large.storage.attempt == 2 && large.ctx.report.calls["sim_retry"] == 1);
        for (const auto& proof : large.storage.receipts) CM_CHECK(proof.attempt == 2);
        for (Index i = 0; i < 3; ++i) {
            large.storage.take(i);
            rejects([&] { large.storage.take(i); });
        }
        Trial tail({p});
        CM_CHECK(tail.storage.attempt == 1);
        tail.storage.receipts[0] = large.storage.receipts[0];
        rejects([&] { tail.verify(); });

        unrelated = true;
        bool propagated = false;
        try {
            Trial conflict({p, p, p}, true, 2, pressure);
        } catch (const ThreadError& e) {
            propagated = std::string_view(e.what()).starts_with("parallel failure");
        }
        CM_CHECK(joined == 4 && propagated);
    }
    const auto usage = ledger.usage();
    CM_CHECK(usage.peak && usage.live == 0 && usage.pending == 0);
    Ledger tiny(512);
    std::vector<Plan> plans{p};
    bool refused = false;
    try {
        BudgetScope scope(tiny.open(), {}, tiny);
        make_simulator()->run_batch(plans);
    } catch (const HostLimit&) {
        refused = true;
    }
    CM_CHECK(refused && !tiny.usage().live && !tiny.usage().pending);
}

void failure_prefixes() {
    auto base = transfer();
    auto tight = std::make_shared<DistributedIR>(*base->graph);
    tight->ranks[0].capacity_bytes = 30;
    tight->ranks[1].capacity_bytes = 15;
    auto registered = std::make_shared<DistributedIR>(*tight);
    registered->ranks[0].capacity_bytes = 15;
    auto invalid = std::make_shared<DistributedIR>(*tight);
    invalid->exchanges[0].endpoints = {0};
    auto empty = std::make_shared<DistributedIR>();
    auto zero = std::make_shared<DistributedIR>();
    zero->ranks = {{"a", 0}};
    zero->profiles = {{0, 0, {}}};
    zero->phases = {{0, "publish", 0}};
    auto stalled = std::make_shared<DistributedIR>(*zero);
    stalled->resources = {{"slot", slot, 1}};
    stalled->profiles.push_back({1, 0, {{slot, 2}}});
    stalled->phases.push_back({0, "blocked", 1, {0}, {0}});
    Trial batch({plan(empty, {}), plan(zero, {{0, 0}}), plan(invalid, base->submissions),
                 plan(stalled, {{0, 0}, {1, 0}}), plan(registered, base->submissions),
                 plan(tight, base->submissions)}, false);
    const auto& rows = batch.results;
    CM_CHECK(rows[0].diagnostic == "incomplete empty");
    CM_CHECK(rows[1].diagnostic == "incomplete zero" && rows[1].timeline.empty());
    CM_CHECK(!batch.storage.receipts[1].actions.empty());
    CM_CHECK(rows[2].diagnostic.starts_with("incomplete invalid exchanges 0\n"));
    CM_CHECK(rows[3].diagnostic.starts_with("blocked 0/1 1\n"));
    CM_CHECK(rows[3].diagnostic == "blocked 0/1 1\nrank 0 stream 0 head 1 group 1 predecessors waits"
                                   "\ngroup 1 resource 0 needs 2 free 1");
    CM_CHECK(rows[4].diagnostic == "oom 0/1 0 2 0 16 15");
    CM_CHECK(rows[5].diagnostic == "oom 0/1 0 0 16 15 30");
    batch.results.back().diagnostic += "\nmore detail";
    batch.verify();
    batch.replay();
    batch.corrupt([](auto& row) { row.diagnostic = "oom 0/1 1 0 0 16 15"; });
}

void queue_order() {
    auto graph = std::make_shared<DistributedIR>();
    graph->ranks = {{"a", 0}};
    graph->resources = {{"A", slot, 1}, {"B", slot, 3}};
    graph->profiles = {{1, 0, {{slot, 1}}}, {3, 0, {{slot, 1}}},
                       {1, 0, {{slot, 1}, {slot, 3}}}, {1, 0, {{slot, 1}, {slot, 1}}}};
    graph->phases = {{0, "zero", 0, {0}}, {0, "one", 1, {1}},
                     {0, "large", 2, {0, 1}}, {0, "small", 3, {0, 1}}};
    Trial trial({plan(graph, {{0, 0}, {1, 1}, {2, 2}, {3, 3}})});
    CM_CHECK(trial.ctx.report.calls["sim_slot_checks"] == 10);
    CM_CHECK(trial.results.front().step_ns == 4);
    std::vector<Index> order;
    for (auto& event : trial.results.front().timeline)
        if (event.kind == "start") order.push_back(event.phase);
    CM_CHECK(order == std::vector<Index>({0, 1, 3, 2}));
}

void exchanges_and_zero_endpoints() {
    auto graph = std::make_shared<DistributedIR>();
    graph->ranks = {{"a", 0}, {"b", 0}};
    graph->resources = {{"bus", hbm, 4}};
    graph->profiles = {{2, 0, {}}, {0, 0, {{hbm, 12}}}, {0, 0, {}}};
    graph->phases = {{1, "wait", 0}, {0, "send", 1, {0}}, {1, "zero", 2, {}, {0}}};
    graph->exchanges = {{"group", "SendRecv", {2, 1}}};
    std::vector<Submission> rows{{0, 7}, {1, 7}, {2, 7}};
    std::vector<Plan> batch;
    for (auto ends : std::vector<std::vector<Index>>{{}, {1}, {1, 1}, {0, 2}, {1, 3}}) {
        auto invalid = std::make_shared<DistributedIR>(*graph);
        invalid->exchanges.front().endpoints = ends;
        batch.push_back(plan(invalid, rows));
    }
    auto duplicate = std::make_shared<DistributedIR>(*graph);
    duplicate->exchanges.push_back({"group", "collective", {1}});
    batch.push_back(plan(duplicate, rows));
    batch.push_back(plan(graph, rows));
    Trial trial(batch);
    for (size_t i = 0; i + 1 < batch.size(); ++i) {
        const auto& row = trial.results[i];
        CM_CHECK(row.status == Status::incomplete && row.timeline.empty() && row.peak_bytes.empty());
        CM_CHECK(row.diagnostic.starts_with("incomplete invalid exchanges "));
    }
    const auto& success = trial.results.back();
    CM_CHECK(success.step_ns == 5);
    std::vector<std::string> at_two;
    for (const auto& event : success.timeline)
        if (event.at_ns == 2) at_two.push_back(event.kind + std::to_string(event.phase));
    CM_CHECK(at_two == std::vector<std::string>({"launch_end0", "done0", "ready2", "arrive2", "meet2",
                                                "start1", "start2", "launch_end1", "join1", "rate1",
                                                "launch_end2", "done2"}));
}

void wide_bytes() {
    auto graph = std::make_shared<DistributedIR>();
    const auto maximum = std::numeric_limits<Bytes>::max();
    graph->ranks = {{"a", maximum}};
    graph->allocations = {{0, maximum, true}, {0, 0, false}, {0, 2, true}};
    graph->profiles = {{1, 3, {}}};
    graph->phases = {{0, "publish", 0, {}, {}, {},
                      {{0, 0, 0, maximum, 0}, {0, 0, 0, 0, maximum}, {1, 1, 0, 0, 0}, {2, 2, 0, 0, 0}}}};
    auto invalid = std::make_shared<DistributedIR>(*graph);
    invalid->phases[0].writes[0].bytes = 1;
    Trial trial({plan(invalid, {{0, maximum}}), plan(graph, {{0, maximum}})});
    CM_CHECK(trial.results.front().diagnostic.starts_with("incomplete invalid phases 0\n"));
    CM_CHECK(trial.results.back().diagnostic == "oom 0/1 0 0 0 18446744073709551620 18446744073709551615");
}

constexpr Index primes[] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59};

void multi_limb_width() {
    auto graph = std::make_shared<DistributedIR>();
    graph->ranks = {{"a", 0}};
    const Exact duration(boost::multiprecision::cpp_int(1) << 130,
                         (boost::multiprecision::cpp_int(1) << 260) + 1);
    graph->profiles = {{duration, 0, {}}};
    graph->phases = {{0, "delay", 0}};
    Trial trial({plan(graph, {{0, 0}})});
    CM_CHECK(trial.results.front().step_ns == duration);
    for (std::string prefix : {"sim_", "sim_audit_"}) {
        CM_CHECK(trial.ctx.report.calls.at(prefix + "numerator_bits") == 131);
        CM_CHECK(trial.ctx.report.calls.at(prefix + "denominator_bits") == 261);
    }
    auto overlap = std::make_shared<DistributedIR>();
    overlap->ranks = graph->ranks;
    const boost::multiprecision::cpp_int p = boost::multiprecision::cpp_int(1) << 130;
    overlap->profiles = {{Exact(p + 1, p), 0, {}}, {Exact(p + 2, p + 1), 0, {}}};
    overlap->phases = {{0, "last", 0}, {0, "first", 1}};
    Trial close({plan(overlap, {{0, 0}, {1, 1}})});
    CM_CHECK(close.results.front().step_ns == Exact(p + 1, p));
    for (std::string prefix : {"sim_", "sim_audit_"})
        CM_CHECK(close.ctx.report.calls.at(prefix + "clock_product_bits") == 261);
}

void overlap_events(const SimulationResult& row, Index copies, Index rounds) {
    Index cursor = 0, active = 0;
    auto event = [&](const TimeNs& time, Index p, std::string_view kind, std::optional<Index> u = {},
                     const Exact& amount = 0) {
        const auto& item = row.timeline.at(cursor++);
        CM_CHECK(item.at_ns == time && item.rank == 0 && item.phase == p && item.kind == kind);
        CM_CHECK(item.resource == u && !item.allocation && item.amount == amount);
    };
    auto rate = [&](const TimeNs& time, Index p) {
        event(time, p, "rate", 0, active ? Exact(2 * copies, active) : Exact(0));
    };
    auto join = [&](const TimeNs& time, Index p, Index amount) {
        event(time, p, "launch_end");
        event(time, p, "join", 0, amount);
        ++active;
        rate(time, p);
    };
    auto leave = [&](const TimeNs& time, Index first, Index amount) {
        for (Index p = first; p < first + copies; ++p) {
            event(time, p, "leave", 0, amount);
            --active;
            rate(time, p);
        }
        for (Index p = first; p < first + copies; ++p) event(time, p, "done");
    };
    const Index phases = (2 * rounds + 1) * copies;
    for (Index p = 0; p < phases; ++p) event(0, p, "ready");
    for (Index p = 0; p < phases; ++p) {
        event(0, p, "start");
        if (p < copies) join(0, p, 1);
    }
    for (Index i = 0; i < rounds; ++i) {
        const Index a = 2 * i * copies, b = a + copies;
        const Exact delay(1, primes[i]);
        for (Index j = 0; j < copies; ++j) join(3 * i + delay, b + j, 4);
        leave(3 * i + 1 - delay, a, i ? 2 : 1);
        for (Index j = 0; j < copies; ++j) join(3 * i + 2, b + copies + j, 2);
        leave(3 * i + 3, b, 4);
    }
    leave(3 * rounds + Exact(1, 2), phases - copies, 2);
    CM_CHECK(!active && cursor == row.timeline.size());
}

void precise_overlap(Index rounds) {
    for (Index copies : {1, 2}) {
        auto graph = std::make_shared<DistributedIR>();
        graph->ranks = {{"a", 0}};
        graph->resources = {{"bus", hbm, 2 * copies}};
        std::vector<Submission> rows;
        auto add = [&](Exact launch, Index amount) {
            graph->profiles.push_back({launch, 0, {{hbm, amount}}});
            for (Index i = 0; i < copies; ++i) {
                auto p = graph->phases.size();
                graph->phases.push_back({0, "copy", graph->profiles.size() - 1, {0}});
                rows.push_back({p, p});
            }
        };
        add(0, 1);
        for (Index i = 0; i < rounds; ++i) {
            add(3 * i + Exact(1, primes[i]), 4);
            add(3 * i + 2, 2);
        }
        Trial trial({plan(graph, rows)});
        CM_CHECK(trial.results.front().step_ns == 3 * rounds + Exact(1, 2));
        overlap_events(trial.results.front(), copies, rounds);
        const auto& stats = trial.ctx.report.calls;
        const auto p = primes[rounds - 1];
        for (std::string prefix : {"sim_", "sim_audit_"}) {
            CM_CHECK(stats.at(prefix + "rebased") == 2 * copies * rounds);
            CM_CHECK(stats.at(prefix + "numerator_bits") == std::bit_width((3 * rounds - 2) * p - 1));
            CM_CHECK(stats.at(prefix + "denominator_bits") == std::bit_width(p));
            CM_CHECK(stats.at(prefix + "clock_product_bits") == std::bit_width((3 * rounds - 1) * p));
        }
        // After A exits B retains (3p+2)/p. Execution predicts a deadline
        // for all copies, audit settles each elapsed interval independently.
        auto interval = 2 * copies * (p + 1);
        CM_CHECK(stats.at("sim_intermediate_bits") == std::bit_width(copies * (3 * p + 2)));
        CM_CHECK(stats.at("sim_audit_intermediate_bits") == std::bit_width(std::max(interval, 3 * p + 2)));
    }
}

}  // namespace

int main() {
    batch_evidence();
    corrupt_admission();
    simultaneous_rates();
    sparse_streams();
    delegated_cache();
    budget_retry();
    failure_prefixes();
    queue_order();
    exchanges_and_zero_endpoints();
    wide_bytes();
    multi_limb_width();
    for (Index rounds : {8, 16}) {
        Ledger ledger(16 * 1024 * 1024);
        {
            BudgetScope scope(ledger.open(), {}, ledger);
            precise_overlap(rounds);
        }
        CM_CHECK(ledger.usage().peak && !ledger.usage().live && !ledger.usage().pending);
    }
}
