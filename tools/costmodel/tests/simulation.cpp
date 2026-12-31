#include "common/request.hpp"
#include "simulation/engine.hpp"

#include <algorithm>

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

    explicit Trial(std::vector<Plan> batch, bool cache = true, size_t workers = 2)
        : plans(std::move(batch)), storage(7, plans.size()) {
        ctx.direct_simulator = true;
        ctx.report.cache = cache;
        ctx.workers = workers;
        ctx.batch = &storage;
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

void budget_retry() {
    auto p = transfer();
    Ledger ledger(192 * 1024);
    {
        BudgetScope scope(ledger.open(), {}, ledger);
        Trial large({p, p, p});
        CM_CHECK(large.storage.attempt == 2 && large.ctx.report.calls["sim_retry"] == 1);
        for (const auto& proof : large.storage.receipts) CM_CHECK(proof.attempt == 2);
        Trial tail({p});
        CM_CHECK(tail.storage.attempt == 1);
        tail.storage.receipts[0] = large.storage.receipts[0];
        rejects([&] { tail.verify(); });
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

void precise_overlap() {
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
        Index rounds = 0;
        for (int prime : {3, 5, 7, 11, 13, 17, 19, 23}) {
            add(3 * rounds + Exact(1, prime), 4);
            add(3 * rounds + 2, 2);
            ++rounds;
        }
        Trial trial({plan(graph, rows)});
        CM_CHECK(trial.results.front().step_ns == 3 * rounds + Exact(1, 2));
        CM_CHECK(trial.ctx.report.calls["sim_rebased"] == 2 * copies * rounds);
        CM_CHECK(trial.ctx.report.calls["sim_audit_rebased"] == 2 * copies * rounds);
    }
}

}  // namespace

int main() {
    batch_evidence();
    budget_retry();
    failure_prefixes();
    queue_order();
    exchanges_and_zero_endpoints();
    wide_bytes();
    precise_overlap();
}
