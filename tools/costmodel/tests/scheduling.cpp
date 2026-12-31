#include "common/request.hpp"
#include "common/thread.hpp"
#include "planning/dispatch.hpp"

#include <barrier>
#include <latch>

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
    CM_THROW(flow::Error, "expected backend error");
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
    auto reject = [&](const Graph& g) { invalid([&] { schedule_checked(request, skip, ctx, g); }); };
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
        invalid([&] { schedule_checked(request, Delegate(fn), ctx, g); });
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

void verify_seal() {
    std::latch entered(1), resume(1);
    std::optional<WorkerThread> peer;
    auto slow = std::make_shared<Rule>([&](Graph g) {
        entered.count_down();
        resume.wait();
        return make_strategy()->schedule(g);
    });
    std::shared_ptr<const ScheduleStrategy> saved;
    std::weak_ptr<const DistributedIR> weak;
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
        invalid([&] { schedule_checked(request, early, ctx, g); });
        CM_CHECK(ctx.ids.empty());
    }
    resume.count_down();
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
    verify_seal();
}
