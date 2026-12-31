#include "simulation/scoring.hpp"

using namespace costmodel;
using flow::Json;

namespace {

template<class Exception = flow::Error> void rejects(auto action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    CM_THROW(flow::Error, "unexpectedly accepted invalid input");
}

auto workload(Index tokens = 1) {
    return std::make_shared<Workload>("step", std::vector<Microbatch>{{{1}, tokens}});
}

auto result(std::shared_ptr<const Workload> input, Index time = 77) {
    auto graph = std::make_shared<DistributedIR>();
    graph->candidate_id = "same";
    graph->workload_id = "step";
    graph->workload = std::move(input);
    auto plan = std::make_shared<ExecutablePlan>();
    plan->graph = graph;
    return std::make_shared<SimulationResult>(plan, Status::feasible, Exact(time));
}

Outcome row(Index order, Result r) {
    return {order, "same", "simulate", r->diagnostic, 0, r};
}

void handles_and_status() {
    auto input = workload();
    auto original = result(input);
    auto invalid = [&](Result bad) {
        std::vector<Result> rows{original, bad};
        rejects([&] { ExactEvaluator{}.rank(*input, rows); });
        PlanEvaluator collector;
        rejects([&] { collector.add_results({row(0, original), row(1, bad)}); });
        collector.add_results({row(0, original), row(1, original)});
        CM_CHECK_EQ(collector.finish().ranking.feasible.size(), 2);
    };
    invalid(Result(Result{}, original.get()));
    invalid(result(std::shared_ptr<const Workload>(std::shared_ptr<Workload>{}, input.get())));
    auto bad = result(input);
    bad->plan = Plan(Plan{}, original->plan.get());
    invalid(bad);
    auto plan = std::make_shared<ExecutablePlan>();
    plan->graph = Graph(Graph{}, original->plan->graph.get());
    bad->plan = plan;
    invalid(bad);
    bad->plan = original->plan;
    bad->status = static_cast<Status>(99);
    bad->step_ns.reset();
    bad->diagnostic = "failed";
    invalid(bad);
}

void typed_workloads() {
    auto check = [](Json a, Json b) {
        auto left = workload(), right = workload();
        left->microbatches[0].symbols["K"] = a;
        right->microbatches[0].symbols["K"] = b;
        auto first = result(left);
        auto last = result(right);
        PlanEvaluator collector;
        collector.add_results({row(0, first)});
        for (Status status : {Status::feasible, Status::blocked}) {
            last->status = status;
            if (status == Status::blocked) {
                last->step_ns.reset();
                last->diagnostic = "blocked";
            }
            std::vector<Result> rows{first, last};
            rejects([&] { ExactEvaluator{}.rank(*left, rows); });
            rejects([&] { collector.add_results({row(2, first), row(1, last)}); });
        }
        collector.add_results({row(2, first), row(1, first)});
        CM_CHECK_EQ(collector.finish().ranking.feasible.size(), 3);
    };
    const Index large = Index{1} << 53;
    for (const auto& pair : std::vector<std::pair<Json, Json>>{
             {large + 1, double(large)}, {large, double(large)}, {large + 1, large},
             {true, 1}, {{{"items", {-1}}}, {{"items", {UINT64_MAX}}}}}) {
        check(pair.first, pair.second);
        check(pair.second, pair.first);
    }
    for (Json value : {Json::binary({42}), Json(std::numeric_limits<double>::infinity())}) {
        auto input = workload();
        input->microbatches[0].symbols["extra"] = value;
        rejects([&] { ExactEvaluator{}.rank(*input, {}); });
    }
}

void late_workload() {
    PlanEvaluator collector;
    collector.add_rejection({8, "", "search", "none"});
    auto fast = result(nullptr, 1), slow = result(workload(0), 2);
    collector.add_results({row(3, fast)});
    rejects([&] { collector.add_results({row(1, slow), row(5, result(workload(1)))}); });
    rejects([&] { collector.finish(); });
    collector.add_results({row(1, slow), row(5, fast)});
    const auto snapshot = collector.finish();
    CM_CHECK(snapshot == collector.finish());
    CM_CHECK_EQ(snapshot.ranking.best_by_candidate.at("same").result, slow);
    CM_CHECK_EQ(snapshot.ranking.feasible[0].tokens_per_second, 0);
    collector.add_rejection({0, "another", "compile", "invalid"});
    CM_CHECK_EQ(snapshot.outcomes.size(), 4);
    CM_CHECK_EQ(collector.finish().outcomes[0].order, 0);
}

void bound_workload() {
    auto input = workload();
    // The request already established the port is an auxiliary mask.
    input->microbatches[0].inputs = {{"mask", {{"shape", {3, "S"}}}}};
    input->microbatches[0].symbols = {{"S", 5}};
    rejects([&] { ExactEvaluator{}.rank(*input, {}); });
    PlanEvaluator collector;
    bind_request(collector, input, 1);
    rejects([&] { bind_request(collector, input, 1); });
    rejects([&] { collector.add_results({row(0, result(workload()))}); });
    collector.add_results({row(0, result(input))});
    auto snapshot = collector.finish();
    CM_CHECK_EQ(snapshot.ranking.feasible[0].tokens_per_second, Exact(1'000'000'000) / 77);
}

void allocation_retry() {
    Ledger ledger(1 << 20);
    {
        BudgetScope scope({}, {}, ledger);
        PlanEvaluator collector;
        for (Index i = 0; i < 64; ++i) collector.add_rejection({i, "a", "compile", "bad"});
        const auto before = ledger.usage();
        {
            auto pressure = reserve(before.limit - before.live - 4096);
            rejects<HostLimit>([&] { collector.add_rejection({64, "a", "compile", "bad"}); });
        }
        CM_CHECK_EQ(ledger.usage().live, before.live);
        auto first = result(workload(), 1), second = result(workload(), 2);
        second->step_ns = Exact(boost::multiprecision::cpp_int(1) << 131072);
        collector.add_results({row(64, first), row(65, second)});
        const auto collected = ledger.usage();
        {
            auto pressure = reserve(collected.limit - collected.live - 16384);
            rejects<HostLimit>([&] { collector.finish(); });
        }
        CM_CHECK_EQ(ledger.usage().live, collected.live);
        auto snapshot = collector.finish();
        CM_CHECK_EQ(snapshot.outcomes.size(), 66);
        CM_CHECK_EQ(snapshot.ranking.feasible[1].tokens_per_second * *second->step_ns, 1'000'000'000);
        CM_CHECK(snapshot == collector.finish());
    }
    CM_CHECK(!ledger.usage().live && !ledger.usage().pending);
}

} // namespace

int main() {
    handles_and_status();
    typed_workloads();
    late_workload();
    bound_workload();
    allocation_retry();
}
