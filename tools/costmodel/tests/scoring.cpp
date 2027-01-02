#include "simulation/scoring.hpp"

#include <algorithm>

#include "common/check_evaluation.hpp"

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

template<class T> concept AcceptsCount = requires(T& receiver) {
    bind_request(receiver, workload(), 2);
} || requires(T& receiver) {
    receiver.bind_request(workload(), 2);
};
static_assert(!AcceptsCount<PlanEvaluator>);

void direct_workload() {
    auto input = workload();
    // Only the real driver can establish that this port is an auxiliary mask.
    input->microbatches[0].inputs = {{"mask", {{"shape", {3, "S"}}}}};
    input->microbatches[0].symbols = {{"S", 5}};
    rejects([&] { ExactEvaluator{}.rank(*input, {}); });
    PlanEvaluator collector;
    rejects([&] { collector.add_results({row(0, result(input))}); });
    collector.add_results({row(0, result(workload(), 100))});
    rejects([&] { collector.add_results({row(1, result(workload(0)))}); });
    collector.add_results({row(1, result(workload()))});
    auto snapshot = collector.finish();
    CM_CHECK_EQ(snapshot.ranking.feasible[0].tokens_per_second, Exact(1'000'000'000) / 77);
    CM_CHECK_EQ(snapshot.ranking.feasible[1].tokens_per_second, 10'000'000);
}

void failure_order() {
    auto input = workload();
    auto failure = [&](Status status, std::string reason) {
        auto r = result(input);
        r->step_ns.reset();
        r->status = status;
        r->diagnostic = std::move(reason);
        return r;
    };
    auto incomplete = failure(Status::incomplete, "partial");
    auto blocked = failure(Status::blocked, "cycle");
    auto oom = failure(Status::out_of_memory, "rank 0");
    auto slow = result(input, 100), fast = result(input, 77);
    PlanEvaluator collector;
    collector.add_results({row(5, incomplete), row(3, blocked)});
    collector.add_rejection({1, "", "search", "none"});
    collector.add_results({row(2, slow), row(0, oom)});
    const auto first = collector.finish();
    CM_CHECK(first == collector.finish());
    CM_CHECK_EQ(first.ranking.best_by_candidate.at("same").result, slow);
    collector.add_results({row(4, fast)});
    const auto next = collector.finish();
    CM_CHECK_EQ(next.ranking.best_by_candidate.at("same").result, fast);
    CM_CHECK_EQ(first.outcomes.size(), 5);
    CM_CHECK_EQ(next.outcomes.size(), 6);
    for (auto* snapshot : {&first, &next}) {
        const auto& rejected = snapshot->ranking.rejected;
        CM_CHECK_EQ(rejected.size(), 3);
        CM_CHECK(original(rejected[0], oom) && original(rejected[1], blocked) &&
                 original(rejected[2], incomplete));
        CM_CHECK(std::ranges::is_sorted(snapshot->outcomes, {}, &Outcome::order));
        CM_CHECK(!snapshot->outcomes[1].result);
    }
}

void ranking_identity() {
    auto input = workload();
    auto good = result(input), bad = result(input);
    bad->status = Status::blocked;
    bad->step_ns.reset();
    bad->diagnostic = "cycle";
    const std::vector<Outcome> expected{row(0, good), row(1, bad)};
    PlanEvaluator collector;
    collector.add_results(expected);
    auto snapshot = collector.finish();
    auto verify = [&] { check_evaluation(expected, 1, snapshot); };
    auto& ranking = snapshot.ranking;
    for (Result* slot : {&snapshot.outcomes[0].result, &ranking.feasible[0].result,
                         &ranking.best_by_candidate.at("same").result, &ranking.rejected[0]}) {
        auto saved = *slot;
        *slot = Result(std::make_shared<int>(1), saved.get());
        rejects(verify);
        *slot = Result(Result{}, saved.get());
        rejects(verify);
        *slot = Result(saved, saved.get());
        verify();
    }
}

void transferred_storage() {
    // Build the arguments outside the budget and move them through each entry.
    Outcome single{0, "a", "compile", std::string(65536, 'x')};
    std::vector<Outcome> rejected{{0, "a", "compile", "short"},
                                  {1, std::string(65536, 'b'), "compile", "short"}};
    auto failed = result(workload());
    failed->status = Status::blocked;
    failed->step_ns.reset();
    failed->diagnostic.assign(65536, 'd');
    std::vector<Outcome> simulated{row(0, result(workload())), row(1, failed)};
    Ledger ledger(8192);
    {
        BudgetScope scope({}, {}, ledger);
        PlanEvaluator collector;
        rejects<HostLimit>([&] { collector.add_rejection(std::move(single)); });
        rejects<HostLimit>([&] { collector.add_rejections(std::move(rejected)); });
        rejects<HostLimit>([&] { collector.add_results(std::move(simulated)); });
        CM_CHECK(!ledger.usage().live && !ledger.usage().pending);
        collector.add_rejections({{0, "a", "compile", "short"}, {1, "b", "compile", "short"}});
        CM_CHECK_EQ(collector.finish().outcomes.size(), 2);
    }
    CM_CHECK(!ledger.usage().live && !ledger.usage().pending);

    // Neither an ordinary charged allocation nor a page mapping needs a second
    // reservation. Leave space for the collector but not for another copy.
    Ledger paid(1 << 20);
    for (size_t size : {16384, 65536}) {
        BudgetScope scope({}, {}, paid);
        PlanEvaluator collector;
        Outcome record{0, "a", "compile", std::string(size, 'x')};
        {
            auto pressure = reserve(paid.available() - 4096);
            collector.add_rejection(std::move(record));
        }
        CM_CHECK(paid.usage().live >= size);
        CM_CHECK_EQ(collector.finish().outcomes.at(0).reason.size(), size);
    }
    CM_CHECK(!paid.usage().live && !paid.usage().pending);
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
    direct_workload();
    failure_order();
    ranking_identity();
    transferred_storage();
    allocation_retry();
}
