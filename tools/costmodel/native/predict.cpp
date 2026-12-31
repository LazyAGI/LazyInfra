#include "driver.hpp"
#include "progress.hpp"

#include <chrono>
#include <thread>

#if __has_include("compiler/rank.hpp")
#include "compiler/rank.hpp"
#endif
#if __has_include("planning/planner.hpp")
#include "planning/planner.hpp"
#endif
#if __has_include("planning/dispatch.hpp")
#include "planning/dispatch.hpp"
#endif
#if __has_include("simulation/engine.hpp")
#include "simulation/engine.hpp"
#endif
#if __has_include("simulation/scoring.hpp")
#include "simulation/scoring.hpp"
#endif

namespace costmodel::prediction {

using Clock = std::chrono::steady_clock;
using Candidates = std::vector<ParallelCandidate>;
using Load = std::shared_ptr<const Workload>;
static thread_local RequestContext* current_request = nullptr;

struct RequestBoundary::State {
#if __has_include("planning/dispatch.hpp")
    ScheduleBoundary scheduling;
#endif
    RequestContext* previous = std::exchange(current_request, nullptr);
    ~State() { current_request = previous; }
};

RequestBoundary::RequestBoundary() : state(std::make_unique<State>()) {}
RequestBoundary::~RequestBoundary() = default;
RequestContext* active_request() { return current_request; }

bool same_candidate(const ParallelCandidate& a, const ParallelCandidate& b) {
    return a.candidate_id == b.candidate_id && a.mesh == b.mesh && a.device_by_rank == b.device_by_rank &&
           a.stage_by_layer == b.stage_by_layer && a.replica_by_microbatch == b.replica_by_microbatch &&
           a.estimated_bytes_by_rank == b.estimated_bytes_by_rank && a.estimated_step_ns == b.estimated_step_ns &&
           a.rejection == b.rejection && same_json(a.policy, b.policy);
}

Candidates plan(RequestContext& ctx, const flow::ModelSet& models, Load workload, Hardware hardware,
                const Candidates& space) {
#if __has_include("planning/planner.hpp")
    return search_space(ctx, models, std::move(workload), std::move(hardware), space);
#else
    CM_THROW(flow::Error, "real search backend is unavailable");
#endif
}

Graph compile(RequestContext& ctx, const flow::ModelSet& models, Load workload, Hardware hardware,
              const ParallelCandidate& candidate, Graph previous) {
#if __has_include("compiler/rank.hpp")
    return compile_rank(ctx, models, std::move(workload), std::move(hardware), candidate, std::move(previous));
#else
    CM_THROW(flow::Error, "real rank compiler is unavailable");
#endif
}

namespace {

struct RealPlanner final : ParallelPlanner {
    Candidates search(const flow::ModelSet& models, Load w, Hardware h, const Candidates& space) const override {
        return plan(*active_request(), models, std::move(w), std::move(h), space);
    }
};

struct RealCompiler final : DistributedCompiler {
    Graph compile(const flow::ModelSet& models, Load w, Hardware h, const ParallelCandidate& candidate,
                  Graph previous) const override {
        return prediction::compile(*active_request(), models, std::move(w), std::move(h), candidate,
                                   std::move(previous));
    }
};

Index elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

void increment(Index& dst, Index delta = 1) { dst = count_sum(dst, delta); }

void count(Prediction& report, const std::string& name, const flow::Counter& counter) {
    increment(report.calls[name], counter.calls);
    increment(report.calls["op_callbacks"], counter.callbacks);
    increment(report.cache_hits[name], counter.hits);
    increment(report.cache_misses[name], counter.calls);
}

struct Timer {
    const char* stage;
    Prediction& report;
    Index& duration;
    Index& calls;
    Clock::time_point start = Clock::now();
    Timer(Prediction& q, const char* name)
        : stage(name), report(q), duration(q.stage_ns[name]), calls(q.calls[name]) {
        increment(calls);
        progress(stage, "start", calls, q.cache);
    }
    ~Timer() noexcept(false) {
        auto ns = elapsed(start);
        if (!std::uncaught_exceptions() || ns <= UINT64_MAX - duration) increment(duration, ns);
        auto counter = [&](const auto& table) {
            auto it = table.find(stage);
            return it == table.end() ? Index(0) : it->second;
        };
        progress(stage, std::uncaught_exceptions() ? "error" : "done", calls, report.cache,
                 counter(report.cache_hits), counter(report.cache_misses));
    }
};

void check_graph(const Graph& graph, const ParallelCandidate& candidate, const RequestContext& ctx,
                 const PredictRequest& request) {
    const auto& id = candidate.candidate_id;
    const auto& models = ctx.models;
    CM_CHECK(owned(graph) && graph->mock == (ctx.mode == Mode::mock) && graph->candidate_id == id &&
                 owned(graph->candidate) && same_candidate(*graph->candidate, candidate) &&
                 original(graph->hardware, request.hardware) && original(graph->workload, request.workload) &&
                 graph->workload_id == request.workload->workload_id,
             "compiler returned a mismatched graph for ", id);
    CM_CHECK(graph->by_microbatch == models.by_microbatch && graph->partitions.size() == models.models.size(),
             "compiler returned a mismatched microbatch mapping for ", id);
    for (size_t i = 0; i < models.models.size(); ++i) {
        const auto& part = graph->partitions[i];
        CM_CHECK(owned(part) && original(part->model, models.models[i]) && part->mesh == candidate.mesh &&
                     same_json(part->training, flow::effective_policy(*part->model, candidate.policy)),
                 "compiler returned a mismatched partition for ", id);
    }
    CM_CHECK(graph->partitions.size() == 1 ? original(graph->static_ir, graph->partitions[0]) : !graph->static_ir,
             "compiler returned a mismatched static_ir for ", id);
}

void prepare(const PredictRequest& request, const Backends& backends, RequestContext& ctx) {
    CM_CHECK(owned(request.workload) && owned(request.hardware) && !request.hardware->devices.empty(),
             "missing workload or hardware");
    CM_CHECK(request.batch_size > 0, "batch_size must be positive");
    CM_CHECK(owned(backends.registry) && owned(backends.planner) && owned(backends.compiler) &&
                 backends.make_evaluator, "missing backend");
    if (ctx.mode == Mode::real) {
        ctx.hardware = index_hardware(request.hardware);
    } else {
        CM_CHECK(owned(backends.scheduler) && owned(backends.simulator), "missing backend");
        std::unordered_set<std::string> devices;
        for (const auto& device : request.hardware->devices)
            CM_CHECK(!device.device_id.empty() && devices.insert(device.device_id).second,
                     "empty or duplicate device id ", device.device_id);
        for (const auto& link : request.hardware->links)
            CM_CHECK(devices.contains(link.source) && devices.contains(link.destination),
                     "unknown link endpoint");
    }
    std::unordered_set<std::string> candidates;
    for (const auto& item : request.search_space)
        CM_CHECK(!item.candidate_id.empty() && candidates.insert(item.candidate_id).second,
                 "empty or duplicate candidate id ", item.candidate_id);
    for (const auto& strategy : request.strategies) {
        CM_CHECK(owned(strategy), "missing schedule strategy");
        CM_CHECK(ctx.mode == Mode::mock || !dynamic_cast<const MockStrategy*>(strategy.get()),
                 "mock schedule strategy in real prediction");
    }
    for (auto& model : request.models) CM_CHECK(owned(model), "missing prebuilt model");
    CM_CHECK(!request.prepared || owned(request.prepared), "invalid prepared model");
    auto& q = ctx.report;
    q.cache = request.cache;
    for (auto key : {"build", "prebuilt", "compile", "partition", "strategy", "plans", "run_batch", "results",
                     "op_callbacks"})
        q.calls[key] = 0;

    Timer timer(q, "build_many");
    if (ctx.mode == Mode::real) {
        prepare_models(request, *backends.registry, ctx);
    } else {
        auto inputs = request.workload->logical_inputs();
        ctx.inputs.tokens_per_step = request.workload->tokens_per_step();
        ctx.models = flow::ModelIRBuilder(*backends.registry).build_many(
            request.program, inputs, request.goals, request.arguments, request.models, request.cache);
    }
    const auto& graphs = ctx.models;
    CM_CHECK(!graphs.models.empty() && graphs.by_microbatch.size() >= graphs.models.size(),
             "invalid microbatch mapping");
    q.cache_hits["model"] = graphs.by_microbatch.size() - graphs.models.size();
    if (request.prepared) {
        count(q, "prepare_infer", request.prepared->stats.infer);
        count(q, "prepare_backward", request.prepared->stats.backward);
    }
    std::unordered_set<flow::Model> supplied(request.models.begin(), request.models.end());
    for (const auto& model : graphs.models) {
        if (supplied.contains(model)) {
            increment(q.calls["prebuilt"]);
        } else {
            increment(q.calls["build"]);
            count(q, "infer", model->stats.infer);
            count(q, "backward", model->stats.backward);
        }
    }
    q.cache_misses["model"] = q.calls["build"];
}

void check_search(const PredictRequest& request, const RequestContext& ctx, const Candidates& rows) {
    if (!ctx.constraints)
        CM_CHECK_EQ(rows.size(), request.search_space.size(), "expected one decision per candidate");
    std::unordered_set<std::string> ids;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& out = rows[i];
        if (ctx.constraints) {
            CM_CHECK(!out.candidate_id.empty() && ids.insert(out.candidate_id).second &&
                         same_json(ctx.policy, out.policy), "invalid generated candidate at ", i);
        } else {
            const auto& in = request.search_space[i];
            CM_CHECK(
                in.candidate_id == out.candidate_id && in.mesh == out.mesh && same_json(in.policy, out.policy) &&
                    in.stage_by_layer == out.stage_by_layer &&
                    (in.rejection.empty() || in.rejection == out.rejection) &&
                    (in.device_by_rank.empty() || in.device_by_rank == out.device_by_rank) &&
                    (in.replica_by_microbatch.empty() || in.replica_by_microbatch == out.replica_by_microbatch),
                "planner changed candidate ", in.candidate_id, " at index ", i);
        }
        if (!out.rejection.empty()) continue;
        out.check_replicas(*request.workload);
        if (ctx.mode == Mode::mock) continue;
        const auto& mesh = out.mesh;
        mesh.check();
        auto world = Index(flow::prod({mesh.tp, mesh.dp, mesh.cp, mesh.ep, mesh.pp}));
        CM_CHECK(out.device_by_rank.size() == world, "incomplete placement for ", out.candidate_id);
        std::unordered_set<std::string> devices;
        for (auto& id : out.device_by_rank)
            CM_CHECK(ctx.hardware.by_id.contains(id) && devices.insert(id).second,
                     "invalid device ", id, " for ", out.candidate_id);
        if (ctx.constraints)
            CM_CHECK(out.estimated_bytes_by_rank.size() == world && out.estimated_step_ns &&
                         *out.estimated_step_ns > 0, "invalid constraint estimate for ", out.candidate_id);
    }
}

#if __has_include("compiler/rank.hpp")
struct OfferScope {
    RequestContext& ctx;
    Offers rows;
    Offers* previous = std::exchange(ctx.offers, &rows);
    ~OfferScope() { ctx.offers = previous; }
};
#endif

Candidates search_checked(const PredictRequest& request, const Backends& b, RequestContext& ctx) {
    Timer timer(ctx.report, "search");
#if __has_include("compiler/rank.hpp")
    OfferScope scope{ctx};
#endif
    Candidates rows;
    if (ctx.constraints) {
#if __has_include("planning/planner.hpp")
        rows = screen_all(ctx, ctx.models, *request.workload, ctx.policy);
#else
        CM_THROW(flow::Error, "constraint search backend is unavailable");
#endif
    } else {
        rows = b.planner->search(ctx.models, request.workload, request.hardware, request.search_space);
    }
    check_search(request, ctx, rows);
#if __has_include("compiler/rank.hpp")
    if (ctx.mode == Mode::real)
        for (auto& c : rows)
            if (auto need = matched(ctx, ctx.models, *request.workload, c))
                ctx.proofs.emplace(c.candidate_id, std::move(need));
#endif
    return rows;
}

Graph compile_one(const PredictRequest& r, const Backends& b, RequestContext& ctx,
                  const ParallelCandidate& c, Graph previous, Needs& need) {
    Timer timer(ctx.report, "compile");
#if __has_include("compiler/rank.hpp")
    OfferScope scope{ctx};
#endif
    auto graph = b.compiler->compile(ctx.models, r.workload, r.hardware, c, std::move(previous));
#if __has_include("compiler/rank.hpp")
    if (ctx.mode == Mode::real) {
        auto current = matched(ctx, ctx.models, *r.workload, c);
        if (need && current)
            CM_CHECK(same_requirements(*need, *current), "compiler changed requirements for ", c.candidate_id);
        if (!need) need = std::move(current);
    }
#endif
    return graph;
}

// A mock scheduler may reject or construct a complete slot without delegating.
struct MockStrategyCall final : ScheduleStrategy {
    std::shared_ptr<const ScheduleStrategy> rule;
    mutable std::mutex mutex;
    mutable Index calls = 0;
    mutable Plan last;
    explicit MockStrategyCall(std::shared_ptr<const ScheduleStrategy> rule) : rule(std::move(rule)) {}
    Plan schedule(Graph graph) const override {
        {
            std::lock_guard lock(mutex);
            increment(calls);
        }
        auto plan = rule->schedule(std::move(graph));
        std::lock_guard lock(mutex);
        last = plan;
        return plan;
    }
};

std::vector<Scheduled> schedule(const PredictRequest& r, const Backends& b, RequestContext& ctx,
                                const Graph& graph) {
    Timer timer(ctx.report, "generate_plans");
    if (ctx.mode == Mode::real) {
#if __has_include("planning/dispatch.hpp")
        CM_CHECK(owned(b.scheduler), "missing scheduler");
        return schedule_checked(r, *b.scheduler, ctx, graph);
#else
        CM_THROW(flow::Error, "real scheduler is unavailable");
#endif
    }
    Scheduler::Strategies tracked;
    for (auto& strategy : r.strategies) tracked.push_back(std::make_shared<MockStrategyCall>(strategy));
    auto rows = b.scheduler->generate_plans(graph, tracked);
    CM_CHECK_EQ(rows.size(), tracked.size(), "expected one decision per strategy");
    for (size_t i = 0; i < rows.size(); ++i) {
        auto& [plan, reason] = rows[i];
        const auto& slot = static_cast<const MockStrategyCall&>(*tracked[i]);
        std::lock_guard lock(slot.mutex);
        increment(ctx.report.calls["strategy"], slot.calls);
        CM_CHECK(!plan || reason.empty(), "strategy returned both a plan and a rejection for ", graph->candidate_id);
        if (!reason.empty()) continue;
        CM_CHECK(owned(plan) && plan->mock && original(plan->graph, graph) && !plan->plan_id.empty() &&
                     ctx.ids.insert(plan->plan_id).second, "invalid or duplicate plan for ", graph->candidate_id);
        if (slot.last)
            CM_CHECK(owned(slot.last) && slot.last->strategy == plan->strategy &&
                         (slot.last != plan || original(slot.last, plan)), "strategy mismatch at slot ", i);
    }
    return rows;
}

void check_evaluation(const RequestContext& ctx, const Prediction& result) {
    const auto& expected = ctx.report.outcomes;
    const auto& rank = result.ranking;
    CM_CHECK(result.outcomes == expected, "evaluator changed ordered outcomes");
    std::unordered_map<Result, Index> pending;
    size_t rejected = 0;
    for (const auto& row : expected) {
        if (!row.result) continue;
        CM_CHECK(original(result.outcomes.at(row.order).result, row.result), "evaluator changed result");
        if (row.result->status == Status::feasible) {
            CM_CHECK(pending.emplace(row.result, row.order).second, "duplicate result");
        } else {
            CM_CHECK(rejected < rank.rejected.size() && original(rank.rejected[rejected], row.result),
                     "invalid rejected result");
            ++rejected;
        }
    }
    CM_CHECK(rejected == rank.rejected.size(), "extra rejected results");
    std::unordered_set<std::string> seen;
    std::optional<std::pair<Exact, Index>> last;
    for (const auto& entry : rank.feasible) {
        auto it = pending.find(entry.result);
        CM_CHECK(it != pending.end() && original(entry.result, it->first), "invalid feasible result");
        const auto& row = expected.at(it->second);
        pending.erase(it);
        Exact score = Exact(ctx.inputs.tokens_per_step) * 1000000000 / *row.result->step_ns;
        CM_CHECK(entry.tokens_per_second == score, "incorrect throughput for ", row.candidate_id);
        CM_CHECK(!last || last->first > score || (last->first == score && last->second < row.order),
                 "invalid ranking order");
        last.emplace(score, row.order);
        if (seen.insert(row.candidate_id).second) {
            auto winner = rank.best_by_candidate.find(row.candidate_id);
            CM_CHECK(winner != rank.best_by_candidate.end() && original(winner->second.result, row.result) &&
                         winner->second.tokens_per_second == score, "invalid best result for ", row.candidate_id);
        }
    }
    CM_CHECK(pending.empty() && seen.size() == rank.best_by_candidate.size(), "invalid ranking coverage");
}

void claim(RequestContext& ctx, const Load& workload) {
    CM_CHECK(owned(ctx.evaluation), "missing evaluator");
    if (ctx.mode == Mode::real)
        bind_request(*ctx.evaluation, workload, ctx.inputs.tokens_per_step);
    else
        bind_request(*ctx.evaluation, {}, 0);
}

struct RetainedResult {
    Lease storage;
    SimulationResult result;
};

void submit(const Backends& b, RequestContext& ctx) {
    if (ctx.plans.empty()) return;
#if __has_include("simulation/engine.hpp")
    BatchStorage storage(ctx.next_batch, ctx.plans.size());
    auto previous = std::exchange(ctx.batch, &storage);
    struct Restore {
        RequestContext& ctx;
        BatchStorage* previous;
        ~Restore() { ctx.batch = previous; }
    } restore{ctx, previous};
#endif
    increment(ctx.next_batch);
    auto& q = ctx.report;
    std::vector<SimulationResult> values;
    {
        Timer timer(q, "run_batch");
#if __has_include("simulation/engine.hpp")
        if (ctx.direct_simulator) values = run(ctx.plans, &ctx);
        else
#endif
        {
            CM_CHECK(owned(b.simulator), "missing simulator");
            values = b.simulator->run_batch(ctx.plans);
        }
    }
    CM_CHECK_EQ(values.size(), ctx.plans.size(), "expected one simulation result per plan");
    for (size_t i = 0; i < values.size(); ++i) {
        const auto& v = values[i];
        CM_CHECK(original(v.plan, ctx.plans[i]), "unexpected simulation plan at index ", i);
        check_observation(v);
        if (ctx.mode == Mode::real)
            CM_CHECK(!v.mock && (v.status != Status::feasible || v.diagnostic.empty()),
                     "invalid real simulation result at ", i);
    }
    if (ctx.mode == Mode::real) {
#if __has_include("simulation/engine.hpp")
        Timer timer(q, "verify_batch");
        CM_CHECK(ctx.batch == &storage, "incorrect batch storage");
        verify_batch(ctx.plans, values, ctx);
        decltype(storage.receipts){}.swap(storage.receipts);
#else
        CM_THROW(flow::Error, "real batch verification is unavailable");
#endif
    }
    std::vector<Outcome> rows;
    rows.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        auto& row = q.outcomes.at(ctx.pending[i]);
        if (ctx.mode == Mode::mock) values[i].mock = true;
        row.reason = values[i].diagnostic;
        auto holder = std::make_shared<RetainedResult>();
        holder->result = std::move(values[i]);
#if __has_include("simulation/engine.hpp")
        holder->storage = storage.take(i);
#endif
        row.result = Result(holder, &holder->result);
        rows.push_back(row);
    }
    Timer timer(q, "add_results");
    ctx.evaluation->add_results(std::move(rows));
    q.batch_sizes.push_back(values.size());
    increment(q.calls["results"], values.size());
    ctx.pending.clear();
    ctx.plans.clear();
}

Prediction finish(RequestContext& ctx, Clock::time_point start) {
    auto& q = ctx.report;
    {
        Timer timer(q, "finish");
        auto result = ctx.evaluation->finish();
        check_evaluation(ctx, result);
        q.ranking = std::move(result.ranking);
    }
    q.mock = ctx.mode == Mode::mock;
    q.models = std::move(ctx.models.models);
    q.by_microbatch = std::move(ctx.models.by_microbatch);
    q.elapsed_ns = elapsed(start);
    return std::move(q);
}

} // namespace

// Private test seam for hand-written plans, including failures whose static
// capacity checks would otherwise reject them before simulation.
Prediction submit_plans(Load workload, std::vector<Plan> plans, std::shared_ptr<const Simulator> simulator,
                        RequestContext& ctx) {
    RequestBoundary boundary;
    const auto start = Clock::now();
    current_request = &ctx;
    CM_CHECK(owned(workload) && !workload->microbatches.empty() && !plans.empty(), "missing batch");
    workload->logical_inputs();
    ctx.inputs.tokens_per_step = workload->tokens_per_step();
#if __has_include("simulation/scoring.hpp")
    ctx.evaluation = std::make_shared<PlanEvaluator>();
#else
    CM_THROW(flow::Error, "real evaluator is unavailable");
#endif
    claim(ctx, workload);
    ctx.direct_simulator = !simulator;
    Backends b;
    b.simulator = std::move(simulator);
    std::map<std::string, std::pair<Graph, Index>> candidates;
    auto& q = ctx.report;
    for (const auto& plan : plans) {
        CM_CHECK(owned(plan) && owned(plan->graph) && !plan->mock && !plan->graph->mock &&
                     !plan->plan_id.empty() && ctx.ids.emplace(plan->plan_id).second,
                 "invalid test plan");
        auto& graph = plan->graph;
        auto& id = graph->candidate_id;
        CM_CHECK(!id.empty() && graph->workload_id == workload->workload_id, "mismatched test graph");
        auto [it, added] = candidates.try_emplace(id, graph, 0);
        if (added) q.graphs.push_back(graph);
        CM_CHECK(original(it->second.first, graph), "mismatched test candidate");
        ctx.pending.push_back(q.outcomes.size());
        q.outcomes.emplace_back(q.outcomes.size(), id, "simulate", "", it->second.second++, nullptr);
    }
    q.calls["plans"] = plans.size();
    ctx.plans = std::move(plans);
    submit(b, ctx);
    return finish(ctx, start);
}

Prediction drive(const PredictRequest& r, const Backends& selected, RequestContext& ctx) {
    RequestBoundary boundary;
    const auto start = Clock::now();
    current_request = &ctx;
    auto b = selected;
    if (ctx.mode == Mode::real) {
        if (!b.planner) b.planner = std::make_shared<RealPlanner>();
        if (!b.compiler) b.compiler = std::make_shared<RealCompiler>();
#if __has_include("planning/dispatch.hpp")
        if (!b.scheduler) b.scheduler = make_scheduler();
#endif
        ctx.direct_simulator = !b.simulator;
#if __has_include("simulation/scoring.hpp")
        if (!b.make_evaluator) b.make_evaluator = [](auto, auto) { return std::make_shared<PlanEvaluator>(); };
#endif
    }
    prepare(r, b, ctx);
    auto& q = ctx.report;
    ctx.evaluation = b.make_evaluator(r.workload, r.hardware);
    claim(ctx, r.workload);
    auto rows = search_checked(r, b, ctx);
    auto reject = [&](std::string id, std::string stage, std::string reason, std::optional<Index> slot = {}) {
        Timer timer(q, "add_rejection");
        auto& row = q.outcomes.emplace_back(q.outcomes.size(), std::move(id), std::move(stage),
                                            std::move(reason), slot, nullptr);
        ctx.evaluation->add_rejection(row);
    };
    auto record_partition = [&](const flow::Stats& stats) {
        increment(q.calls["partition"]);
        count(q, "op_partition", stats.partition);
        count(q, "workload", stats.workload);
    };
    std::unordered_set<const flow::PartitionedIR*> seen;
    std::map<std::pair<flow::Mesh, std::string>, Graph> compiled;
    if (rows.empty()) reject({}, "search", "no candidates");
    for (const auto& c : rows) {
        const auto& id = c.candidate_id;
        auto proof = ctx.proofs.extract(id);
        Needs need = proof.empty() ? nullptr : std::move(proof.mapped());
        if (!c.rejection.empty()) {
            reject(id, "search", c.rejection);
            continue;
        }
        Graph graph;
        auto policy = flow::effective_policy(*ctx.models.models.front(), c.policy);
        auto key = std::pair{c.mesh, r.cache ? policy.dump() : std::string{}};
        auto match = compiled.find(key);
        try {
            graph = compile_one(r, b, ctx, c, match == compiled.end() ? nullptr : match->second, need);
        } catch (const flow::PartitionError& e) {
            if (ctx.mode != Mode::mock) throw;
            reject(id, "compile", e.what());
            continue;
        } catch (const CandidateRejected& e) {
            if (ctx.mode == Mode::mock)
                for (auto& stats : e.attempts) record_partition(stats);
            reject(id, "compile", *e.what() ? e.what() : "candidate rejected");
            continue;
        }
        check_graph(graph, c, ctx, r);
        if (ctx.mode == Mode::real) {
#if __has_include("compiler/rank.hpp")
            Timer timer(q, "verify_rank");
            verify_rank(ctx, ctx.models, *r.workload, c, graph, std::move(need));
#else
            CM_THROW(flow::Error, "real graph verification is unavailable");
#endif
        } else {
            for (const auto& part : graph->partitions) {
                if (seen.insert(part.get()).second) record_partition(part->stats);
                else increment(q.cache_hits["partitioned_ir"]);
            }
        }
        q.graphs.push_back(graph);
        if (r.cache) compiled.try_emplace(std::move(key), graph);
        auto slots = schedule(r, b, ctx, graph);
        if (slots.empty()) reject(id, "schedule", "no strategies");
        for (size_t i = 0; i < slots.size(); ++i) {
            auto& [plan, reason] = slots[i];
            if (!plan) {
                reject(id, "schedule", reason, i);
                continue;
            }
            Index order = q.outcomes.size();
            q.outcomes.push_back({order, id, "simulate", {}, i});
            ctx.pending.push_back(order);
            ctx.plans.push_back(std::move(plan));
            increment(q.calls["plans"]);
            if (ctx.plans.size() == r.batch_size) submit(b, ctx);
        }
    }
    submit(b, ctx);
    if (ctx.mode == Mode::mock) q.cache_misses["partitioned_ir"] = q.calls["partition"];
    return finish(ctx, start);
}

} // namespace costmodel::prediction

namespace costmodel {

Prediction CostModel::predict(const PredictRequest& request) const {
    BudgetScope scope;
    scope.bind_account(scope.ledger.open());
    RequestContext ctx;
    ctx.account = scope.account;
    ctx.mode = Mode::mock;
    return prediction::drive(request, {registry, planner, compiler, scheduler, simulator, make_evaluator}, ctx);
}

} // namespace costmodel
