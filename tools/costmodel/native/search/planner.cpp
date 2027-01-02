#include "search/search.hpp"
#include "common/candidate.hpp"
#include "common/thread.hpp"
#include "common/workers.hpp"

#include <condition_variable>
#include <queue>

namespace costmodel::search {

vector<Index> assign(const ValidatedInputs& inputs, Index dp) {
    using Load = std::pair<Big, Index>;
    vector<Load> initial;
    initial.reserve(dp);
    for (Index d = 0; d < dp; ++d) initial.emplace_back(0, d);
    std::priority_queue<Load, vector<Load>, std::greater<>> heap({}, std::move(initial));
    vector<Index> ids;
    ids.reserve(inputs.batches.size());
    for (const auto& batch : inputs.batches) {
        auto [load, d] = heap.top();
        heap.pop();
        ids.push_back(d);
        heap.emplace(load + batch.total, d);
    }
    return ids;
}

namespace {

struct Decision {
    ParallelCandidate row;
    Needs need;
};

struct Search {
    RequestContext& owner;
    const Workload& workload;
    Devices cards;
    Prices prices;
    vector<string> axes;
    bool callbacks = false;

    Search(RequestContext& ctx, const flow::ModelSet& models, const Workload& w)
        : owner(ctx), workload(w), cards(ctx.hardware) {
        CM_CHECK(ctx.hardware.model, "missing hardware");
        if (ctx.constraints) {
            axes = ctx.constraints->domain_local_axes;
            std::ranges::sort(axes);
            axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
        }
        for (auto& model : models.models) {
            for (const auto& op : model->nodes)
                if (op.callbacks & (flow::Partition | flow::Workload)) callbacks = true;
        }
        prepare_rank(ctx);
    }

    Decision evaluate(RequestContext& ctx, const ParallelCandidate& seed) {
        if (!seed.rejection.empty()) return {seed, {}};
        const auto& hardware = cards.hardware;
        auto world = checked_world(seed.mesh);
        CM_REQUIRE(CandidateRejected, world <= hardware.by_id.size(), "requires ", world,
                   " devices, have ", hardware.by_id.size());
        auto fixed = check_devices(hardware, world, seed.device_by_rank);
        auto c = seed;
        auto& ids = c.replica_by_microbatch;
        if (ids.empty()) ids = assign(owner.inputs, c.mesh.dp);
        CM_REQUIRE(CandidateRejected, ids.size() == workload.microbatches.size(),
                   "wrong replica table length ", ids.size(), ", expected ", workload.microbatches.size());
        for (size_t i = 0; i < ids.size(); ++i)
            CM_REQUIRE(CandidateRejected, ids[i] < Index(c.mesh.dp), "microbatch ", i,
                       " replica out of range ", ids[i]);
        c.check_replicas(workload);
        auto q = derive(ctx, ctx.models, workload, c);
        CM_CHECK(q && q->ranks.size() == world, "wrong number of rank requirements");
        if (fixed.empty()) {
            c.device_by_rank = place(cards, c.mesh, axes, *q, ctx.models.cache, ctx.report);
        } else {
            check_fixed(hardware, *q, fixed);
        }
        if (ctx.constraints) {
            c.estimated_bytes_by_rank.reserve(world);
            for (const auto& x : q->ranks) c.estimated_bytes_by_rank.push_back(rank::narrow(x.W + x.U + x.B));
            c.estimated_step_ns = prices.estimate(hardware, *q, c.device_by_rank, ctx.models.cache, ctx.report);
            CM_REQUIRE(CandidateRejected, *c.estimated_step_ns > 0, "step has no positive time demand");
        }
        return {std::move(c), std::move(q)};
    }

    Decision decide(RequestContext& ctx, const ParallelCandidate& seed) {
        auto reject = [&](const auto& error) {
            auto c = seed;
            std::ostringstream reason;
            reason << c.candidate_id << ' ' << (*error.what() ? error.what() : "infeasible candidate");
            c.rejection = reason.str();
            return Decision{std::move(c), {}};
        };
        try {
            return evaluate(ctx, seed);
        } catch (const flow::PartitionError& e) {
            return reject(e);
        } catch (const CandidateRejected& e) {
            return reject(e);
        }
    }
};

struct Task {
    Index item;
    ParallelCandidate seed;
    std::optional<Decision> decision{};
    std::exception_ptr failure{};

    void run(Search& search, RequestContext& ctx) noexcept {
        prediction::ProgressItem scope(item);
        try {
            decision.emplace(search.decide(ctx, seed));
        } catch (...) {
            failure = std::current_exception();
        }
    }
};

// One outstanding task per worker. A worker owns its mutable report. Immutable
// input facts, device indices, prices and the rank workspace live for the request.
class Worker {
    Search& search;
    RequestContext ctx;
    std::mutex mutex;
    std::condition_variable ready;
    Task* current = nullptr;
    bool stopping = false;
    std::optional<WorkerThread> thread;

    void loop() {
        BudgetScope budget(ctx.account, {}, *ctx.account->ledger);
        LengthReads reads(ctx.report.calls, "search");
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || current; });
            if (stopping) return;
            lock.unlock();
            current->run(search, ctx);
            lock.lock();
            current = nullptr;
            ready.notify_one();
        }
    }

  public:
    explicit Worker(Search& search) : search(search) {
        const auto& src = search.owner;
        ctx.account = src.account;
        ctx.rank = src.rank;
        ctx.models = src.models;
        ctx.validated_workload = src.validated_workload;
        ctx.workload_generation = src.workload_generation;
        ctx.hardware.model = src.hardware.model;
        if (src.constraints) {
            auto& c = *src.constraints;
            ctx.constraints.emplace(SearchConstraints{{}, {}, c.state_bytes_per_parameter, c.reserve_bytes_per_rank});
        }
        thread.emplace([this] { loop(); });
    }

    void submit(Task& task) {
        std::lock_guard guard(mutex);
        current = &task;
        ready.notify_one();
    }

    void wait() {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return !current; });
    }

    void merge(Prediction& report) {
        for (auto field : {&Prediction::calls, &Prediction::stage_ns, &Prediction::cache_hits,
                           &Prediction::cache_misses}) {
            auto& from = ctx.report.*field;
            auto& to = report.*field;
            // Transfer new keys without allocating while a full window is live.
            to.merge(from);
            for (auto& [name, count] : from) rank::increment(to, name, count);
            from.clear();
        }
    }

    ~Worker() {
        {
            std::lock_guard guard(mutex);
            stopping = true;
            ready.notify_one();
        }
        thread->get();
    }
};

class Window {
    Search search;
    RequestContext& ctx;
    rank::Progress progress;
    size_t width;
    vector<Task> pending;
    vector<std::unique_ptr<Worker>> workers;
    Rows results;

    void reduce() {
        decltype(workers){}.swap(workers);
        decltype(pending){}.swap(pending);
        width = 1;
        search.prices.evict();
        ctx.rank->evict();
    }

    void execute() {
        while (workers.size() + 1 < pending.size())
            workers.push_back(std::make_unique<Worker>(search));
        for (size_t i = 1; i < pending.size(); ++i) workers[i - 1]->submit(pending[i]);
        pending.front().run(search, ctx);
        for (size_t i = 1; i < pending.size(); ++i) workers[i - 1]->wait();
        for (size_t i = 1; i < pending.size(); ++i) workers[i - 1]->merge(ctx.report);
    }

    void publish(const ParallelCandidate& in, Decision&& decision) {
        auto& [out, need] = decision;
        CM_CHECK(prediction::preserves_seed(in, out), "changed seed ", in.candidate_id);
        if (out.rejection.empty()) {
            CM_CHECK(need && !out.device_by_rank.empty(), "missing placement ", out.candidate_id);
            if (ctx.constraints)
                CM_CHECK(out.estimated_bytes_by_rank.size() == out.device_by_rank.size() &&
                             out.estimated_step_ns && *out.estimated_step_ns > 0, "incomplete estimate");
        }
        results.push_back(std::move(out));
        try {
            if (need) offer(ctx, results.back(), std::move(need));
        } catch (...) {
            results.pop_back();
            throw;
        }
        ++progress.count;
    }

    void flush(size_t count, auto seed_at) {
        if (!count) return;
        size_t done = 0;
        if (count > 1) {
            try {
                pending.reserve(count);
                for (size_t i = 0; i < count; ++i)
                    pending.push_back({progress.count + i + 1, seed_at(i)});
                execute();
                for (auto& task : pending) {
                    if (task.failure) std::rethrow_exception(task.failure);
                    publish(task.seed, std::move(*task.decision));
                    ++done;
                }
                pending.clear();
            } catch (const HostLimit&) {
                reduce();
            }
        }
        // Retain only the published prefix. Rebuild one seed at a time from
        // the caller's immutable space or the current enumeration of meshes.
        for (; done < count; ++done) {
            prediction::ProgressItem scope(progress.count + 1);
            auto run = [&] {
                const auto& seed = seed_at(done);
                publish(seed, search.decide(ctx, seed));
            };
            try {
                run();
                continue;
            } catch (const HostLimit&) {
                if (search.callbacks) throw;
                reduce();
            }
            run();
        }
        prediction::progress("search_candidates", "block", progress.count, ctx.models.cache,
                             ctx.report.cache_hits["partition"], ctx.report.cache_misses["partition"]);
    }

  public:
    Window(RequestContext& ctx, const flow::ModelSet& models, const Workload& w, size_t known = 0)
        : search(ctx, models, w), ctx(ctx), progress(ctx, "search_candidates"),
          width(search.callbacks ? 1 : ctx.workers) {
        CM_CHECK(width > 0, "missing search workers");
        if (!ctx.account) ctx.account = active_ledger().open();
        results.reserve(known);
    }

    Rows explicit_rows(const Rows& space) {
        while (results.size() < space.size()) {
            auto start = results.size();
            flush(std::min(width, space.size() - start),
                  [&](size_t i) -> const ParallelCandidate& { return space[start + i]; });
        }
        return std::move(results);
    }

    Rows screen(const flow::Json& policy) {
        vector<Mesh> meshes;
        size_t generated = 0;
        auto submit = [&] {
            flush(meshes.size(), [&](size_t i) {
                return ParallelCandidate{.candidate_id = mesh_id(meshes[i]), .mesh = meshes[i], .policy = policy};
            });
            meshes.clear();
        };
        enumerate(*ctx.constraints, ctx.report, [&](Mesh mesh) {
            // Establish the first stack before retaining a multi-row batch.
            if (meshes.size() == 1 && workers.empty()) {
                try {
                    workers.push_back(std::make_unique<Worker>(search));
                    meshes.reserve(width);
                } catch (const HostLimit&) {
                    reduce();
                    submit();
                }
            }
            meshes.push_back(mesh);
            ++generated;
            if (meshes.size() == width) submit();
        });
        submit();
        CM_CHECK(results.size() == generated, "missing search decisions");
        return std::move(results);
    }
};

} // namespace
} // namespace costmodel::search

namespace costmodel {

search::Rows screen_all(RequestContext& ctx, const flow::ModelSet& models, const Workload& w,
                        const flow::Json& policy) {
    CM_CHECK(ctx.constraints, "missing search constraints");
    bind_rank_inputs(ctx, models, w);
    // The direct screen interface borrows its argument only through the
    // synchronous window, including its workers.
    struct Borrow {
        RequestContext& ctx;
        ~Borrow() {
            if (!owned(ctx.validated_workload)) ctx.validated_workload.reset();
        }
    } borrow{ctx};
    if (!ctx.validated_workload)
        ctx.validated_workload = std::shared_ptr<const Workload>(ctx.validated_workload, &w);
    auto rows = search::Window(ctx, models, w).screen(policy);
    std::ranges::sort(rows, search::earlier);
    std::unordered_set<std::string_view> ids;
    for (const auto& c : rows)
        CM_CHECK(ids.insert(c.candidate_id).second, "duplicate mesh ", c.candidate_id);
    return rows;
}

search::Rows search_space(RequestContext& ctx, const flow::ModelSet& models,
                          std::shared_ptr<const Workload> w, Hardware hardware, const search::Rows& space) {
    CM_CHECK(owned(w) && !ctx.constraints, "missing workload or mixed search modes");
    if (!ctx.hardware.model) ctx.hardware = index_hardware(std::move(hardware));
    else CM_CHECK(same_hardware(ctx.hardware.model, hardware), "changed search hardware");
    bind_rank_inputs(ctx, models, *w, w);
    search::Window window(ctx, models, *w, space.size());
    std::unordered_set<std::string_view> ids;
    for (const auto& c : space)
        CM_CHECK(!c.candidate_id.empty() && ids.insert(c.candidate_id).second,
                 "empty or duplicate candidate id ", c.candidate_id);
    auto rows = window.explicit_rows(space);
    CM_CHECK(rows.size() == space.size(), "missing explicit decisions");
    return rows;
}

search::Rows SearchPlanner::screen(const flow::ModelIR& model, const Workload& w, const HardwareModel& h,
                                   const SearchConstraints& constraints) const {
    RequestContext ctx;
    ctx.workers = worker_limit();
    ctx.account = active_ledger().open();
    BudgetScope budget(ctx.account, {}, active_ledger());
    ctx.hardware = index_hardware(h);
    ctx.constraints = constraints;
    ctx.models = {{std::make_shared<const flow::ModelIR>(model)}, std::vector<size_t>(w.microbatches.size()), true};
    return screen_all(ctx, ctx.models, w, flow::Json::object());
}

search::Rows SearchPlanner::search(const flow::ModelSet& models, std::shared_ptr<const Workload> w,
                                   Hardware hardware, const search::Rows& space) const {
    RequestContext ctx;
    ctx.workers = worker_limit();
    ctx.account = active_ledger().open();
    BudgetScope budget(ctx.account, {}, active_ledger());
    return search_space(ctx, models, std::move(w), std::move(hardware), space);
}

} // namespace costmodel
