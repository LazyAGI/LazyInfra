#include "rank/observe.hpp"
#include "rank/workspace.hpp"

#include <chrono>

namespace costmodel {
namespace rank {

bool same_part(const Part& a, const Part& b) {
    return owned(a) && owned(b) && original(a->model, b->model) &&
           (original(a, b) || (same_json(a->training, b->training) && *a == *b));
}

bool same_access(const Access& a, const Access& b) {
    return a.value == b.value && a.allocation == b.allocation && a.version == b.version &&
           a.offset == b.offset && a.bytes == b.bytes;
}

bool same_block(const Allocation& a, const Allocation& b) {
    return a.rank == b.rank && a.bytes == b.bytes && a.persistent == b.persistent;
}

bool same_exchange(const Exchange& a, const Exchange& b) {
    return a.kind == b.kind && a.communicator == b.communicator && a.endpoints == b.endpoints;
}

namespace {

bool same_stage(const StageNeed& a, const StageNeed& b) {
    return a.rank == b.rank && a.instance == b.instance && a.recipe == b.recipe &&
           a.predecessors == b.predecessors && a.message == b.message &&
           std::ranges::equal(a.reads, b.reads, same_access) &&
           std::ranges::equal(a.writes, b.writes, same_access);
}

void validate(RequestContext& ctx, const flow::ModelSet& models, const Workload& w,
              const ParallelCandidate& c) {
    CM_CHECK(!c.candidate_id.empty() && c.rejection.empty(), "invalid candidate ", c.candidate_id);
    CM_CHECK(ctx.hardware.model && !ctx.hardware.model->mock, "unvalidated hardware");
    if (ctx.validated_workload != &w || ctx.models.by_microbatch != models.by_microbatch ||
        !std::ranges::equal(ctx.models.models, models.models,
                            [](const auto& a, const auto& b) { return original(a, b); })) {
        auto inputs = validate_inputs(w);
        match_inputs(inputs, models);
        ctx.models = models;
        ctx.inputs = std::move(inputs);
        ctx.validated_workload = &w;
    }
    c.mesh.check();
    ctx.models.cache = models.cache;
    c.check_replicas(w);
    auto& m = c.mesh;
    auto world = flow::prod({m.tp, m.cp, m.ep, m.dp, m.pp});
    CM_REQUIRE(CandidateRejected, Index(world) <= ctx.hardware.by_id.size(),
               c.candidate_id, " requires ", world, " devices");
    if (ctx.constraints)
        CM_CHECK(ctx.constraints->state_bytes_per_parameter >= 0, "negative parameter state");
}

void check_layout(const PartitionedIR& ir, const ParallelCandidate& c, size_t batch) {
    auto remaining = c.stage_by_layer;
    for (size_t i = 0; i < ir.nodes.size(); ++i) {
        const auto& node = ir.model->nodes.at(i);
        auto it = c.stage_by_layer.find(node.layer);
        if (it == c.stage_by_layer.end()) continue;
        CM_REQUIRE(CandidateRejected, it->second == Index(ir.nodes[i].stage), node.path, " layer ",
                   node.layer, " requested stage ", it->second, " conflicts with SendRecv boundaries");
        remaining.erase(it->first);
    }
    CM_REQUIRE(CandidateRejected, remaining.empty(), "unknown pipeline layer ", remaining.begin()->first);
    for (const auto& v : ir.values) {
        CM_CHECK(v.origin != flow::Origin::Pending && v.storage && v.local == v.spec.local(ir.mesh) &&
                     v.elements == flow::prod(v.local) && v.bytes == flow::nbytes(v.elements, v.spec.logical.dtype),
                 "invalid partition value ", v.name);
        if (v.origin != flow::Origin::Input) continue;
        CM_CHECK(v.spec.logical == ir.model->spec(v.name), "invalid input tensor ", v.name);
        // local() checked divisibility, segment boundaries and overlap. All
        // independent TP/EP/CP coordinates participate. DP is already fixed.
        for (const auto& [axis, part] : v.spec.layout) {
            if (!part.starts_with("S") || ir.mesh.degree(axis) == 1) continue;
            bool fixed = axis == "dp" || axis == "replica" || axis == "pp" ||
                         axis == ir.mesh.weight_group() || (axis == "gtp" && ir.mesh.gtp_remat() > 1);
            CM_REQUIRE(CandidateRejected, !fixed, "microbatch ", batch, " input ", v.name,
                       " split again on ", axis, " ", flow::Json(v.spec.logical.shape), " -> ",
                       flow::Json(v.local));
        }
    }
}

void count_attempt(Prediction& report, const string& stage, const flow::Stats& stats,
                   bool success, std::chrono::steady_clock::time_point start) {
    using namespace std::chrono;
    auto duration = duration_cast<nanoseconds>(steady_clock::now() - start).count();
    increment(report.stage_ns, "partition", duration);
    increment(report.stage_ns, stage, duration);
    increment(report.calls, stage);
    increment(report.calls, stage + (success ? "_success" : "_failure"));
    increment(report.cache_misses, "partitioned_ir");
    auto add = [&](const string& name, const flow::Counter& stat) {
        increment(report.calls, name, stat.calls);
        increment(report.calls, stage + "_" + name, stat.calls);
        increment(report.calls, "op_callbacks", stat.callbacks);
        increment(report.cache_hits, name, stat.hits);
        increment(report.cache_misses, name, stat.calls);
    };
    add("op_partition", stats.partition);
    add("workload", stats.workload);
}

bool callbacks(const flow::Model& model) {
    return std::ranges::any_of(model->nodes, [](const auto& op) {
        return op.callbacks & (flow::Partition | flow::Workload);
    });
}

string partition_key(const flow::Model& model, const ParallelCandidate& c, const flow::Json& policy) {
    // A model owns its immutable node schema, rule and version handles.
    Key k;
    k.add(reinterpret_cast<uintptr_t>(model.get()));
    k.add(c.mesh.portable().dump());
    k.add(policy.dump());
    return k.take();
}

Part obtain(RequestContext& ctx, const flow::Model& model, size_t index, const ParallelCandidate& c,
            const Graph& previous, bool reuse, vector<flow::Stats>& attempts, const string& stage) {
    auto policy = flow::effective_policy(*model, c.policy);
    auto key = partition_key(model, c, policy);
    auto& state = *ctx.rank;
    auto& report = ctx.report;
    std::ostringstream location;
    location << c.candidate_id << ' ' << stage << " model " << index << ' ';
    const string position = location.str();
    auto observe = [&](Part result) {
        std::lock_guard lock(state.mutex);
        auto [it, fresh] = state.first.try_emplace(key, position, result);
        CM_CHECK(fresh || (!result && !it->second.part) || same_part(result, it->second.part),
                 "partition changed between ", it->second.position, " and ", position);
    };

    // Only an already observed result in this request may be borrowed.
    if (reuse && previous && index < previous->partitions.size()) {
        const auto& hint = previous->partitions[index];
        std::lock_guard lock(state.mutex);
        auto it = state.first.find(key);
        if (it != state.first.end() && original(hint, it->second.part)) {
            increment(report.cache_hits, "partition");
            increment(report.cache_hits, "partitioned_ir");
            return hint;
        }
    }
    auto before = attempts.size();
    auto part = state.partitions.get(key, reuse, report, "partition", [&] {
        Observe frame(state, *model, position);
        auto& stats = attempts.emplace_back();
        prediction::progress("partition", "start", index, ctx.models.cache);
        auto start = std::chrono::steady_clock::now();
        Part result;
        try {
            result = flow::partition_traced(model, c.mesh, policy, reuse, stats);
        } catch (const flow::PartitionError&) {
            count_attempt(report, stage, stats, false, start);
            prediction::progress("partition", "error", index, ctx.models.cache);
            observe({});
            throw;
        } catch (...) {
            count_attempt(report, stage, stats, false, start);
            prediction::progress("partition", "error", index, ctx.models.cache);
            throw;
        }
        count_attempt(report, stage, stats, true, start);
        prediction::progress("partition", "done", result->phases.size(), ctx.models.cache,
                             report.cache_hits["partition"], report.cache_misses["partition"]);
        observe(result);
        return result;
    });
    if (attempts.size() == before) increment(report.cache_hits, "partitioned_ir");
    CM_CHECK(original(part->model, model) && part->mesh == c.mesh && same_json(part->training, policy),
             "incompatible partition ", position);
    return part;
}

} // namespace

Needs derive_impl(RequestContext& ctx, const flow::ModelSet& models, const Workload& w,
                  const ParallelCandidate& c, Graph previous, vector<flow::Stats>& attempts,
                  const string& stage) {
    prepare_rank(ctx);
    size_t batch = 0;
    try {
        auto key = demand_key(ctx, models, w, c);
        bool cache = models.cache;
        vector<Part> parts;
        vector<size_t> first(models.models.size(), w.microbatches.size());
        for (size_t m = 0; m < models.by_microbatch.size(); ++m) {
            auto& pos = first.at(models.by_microbatch[m]);
            pos = std::min(pos, m);
        }
        for (size_t i = 0; i < models.models.size(); ++i) {
            batch = first[i];
            auto& model = models.models[i];
            auto reuse = models.cache && !callbacks(model);
            cache &= reuse;
            auto p = obtain(ctx, model, i, c, previous, reuse, attempts, stage);
            check_layout(*p, c, batch);
            parts.push_back(std::move(p));
        }
        Progress progress(ctx, "rank_requirements");
        auto build = [&] {
            auto q = std::make_shared<RankRequirements>();
            q->key = key;
            q->by_microbatch = models.by_microbatch;
            q->partitions = parts;
            expand(ctx, *q, c);
            return q;
        };
        auto lookup = [&] {
            return ctx.rank->requirements.get(key, cache, ctx.report, "rank_requirements", build);
        };
        Needs result;
        try {
            result = lookup();
        } catch (const HostLimit&) {
            // The partition and its callback observations are already fixed.
            // Only the uncommitted native expansion may be repeated.
            ctx.rank->evict();
            result = lookup();
        }
        progress.count = result->phases.size();
        return result;
    } catch (const flow::PartitionError& e) {
        CM_THROW(CandidateRejected, c.candidate_id, " microbatch ", batch, " axes ", c.mesh.portable(),
                 " ", e.what());
    }
}

} // namespace rank

void prepare_rank(RequestContext& ctx) {
    if (!ctx.rank) ctx.rank = std::make_shared<RankWorkspace>();
}

SemanticKey demand_key(RequestContext& ctx, const flow::ModelSet& models, const Workload& w,
                       const ParallelCandidate& c) {
    rank::validate(ctx, models, w, c);
    flow::Key key;
    key.add("ring-v1/terminal-v1");
    key.add(reinterpret_cast<uintptr_t>(&w));
    key.add(models.models.size());
    for (const auto& model : models.models)
        key.add(rank::partition_key(model, c, flow::effective_policy(*model, c.policy)));
    key.add(models.by_microbatch);
    key.add(c.stage_by_layer.size());
    for (const auto& [name, stage] : c.stage_by_layer) {
        key.add(name);
        key.add(stage);
    }
    key.add(c.replica_by_microbatch);
    key.add(ctx.constraints.has_value());
    if (ctx.constraints) {
        key.add(ctx.constraints->reserve_bytes_per_rank);
        key.add(ctx.constraints->state_bytes_per_parameter.str());
    }
    return key.take();
}

Needs derive(RequestContext& ctx, const flow::ModelSet& models, const Workload& w,
             const ParallelCandidate& c, Graph previous) {
    std::vector<flow::Stats> attempts;
    return rank::derive_impl(ctx, models, w, c, std::move(previous), attempts, "search_partition");
}

bool same_requirements(const RankRequirements& a, const RankRequirements& b) {
    return &a == &b || (a.key == b.key && a.by_microbatch == b.by_microbatch &&
           std::ranges::equal(a.partitions, b.partitions, rank::same_part) &&
           a.ranks == b.ranks && a.recipes == b.recipes &&
           std::ranges::equal(a.phases, b.phases, rank::same_stage) &&
           std::ranges::equal(a.allocations, b.allocations, rank::same_block) &&
           std::ranges::equal(a.exchanges, b.exchanges, rank::same_exchange) &&
           a.messages == b.messages && a.identities == b.identities && a.rules == b.rules);
}

void offer(RequestContext& ctx, const ParallelCandidate& c, Needs need) {
    auto frame = ctx.offers;
    if (!frame) return;
    auto& body = frame->bodies[need->key];
    if (auto other = body.lock()) {
        CM_CHECK(same_requirements(*other, *need), c.candidate_id, " rank requirements changed");
        need = std::move(other);
    } else body = need;
    frame->rows[c.candidate_id] = std::move(need);
}

Needs matched(RequestContext& ctx, const flow::ModelSet& models, const Workload& w,
              const ParallelCandidate& c) {
    if (!ctx.offers || !c.rejection.empty()) return {};
    auto it = ctx.offers->rows.find(c.candidate_id);
    if (it == ctx.offers->rows.end() || it->second->key != demand_key(ctx, models, w, c)) return {};
    return it->second;
}

} // namespace costmodel
