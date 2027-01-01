#include "rank/workspace.hpp"

#include "common/workers.hpp"
#include "common/thread.hpp"
#include "planning/structure.hpp"

namespace costmodel {
namespace rank {
namespace {

void check_placement(const RequestContext& ctx, const ParallelCandidate& c) {
    c.mesh.check();
    auto& m = c.mesh;
    Index count = flow::prod({m.tp, m.cp, m.ep, m.dp, m.pp});
    CM_CHECK(c.device_by_rank.size() == count, c.candidate_id, " missing rank placement");
    std::unordered_set<string> used;
    for (Index r = 0; r < count; ++r) {
        auto& device = c.device_by_rank[r];
        CM_CHECK(ctx.hardware.by_id.contains(device) && used.insert(device).second, c.candidate_id,
                 " rank ", r, " unknown or repeated device ", device);
    }
}

struct Item {
    ResourceKind kind;
    string key;
    const Exact* capacity;
    Big amount;
    string capability;
};

struct Quote {
    const Recipe& work;
    boost::container::small_vector<Item, 4> items;
    TimeNs launch = 0;
    const string* source = nullptr;
    const string* destination = nullptr;

    string profile_key() const {
        Key k;
        k.add(launch.str());
        k.add(work.workspace);
        k.add(items.size());
        for (const auto& item : items) {
            k.add(Int(item.kind));
            k.add(item.amount.str());
        }
        return k.take();
    }

    std::shared_ptr<const WorkProfile> price(const RequestContext& ctx, Prediction& report,
                                             const string& profile, const string& rule, Index price_template) const {
        Key k;
        if (ctx.models.cache) {
            k.add(rule);
            k.add(price_template);
            k.add(profile);
            k.add(reinterpret_cast<uintptr_t>(ctx.hardware.model.get()));
            k.add(bool(source));
            if (source) {
                k.add(*source);
                k.add(*destination);
            }
            for (const auto& item : items) {
                k.add(item.capability);
                k.add(item.capacity->str());
            }
        }
        return ctx.rank->prices.get(k.take(), ctx.models.cache, report, "price", [&] {
            auto value = std::make_shared<WorkProfile>();
            value->workspace_bytes = work.workspace;
            value->launch_ns = launch;
            for (auto& item : items) value->demands.push_back({item.kind, Exact(item.amount)});
            return value;
        }, rule);
    }
};

// The placement fixes the devices behind these rank coordinates for one
// binding. Keep route choices local to a worker's chunk.
using Routes = std::map<std::tuple<Index, Index, Bytes>, const Link*>;

class Binding {
    RequestContext& ctx;
    const ParallelCandidate& c;
    const RankRequirements& q;
    vector<const Device*> devices;
    vector<Exact> slots;

  public:
    Binding(RequestContext& ctx, const RankRequirements& q, const ParallelCandidate& c)
        : ctx(ctx), c(c), q(q) {
        CM_CHECK(q.ranks.size() == c.device_by_rank.size(), "incomplete rank requirements");
        for (auto& id : c.device_by_rank) {
            auto index = ctx.hardware.by_id.at(id);
            auto& d = ctx.hardware.model->devices.at(index);
            devices.push_back(&d);
            slots.emplace_back(d.sm_count);
        }
    }

    Rank placed(Index r) const {
        const auto& d = *devices.at(r);
        const auto& need = q.ranks.at(r);
        Big lower = need.W + need.U + need.B;
        CM_REQUIRE(CandidateRejected, lower <= d.available_bytes, c.candidate_id, " rank ", r,
                   " requires ", lower, " B, available ", d.available_bytes);
        CM_REQUIRE(CandidateRejected, need.slots <= d.sm_count, "rank ", r, " insufficient SM slots");
        if (ctx.constraints)
            CM_CHECK(c.estimated_bytes_by_rank.size() == devices.size() && c.estimated_bytes_by_rank[r] == lower,
                     c.candidate_id, " rank ", r, " inconsistent memory estimate");
        return {d.device_id, d.available_bytes - narrow(need.B)};
    }

    Quote quote(Index id, Routes* routes = nullptr) const {
        const auto& stage = q.phases.at(id);
        const auto& d = *devices.at(stage.rank);
        auto key = field(d.device_id);
        Quote quote{q.recipes.at(stage.recipe)};
        auto& work = quote.work;
        if (work.slots)
            quote.items.push_back({ResourceKind::sm_slots, field("sm") + key, &slots[stage.rank], work.slots});
        for (const auto& [capability, n] : work.compute) {
            auto rate = d.ops_per_ns.find(capability);
            CM_REQUIRE(CandidateRejected, rate != d.ops_per_ns.end(), c.candidate_id, " rank ", stage.rank,
                       " phase ", id, " missing capability ", capability);
            quote.items.push_back({ResourceKind::compute, field("op") + key + field(capability),
                                   &rate->second, n, capability});
        }
        Big bytes = 0;
        for (auto* ports : {&stage.reads, &stage.writes})
            for (const auto& access : *ports) bytes += access.bytes;
        if (bytes) quote.items.push_back({ResourceKind::hbm, field("hbm") + key, &d.hbm_bytes_per_ns, bytes});
        if (stage.message) {
            auto& message = q.messages.at(*stage.message);
            const auto& dest = devices.at(message.destination)->device_id;
            CM_CHECK(message.source == stage.rank && message.phase == id && message.bytes,
                     "unexpected link sender ", id);
            const Link* link;
            if (routes) {
                auto [slot, fresh] = routes->try_emplace(
                    std::tuple{message.source, message.destination, message.bytes});
                if (fresh) slot->second = route(ctx, d.device_id, dest, message.bytes);
                link = slot->second;
            } else link = route(ctx, d.device_id, dest, message.bytes);
            CM_REQUIRE(CandidateRejected, link, c.candidate_id, " rank ", stage.rank, " phase ", id,
                       " missing route ", d.device_id, " -> ", dest);
            quote.launch = link->latency_ns;
            quote.source = &d.device_id;
            quote.destination = &dest;
            quote.items.push_back({ResourceKind::link, field("link") + field(link->resource_id),
                                   &link->bytes_per_ns, message.bytes});
        }
        return quote;
    }
};

struct Priced {
    Quote quote;
    string key;
    std::shared_ptr<const WorkProfile> profile;
};

struct Batch {
    vector<Priced> rows;
    Prediction report;

    void merge(Prediction& dest) const {
        for (auto field : {&Prediction::calls, &Prediction::cache_hits, &Prediction::cache_misses})
            for (const auto& [name, n] : report.*field) increment(dest.*field, name, n);
    }
};

void fill(RequestContext& ctx, const Binding& binding, const RankRequirements& q, DistributedIR& graph) {
    Progress progress(ctx, "price");
    std::unordered_map<string, Index> resources, profiles;
    const size_t count = q.phases.size();
    graph.phases.resize(count);
    auto& ledger = active_ledger();
    auto prepare = [&](Batch& batch, size_t start, size_t stop) {
        BudgetScope scope(ctx.account, {}, ledger);
        Routes routes;
        batch.rows.reserve(stop - start);
        for (size_t i = start; i < stop; ++i) {
            auto quote = binding.quote(i, ctx.models.cache ? &routes : nullptr);
            auto key = quote.profile_key();
            auto profile = quote.price(ctx, batch.report, key, q.rules.at(i), q.phases[i].price_template);
            batch.rows.push_back({std::move(quote), std::move(key), std::move(profile)});
            auto& s = q.phases[i];
            auto& p = graph.phases[i];
            p.rank = s.rank;
            p.logical_id = q.identities.at(s.instance);
            p.predecessors = s.predecessors;
            p.reads = s.reads;
            p.writes = s.writes;
        }
    };

    // Workers fill disjoint ranges. Join in phase order before assigning any
    // graph-local ID, so thread completion order never changes the graph.
    size_t workers = std::clamp<size_t>(ctx.workers, 1, std::max<size_t>(1, count / 64));
    size_t grain = std::min<size_t>(512, count / workers + 1);
    while (progress.count < count) {
        size_t start = progress.count;
        auto remaining = count - start;
        auto size = std::min(workers, 1 + (remaining - 1) / grain);
        vector<Batch> batches;
        try {
            batches.resize(size);
            vector<WorkerThread> tasks;
            for (size_t j = 1; j < size; ++j) {
                auto begin = start + j * grain;
                tasks.emplace_back([&, j, begin] {
                    prepare(batches[j], begin, std::min(begin + grain, count));
                });
            }
            prepare(batches[0], start, std::min(start + grain, count));
            for (auto& task : tasks) task.get();
        } catch (const HostLimit&) {
            // No rows from this block have been published. Retry only pure
            // work, first with one worker and then with one row at a time.
            if (workers == 1 && grain == 1) throw;
            if (workers == 1) grain = 1;
            workers = 1;
            ctx.rank->evict();
            for (auto& batch : batches) {
                batch.rows.clear();
                batch.merge(ctx.report);
            }
            continue;
        } catch (...) {
            for (auto& batch : batches) batch.merge(ctx.report);
            throw;
        }
        for (auto& batch : batches) {
            batch.merge(ctx.report);
            for (auto& row : batch.rows) {
                auto& p = graph.phases[progress.count++];
                auto [it, first] = profiles.try_emplace(std::move(row.key), graph.profiles.size());
                if (first) graph.profiles.push_back(*row.profile);
                p.profile = it->second;
                for (const auto& item : row.quote.items) {
                    auto [ref, fresh] = resources.try_emplace(item.key, graph.resources.size());
                    if (fresh) graph.resources.push_back({item.key, item.kind, *item.capacity});
                    p.resources.push_back(ref->second);
                }
            }
        }
        progress.block();
    }
}

void check_graph(RequestContext& ctx, const Binding& binding, const RankRequirements& q,
                 const DistributedIR& graph) {
    auto& id = graph.candidate_id;
    CM_CHECK(!graph.mock && graph.by_microbatch == q.by_microbatch &&
             std::ranges::equal(graph.partitions, q.partitions, same_part), id, " mismatched partitions");
    CM_CHECK(std::ranges::equal(graph.allocations, q.allocations, same_block), id, " allocation mismatch");
    CM_CHECK(std::ranges::equal(graph.exchanges, q.exchanges, same_exchange), id, " exchange mismatch");
    CM_CHECK(graph.ranks.size() == q.ranks.size() && graph.phases.size() == q.phases.size(),
             id, " graph sizes differ");
    for (Index r = 0; r < graph.ranks.size(); ++r) {
        auto expected = binding.placed(r);
        CM_CHECK(graph.ranks[r].device == expected.device &&
                 graph.ranks[r].capacity_bytes == expected.capacity_bytes, id, " bad placement at rank ", r);
    }
    std::unordered_set<string> resources;
    vector<bool> used(graph.profiles.size());
    for (auto& r : graph.resources)
        CM_CHECK(resources.insert(r.key).second, id, " duplicated physical resource ", r.key);
    // This binding fixes hardware, endpoints and routing rules. Never trust
    // compiler selections or carry a route across independent verifications.
    Routes routes;
    for (Index i = 0; i < q.phases.size(); ++i) {
        const auto& p = graph.phases[i];
        const auto& s = q.phases[i];
        CM_CHECK(p.rank == s.rank && p.logical_id == q.identities.at(s.instance) &&
                 p.predecessors == s.predecessors && std::ranges::equal(p.reads, s.reads, same_access) &&
                 std::ranges::equal(p.writes, s.writes, same_access), id, " rank ", s.rank,
                 " phase ", i, " identity, predecessors or accesses differ");
        auto expected = binding.quote(i, ctx.models.cache ? &routes : nullptr);
        const auto& profile = graph.profiles.at(p.profile);
        used.at(p.profile) = true;
        CM_CHECK(profile.launch_ns == expected.launch && profile.workspace_bytes == expected.work.workspace &&
                 profile.demands.size() == expected.items.size() && p.resources.size() == expected.items.size(),
                 id, " rank ", s.rank, " phase ", i, " invalid profile");
        for (size_t j = 0; j < p.resources.size(); ++j) {
            const auto& resource = graph.resources.at(p.resources[j]);
            resources.erase(resource.key);
            const auto& item = expected.items[j];
            auto& demand = profile.demands[j];
            CM_CHECK(demand.kind == item.kind && demand.amount == item.amount && resource.kind == item.kind &&
                     resource.key == item.key && resource.capacity == *item.capacity,
                     id, " rank ", s.rank, " phase ", i, " mismatched demand ", j);
        }
    }
    CM_CHECK(resources.empty() && std::ranges::find(used, false) == used.end(), id, " unused price rows");
    increment(ctx.report.calls, "verify_route", ctx.models.cache ? routes.size() : q.messages.size());
}

Graph build_graph(RequestContext& ctx, const RankRequirements& q, const std::shared_ptr<const Workload>& w,
                  const Hardware& h, const ParallelCandidate& c) {
    Binding binding(ctx, q, c);
    auto graph = std::make_shared<DistributedIR>();
    graph->candidate_id = c.candidate_id;
    graph->workload_id = w->workload_id;
    graph->workload = w;
    graph->hardware = h;
    graph->candidate = std::make_shared<ParallelCandidate>(c);
    graph->partitions = q.partitions;
    graph->by_microbatch = q.by_microbatch;
    if (q.partitions.size() == 1) graph->static_ir = q.partitions.front();
    graph->allocations = q.allocations;
    graph->exchanges = q.exchanges;
    graph->ranks.reserve(q.ranks.size());
    for (Index r = 0; r < q.ranks.size(); ++r) graph->ranks.push_back(binding.placed(r));

    fill(ctx, binding, q, *graph);
    ctx.rank->retry_pure([&] { planning::inspect(*graph); });
    return graph;
}

} // namespace
} // namespace rank

Graph materialize(RequestContext& ctx, const RankRequirements& q, std::shared_ptr<const Workload> w,
                  Hardware h, const ParallelCandidate& c) {
    rank::EntryBudget budget(ctx);
    CM_CHECK(original(ctx.hardware.model, h) && original(ctx.validated_workload, w),
             "unexpected workload or hardware");
    prepare_rank(ctx);
    return ctx.rank->retry_pure([&] { return rank::build_graph(ctx, q, w, h, c); });
}

Graph compile_rank(RequestContext& ctx, const flow::ModelSet& models, std::shared_ptr<const Workload> w,
                   Hardware h, const ParallelCandidate& c, Graph previous) {
    rank::EntryBudget budget(ctx);
    CM_CHECK(owned(w) && owned(h), "missing workload or hardware ownership");
    prepare_rank(ctx);
    ctx.rank->retry_pure([&] {
        if (!original(ctx.hardware.model, h)) ctx.hardware = index_hardware(h);
        rank::check_placement(ctx, c);
        bind_rank_inputs(ctx, models, *w, w);
    });
    std::vector<flow::Stats> attempts;
    try {
        auto need = rank::derive_impl(ctx, models, *w, c, std::move(previous), attempts, "compile_partition");
        auto graph = materialize(ctx, *need, w, h, c);
        ctx.rank->retry_pure([&] { offer(ctx, c, need); });
        return graph;
    } catch (const CandidateRejected& e) {
        // A shared computation may propagate the same exception to several
        // waiters. Only this call owns these attempt counters.
        CandidateRejected rejected(e.what());
        rejected.attempts = std::move(attempts);
        throw rejected;
    }
}

planning::Structure verify_rank_structure(RequestContext& ctx, const flow::ModelSet& models, const Workload& w,
                                          const ParallelCandidate& c, const Graph& graph, Needs need) {
    rank::EntryBudget budget(ctx);
    CM_CHECK(owned(graph) && original(ctx.hardware.model, graph->hardware) && graph->workload.get() == &w,
             "unexpected graph ownership");
    prepare_rank(ctx);
    ctx.rank->retry_pure([&] { bind_rank_inputs(ctx, models, w, graph->workload); });
    try {
        if (!need) {
            std::vector<flow::Stats> attempts;
            need = rank::derive_impl(ctx, models, w, c, {}, attempts, "verify_partition");
        }
        return ctx.rank->retry_pure([&] {
            CM_CHECK(need->key == demand_key(ctx, models, w, c), "wrong candidate evidence");
            auto structure = planning::inspect(*graph);
            rank::check_graph(ctx, rank::Binding(ctx, *need, c), *need, *graph);
            return structure;
        });
    } catch (const CandidateRejected& e) {
        CM_THROW(flow::Error, c.candidate_id, " infeasible graph from compiler: ", e.what());
    }
}

void verify_rank(RequestContext& ctx, const flow::ModelSet& models, const Workload& w,
                 const ParallelCandidate& c, const Graph& graph, Needs need) {
    verify_rank_structure(ctx, models, w, c, graph, std::move(need));
}

Graph RankCompiler::compile(const flow::ModelSet& models, std::shared_ptr<const Workload> w,
                            Hardware h, const ParallelCandidate& c, Graph previous) const {
    RequestContext ctx;
    ctx.workers = worker_limit();
    ctx.account = active_ledger().open();
    BudgetScope budget(ctx.account, {}, active_ledger());
    return compile_rank(ctx, models, std::move(w), std::move(h), c, std::move(previous));
}

} // namespace costmodel
