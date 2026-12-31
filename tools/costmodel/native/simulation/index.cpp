#include "simulation/execution.hpp"
#include "simulation/evaluation.hpp"

#include <algorithm>
#include <limits>
#include <tuple>
#include <unordered_map>

namespace costmodel::simulation {

std::string invalid(const planning::Invalid& error) {
    return "incomplete invalid " + error.table + " " + std::to_string(error.index) + "\n" + error.what();
}

namespace {

static_assert(sizeof(size_t) <= sizeof(Index));

void add(Index& value, Index count) {
    CM_CHECK(count <= std::numeric_limits<Index>::max() - value, "simulation index overflow");
    value += count;
}

struct GraphLess {
    bool operator()(const Graph& a, const Graph& b) const {
        if (a.get() != b.get()) return std::less{}(a.get(), b.get());
        return a.owner_before(b);
    }
};

struct RowsLess {
    bool operator()(const Plan& a, const Plan& b) const {
        if (a.get() == b.get()) return false;
        return std::lexicographical_compare(a->submissions.begin(), a->submissions.end(),
                                           b->submissions.begin(), b->submissions.end(),
            [](const Submission& x, const Submission& y) {
                return std::tie(x.phase, x.stream, x.waits) < std::tie(y.phase, y.stream, y.waits);
            });
    }
};

struct ProfileLess {
    bool operator()(const WorkProfile* a, const WorkProfile* b) const {
        if (a == b) return false;
        if (a->launch_ns != b->launch_ns) return a->launch_ns < b->launch_ns;
        if (a->workspace_bytes != b->workspace_bytes) return a->workspace_bytes < b->workspace_bytes;
        return std::lexicographical_compare(a->demands.begin(), a->demands.end(),
                                           b->demands.begin(), b->demands.end(),
            [](const Demand& x, const Demand& y) {
                return std::tie(x.kind, x.amount) < std::tie(y.kind, y.amount);
            });
    }
};

std::shared_ptr<const Layout> bind_layout(const Phase& phase, const WorkProfile& cost) {
    auto layout = std::make_shared<Layout>();
    std::map<std::pair<bool, Index>, Charge> ordered;
    for (Index j = 0; j < cost.demands.size(); ++j) {
        const auto& demand = cost.demands[j];
        if (demand.amount == 0) continue;
        const Index u = phase.resources[j];
        auto& charge = ordered[{demand.kind != ResourceKind::sm_slots, u}];
        charge.resource = u;
        charge.amount += demand.amount;
        charge.positions.push_back(j);
    }
    for (auto& [key, charge] : ordered) {
        if (!key.first) ++layout->slots;
        layout->charges.push_back(std::move(charge));
    }
    return layout;
}

// Trie edges keep comparisons independent of the length of common prefixes.
struct Classes {
    using Transition = std::tuple<Index, Index, Exact>;
    std::map<Transition, Index> edges;
    std::map<Index, Index> leaves;

    Index assign(const Amounts& need, bool exact, std::vector<Amounts>& lower) {
        Index node = 0;
        for (const auto& [u, amount] : need)
            node = edges.try_emplace({node, u, exact ? amount : Exact(0)}, edges.size() + 1).first->second;
        auto [leaf, inserted] = leaves.try_emplace(node, lower.size());
        if (inserted) lower.push_back(need);
        else if (!exact) {
            auto& minimum = lower[leaf->second];
            for (size_t d = 0; d < need.size(); ++d)
                minimum[d].second = std::min(minimum[d].second, need[d].second);
        }
        return leaf->second;
    }
};

void build_groups(GraphIndex& index) {
    const auto& graph = *index.source;
    index.groups.resize(graph.phases.size());
    index.endpoint.resize(graph.phases.size());
    for (const auto& exchange : graph.exchanges)
        for (Index i = 0; i < exchange.endpoints.size(); ++i)
            index.endpoint[exchange.endpoints[i]] = i;
    for (Index p = 0; p < graph.phases.size(); ++p)
        index.groups[index.shape.root[p]].members.push_back(p);

    Classes coarse, exact;
    for (auto& group : index.groups) {
        if (group.members.empty()) continue;
        group.by_rank = group.members;
        std::sort(group.by_rank.begin(), group.by_rank.end(), [&](Index a, Index b) {
            return graph.phases[a].rank < graph.phases[b].rank;
        });
        std::map<Index, Exact> total;
        for (auto p : group.members) {
            const auto& layout = *index.local[p].layout;
            for (size_t i = 0; i < layout.slots; ++i) {
                const auto& charge = layout.charges[i];
                total[charge.resource] += charge.amount;
            }
        }
        if (!total.empty()) add(index.max_events, group.members.size());  // At most one wait per phase.
        group.need.assign(total.begin(), total.end());
        group.coarse = coarse.assign(group.need, false, index.lower);
        group.exact = exact.assign(group.need, true, index.lower);
    }
}

struct Cache {
    bool enabled;
    Prediction* stats;
    std::map<const WorkProfile*, Index, ProfileLess> profiles;

    void record(const char* name, bool hit) const {
        if (stats) add((hit ? stats->cache_hits : stats->cache_misses)[name], 1);
    }

    std::shared_ptr<const GraphIndex> build_graph(const Graph& graph) {
        auto index = std::make_shared<GraphIndex>();
        index->source = graph;
        index->shape = planning::inspect(*graph);
        std::vector<Index> blocks(graph->ranks.size()), phases(graph->ranks.size()), work(graph->ranks.size());
        for (const auto& block : graph->allocations) index->block.push_back(blocks[block.rank]++);
        index->uses.resize(graph->allocations.size());
        index->max_events = graph->exchanges.size();  // One meet per exchange.

        using LayoutKey = std::pair<Index, decltype(Phase::resources)>;
        std::map<LayoutKey, std::shared_ptr<const Layout>> bindings;
        index->local.reserve(graph->phases.size());
        for (const auto& phase : graph->phases) {
            const Index r = phase.rank;
            const auto& profile = graph->profiles[phase.profile];
            const Index p = index->local.size();
            add(index->max_events, index->shape.reg[r] == p ? 3 : 4);
            if (index->shape.exchange[p]) add(index->max_events, 1);
            if (profile.workspace_bytes) add(index->max_events, 2);
            auto& local = index->local.emplace_back();
            local.phase = phases[r]++;
            local.work = work[r];
            add(work[r], profile.demands.size());
            if (enabled) {
                auto [row, fresh] = profiles.try_emplace(&profile, profiles.size());
                record("sim_profile", !fresh);
                auto [binding, inserted] = bindings.try_emplace({row->second, phase.resources});
                record("sim_binding", !inserted);
                if (inserted) binding->second = bind_layout(phase, profile);
                local.layout = binding->second;
            } else {
                record("sim_profile", false);
                record("sim_binding", false);
                local.layout = bind_layout(phase, profile);
            }
            local.binding = index->bindings;
            add(index->bindings, local.layout->charges.size());
            add(index->max_events, host_bytes(local.layout->slots, 2));
            add(index->max_events, host_bytes(local.layout->charges.size() - local.layout->slots, 4));

            std::map<Index, Index> touch;
            for (const auto* accesses : {&phase.reads, &phase.writes}) {
                for (const auto& access : *accesses) {
                    const auto a = access.allocation;
                    const auto& block = graph->allocations[a];
                    if (!index->uses[a] && block.bytes) add(index->max_events, block.persistent ? 1 : 2);
                    add(touch[a], 1);
                    add(index->uses[a], 1);
                }
            }
            local.touch.assign(touch.begin(), touch.end());
        }
        build_groups(*index);
        return index;
    }
};

std::shared_ptr<const Spec> build_spec(const Plan& plan, const std::shared_ptr<const GraphIndex>& index) {
    planning::check_rows(index->shape, plan->submissions);
    auto spec = std::make_shared<Spec>();
    spec->source = plan;
    spec->index = index;
    const auto& graph = *plan->graph;
    const auto n = graph.phases.size();
    spec->stream.resize(n);
    spec->missing.resize(n);
    spec->succ.resize(n);
    std::vector<std::unordered_map<Index, Index>> streams(graph.ranks.size());
    for (const auto& row : plan->submissions) {
        const Index p = row.phase, r = graph.phases[p].rank;
        auto& rank = streams[r];
        auto [it, fresh] = rank.try_emplace(row.stream, spec->streams.size());
        if (fresh) spec->streams.push_back({r, rank.size() - 1, row.stream, {}});
        spec->stream[p] = it->second;
        spec->streams[it->second].fifo.push_back(p);

        // Each parent's last successor is enough to merge a wait with a hard edge here.
        auto add_parent = [&](Index parent, bool hard) {
            auto& edges = spec->succ[parent];
            if (!edges.empty() && edges.back().phase == p) edges.back().wait = true;
            else {
                edges.push_back({p, hard, !hard});
                ++spec->missing[p];
            }
        };
        for (Index parent : index->shape.pred[p]) add_parent(parent, true);
        for (Index parent : row.waits) add_parent(parent, false);
    }
    return spec;
}

}  // namespace

std::vector<Prepared> prepare(std::span<const Plan> plans, bool cache, Prediction* stats) {
    struct Entries {
        std::shared_ptr<const GraphIndex> index;
        std::map<Plan, std::shared_ptr<const Spec>, RowsLess> submissions;
    };
    std::map<Graph, Entries, GraphLess> graphs;
    Cache layouts{cache, stats};
    std::vector<Prepared> out(plans.size());
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto& plan = plans[i];
        try {
            Entries standalone;
            auto& entry = cache ? graphs[plan->graph] : standalone;
            layouts.record("sim_graph", bool(entry.index));
            if (!entry.index) entry.index = layouts.build_graph(plan->graph);
            auto found = entry.submissions.find(plan);
            out[i].reused = found != entry.submissions.end();
            layouts.record("sim_plan", out[i].reused);
            if (out[i].reused) out[i].spec = found->second;
            else {
                auto spec = build_spec(plan, entry.index);
                if (plan->graph->phases.empty()) out[i].issue = "incomplete empty";
                else {
                    if (cache) entry.submissions.emplace(plan, spec);
                    out[i].spec = std::move(spec);
                }
            }
        } catch (const planning::Invalid& error) {
            out[i].issue = invalid(error);
        }
    }
    return out;
}

}  // namespace costmodel::simulation
