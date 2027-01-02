#include "simulation/execution.hpp"
#include "simulation/evaluation.hpp"
#include "common/text.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <numeric>
#include <tuple>

namespace costmodel::simulation {

std::string invalid(const planning::Invalid& error) {
    return join_text({"incomplete invalid ", error.table, " ", std::to_string(error.index), "\n", error.what()});
}

// Stable radix passes on the original fixed-width IDs preserve FIFO order
// without expanding a sparse label space or relying on hash bucket placement.
std::vector<Index> stream_order(const ExecutablePlan& plan) {
    const auto& rows = plan.submissions;
    std::vector<Index> order(rows.size()), scratch(rows.size());
    std::iota(order.begin(), order.end(), Index{0});
    auto pass = [&](auto key) {
        Index mask = 0;
        for (auto i : order) mask |= key(i) ^ key(order.front());
        for (unsigned shift = 0; mask; shift += 8, mask >>= 8) {
            if (!(mask & 255)) continue;
            std::array<size_t, 256> offsets{};
            auto digit = [&](Index i) { return (key(i) >> shift) & 255; };
            for (auto i : order) ++offsets[digit(i)];
            size_t end = 0;
            for (auto& n : offsets) {
                const auto start = end;
                end += n;
                n = start;
            }
            for (auto i : order) scratch[offsets[digit(i)]++] = i;
            order.swap(scratch);
        }
    };
    pass([&](Index i) { return rows[i].stream; });
    pass([&](Index i) { return plan.graph->phases[rows[i].phase].rank; });
    return order;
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

// Dictionary ordering only needs to distinguish canonical fractions. Numeric
// rational comparison would repeatedly divide large integers at each tree node.
int compare_key(const Exact& a, const Exact& b) {
    int numerator = a.backend().num().compare(b.backend().num());
    return numerator ? numerator : a.backend().denom().compare(b.backend().denom());
}

struct ProfileLess {
    bool operator()(const WorkProfile* a, const WorkProfile* b) const {
        if (a == b) return false;
        if (int order = compare_key(a->launch_ns, b->launch_ns)) return order < 0;
        if (a->workspace_bytes != b->workspace_bytes) return a->workspace_bytes < b->workspace_bytes;
        return std::lexicographical_compare(a->demands.begin(), a->demands.end(),
                                           b->demands.begin(), b->demands.end(),
            [](const Demand& x, const Demand& y) {
                if (x.kind != y.kind) return x.kind < y.kind;
                return compare_key(x.amount, y.amount) < 0;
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
    struct Transition {
        Index node, resource;
        const Exact* amount;
        bool operator<(const Transition& other) const {
            if (node != other.node) return node < other.node;
            if (resource != other.resource) return resource < other.resource;
            // Each trie stores either coarse or exact edges exclusively.
            return amount && compare_key(*amount, *other.amount) < 0;
        }
    };
    std::map<Transition, Index> edges;
    std::map<Index, Index> leaves;

    Index assign(const Amounts& need, bool exact, std::vector<Amounts>& lower) {
        Index node = 0;
        for (const auto& [u, amount] : need)
            node = edges.try_emplace({node, u, exact ? &amount : nullptr}, edges.size() + 1).first->second;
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
        if (group.members.size() == 1) {
            const auto& layout = *index.local[group.members.front()].layout;
            group.need.reserve(layout.slots);
            for (size_t i = 0; i < layout.slots; ++i) {
                const auto& charge = layout.charges[i];
                group.need.emplace_back(charge.resource, charge.amount);
            }
        } else {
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
            group.need.assign(total.begin(), total.end());
        }
        if (!group.need.empty()) add(index.max_events, group.members.size());  // One wait per phase at most.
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
        // Registration reachability is complete. The plan builds its own
        // successor table with distinct hard and explicit wait provenance.
        decltype(index->shape.succ)().swap(index->shape.succ);
        std::vector<Index> blocks(graph->ranks.size()), phases(graph->ranks.size()), work(graph->ranks.size());
        for (const auto& block : graph->allocations) index->block.push_back(blocks[block.rank]++);
        index->uses.resize(graph->allocations.size());
        index->max_events = graph->exchanges.size();  // One meet per exchange.

        std::vector<std::optional<Index>> ids(enabled ? graph->profiles.size() : 0);
        auto hint = profiles.end();
        using LayoutKey = std::pair<Index, const decltype(Phase::resources)&>;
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
            add(index->demands, profile.demands.size());
            if (enabled) {
                auto& id = ids[phase.profile];
                bool hit = id.has_value();
                if (!id) {
                    // Ordered runs can start anywhere in the table. Hint the
                    // successor of the previous match and retain full key
                    // comparisons for arbitrary order.
                    const Index next = profiles.size();
                    auto row = profiles.try_emplace(hint, &profile, next);
                    hint = std::next(row);
                    id = row->second;
                    hit = *id != next;
                }
                record("sim_profile", hit);
                auto [binding, inserted] = bindings.try_emplace({*id, phase.resources});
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
    Index first = n;
    for (auto i : stream_order(*plan)) {
        const auto& row = plan->submissions[i];
        if (first == n || row.stream != plan->submissions[first].stream ||
            graph.phases[row.phase].rank != graph.phases[plan->submissions[first].phase].rank)
            first = i;
        spec->stream[row.phase] = plan->submissions[first].phase;
    }
    // Assign stream IDs in submission order for deterministic diagnostics.
    std::vector<Index> counts(graph.ranks.size());
    for (const auto& row : plan->submissions) {
        const Index p = row.phase, r = graph.phases[p].rank;
        auto& stream = spec->stream[p];
        if (stream == p) {
            stream = spec->streams.size();
            spec->streams.push_back({r, counts[r]++, row.stream, {}});
        } else stream = spec->stream[stream];
        spec->streams[stream].fifo.push_back(p);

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
    spec->workspace = workspace_bytes(*spec);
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
        } catch (HostLimit& error) {
            error.at_plan(plan->plan_id, host_progress.batch, i, 0, 0);
            throw;
        } catch (const planning::Invalid& error) {
            out[i].issue = invalid(error);
        }
    }
    return out;
}

}  // namespace costmodel::simulation
