#include "planning/structure.hpp"
#include "common/text.hpp"

#include <algorithm>
#include <numeric>

namespace costmodel::planning {
namespace {

using std::to_string;

bool valid(ResourceKind kind) {
    switch (kind) {
        case ResourceKind::sm_slots:
        case ResourceKind::compute:
        case ResourceKind::hbm:
        case ResourceKind::link:
            return true;
    }
    return false;
}

void inspect_phases(Structure& s) {
    const auto& graph = *s.g;
    const auto n = graph.phases.size();
    std::vector<std::optional<Index>> seen(n);
    for (Index p = 0; p < n; ++p) {
        const auto& phase = graph.phases[p];
        auto invalid = [&](std::string reason) {
            throw Invalid(graph, "phases", p, join_text({"rank ", to_string(phase.rank), " ", reason}));
        };
        if (phase.rank >= graph.ranks.size()) invalid("out of range");
        if (phase.profile >= graph.profiles.size()) invalid("invalid profile");
        const auto& demands = graph.profiles[phase.profile].demands;
        if (phase.resources.size() != demands.size()) invalid("resource count differs from demand count");
        for (Index i = 0; i < demands.size(); ++i) {
            auto u = phase.resources[i];
            if (u >= graph.resources.size() || graph.resources[u].kind != demands[i].kind)
                invalid("invalid resource binding " + to_string(u));
        }
        for (Index parent : phase.predecessors) {
            if (parent >= n || parent == p) invalid("invalid predecessor " + to_string(parent));
            if (seen[parent] == p) continue;
            seen[parent] = p;
            s.pred[p].push_back(parent);
            s.succ[parent].push_back(p);
        }
        for (const auto* accesses : {&phase.reads, &phase.writes}) {
            for (const auto& access : *accesses) {
                const auto a = access.allocation;
                if (a >= graph.allocations.size()) invalid("invalid allocation " + to_string(a));
                const auto& block = graph.allocations[a];
                if (block.rank != phase.rank || access.offset > block.bytes ||
                    access.bytes > block.bytes - access.offset)
                    invalid("invalid access to allocation " + to_string(a));
            }
        }
    }
}

void inspect_exchanges(Structure& s) {
    const auto& graph = *s.g;
    std::vector<std::optional<Index>> last(graph.ranks.size());
    std::vector<Index> position(graph.phases.size());
    for (Index e = 0; e < graph.exchanges.size(); ++e) {
        const auto& row = graph.exchanges[e];
        auto endpoint = [&](Index pos, Index p) {
            if (p >= graph.phases.size()) return join_text({" position ", to_string(pos), " phase ", to_string(p)});
            return join_text({" position ", to_string(pos), " phase ", to_string(p),
                              " rank ", to_string(graph.phases[p].rank)});
        };
        if (row.endpoints.empty() || (row.kind == "SendRecv" && row.endpoints.size() != 2)) {
            std::string reason = row.endpoints.empty() ? "empty exchange" : "SendRecv requires two endpoints";
            for (Index i = 0; i < row.endpoints.size(); ++i) append_text(reason, endpoint(i, row.endpoints[i]));
            throw Invalid(graph, "exchanges", e, reason);
        }
        auto root = *std::min_element(row.endpoints.begin(), row.endpoints.end());
        for (Index i = 0; i < row.endpoints.size(); ++i) {
            const auto p = row.endpoints[i];
            if (p >= s.exchange.size())
                throw Invalid(graph, "exchanges", e, join_text({"invalid endpoint", endpoint(i, p)}));
            const auto rank = graph.phases[p].rank;
            if (s.exchange[p])
                throw Invalid(graph, "exchanges", e, join_text({"reused endpoint", endpoint(i, p),
                    " conflicts with exchange ", to_string(*s.exchange[p]), endpoint(position[p], p)}));
            if (last[rank] && s.exchange[*last[rank]] == e) {
                const auto other = *last[rank];
                throw Invalid(graph, "exchanges", e, join_text({"duplicate rank", endpoint(i, p),
                    " conflicts with", endpoint(position[other], other)}));
            }
            s.exchange[p] = e;
            s.root[p] = root;
            position[p] = i;
            last[rank] = p;
        }
    }
}

void inspect_registrations(Structure& s, const std::vector<bool>& zero_cost) {
    const auto& graph = *s.g;
    if (graph.allocations.empty()) return; // Accesses were validated by inspect_phases.
    std::vector<bool> reached(graph.phases.size()), seen(graph.allocations.size());
    std::vector<Index> queue;
    for (Index p = 0; p < graph.phases.size(); ++p) {
        const auto& phase = graph.phases[p];
        if (s.exchange[p] || !phase.predecessors.empty() || !phase.writes.empty() ||
            phase.reads.empty() || !zero_cost[phase.profile])
            continue;
        if (!std::all_of(phase.reads.begin(), phase.reads.end(), [&](const Access& a) {
                return a.bytes == 0 && graph.allocations[a.allocation].persistent;
            })) continue;
        auto& first = s.reg[phase.rank];
        for (Index i = 0; i < phase.reads.size(); ++i) {
            const auto block = phase.reads[i].allocation;
            if (seen[block]) {
                // Only a registration on this rank can have read the same block.
                auto prior = first.value_or(p);
                auto find = [&](Index at) -> Index {
                    const auto& reads = graph.phases[at].reads;
                    return std::ranges::find(reads, block, &Access::allocation) - reads.begin();
                };
                auto position = find(prior);
                if (position == graph.phases[prior].reads.size()) {
                    prior = p;
                    position = find(prior);
                }
                throw Invalid(graph, "registrations", p, join_text({"duplicate allocation ", to_string(block),
                    " on rank ", to_string(phase.rank), " read ", to_string(i),
                    " conflicts with phase ", to_string(prior), " read ", to_string(position)}));
            }
            seen[block] = true;
        }
        if (first)
            throw Invalid(graph, "registrations", p, join_text({"second registration on rank ", to_string(phase.rank),
                " conflicts with phase ", to_string(*first)}));
        first = p;
        reached[p] = true;
        queue.push_back(p);
    }
    if (queue.empty()) return;
    for (size_t i = 0; i < queue.size(); ++i) {
        const auto p = queue[i];
        for (const auto q : s.succ[p]) {
            if (reached[q] || graph.phases[q].rank != graph.phases[p].rank) continue;
            reached[q] = true;
            queue.push_back(q);
        }
    }
    for (Index p = 0; p < graph.phases.size(); ++p) {
        const auto r = graph.phases[p].rank;
        if (s.reg[r] && !reached[p])
            throw Invalid(graph, "registrations", p, "unreachable from registration of rank " + to_string(r));
    }
}

}  // namespace

Invalid::Invalid(const DistributedIR& graph, std::string name, Index row, std::string reason)
    : flow::Error(join_text({"candidate ", graph.candidate_id, " ", name, " ", to_string(row), " ", reason})),
      table(std::move(name)), index(row) {}

Structure inspect(const DistributedIR& graph) {
    for (Index u = 0; u < graph.resources.size(); ++u) {
        const auto& resource = graph.resources[u];
        if (!valid(resource.kind) || resource.capacity <= 0)
            throw Invalid(graph, "resources", u, "invalid kind or nonpositive capacity");
    }
    std::vector<bool> zero_cost(graph.allocations.empty() ? 0 : graph.profiles.size());
    for (Index i = 0; i < graph.profiles.size(); ++i) {
        const auto& profile = graph.profiles[i];
        if (profile.launch_ns < 0) throw Invalid(graph, "profiles", i, "negative launch time");
        for (const auto& demand : profile.demands)
            if (!valid(demand.kind) || demand.amount < 0)
                throw Invalid(graph, "profiles", i, "invalid demand");
        if (!zero_cost.empty())
            zero_cost[i] = profile.demands.empty() && profile.launch_ns == 0 && !profile.workspace_bytes;
    }
    for (Index a = 0; a < graph.allocations.size(); ++a)
        if (graph.allocations[a].rank >= graph.ranks.size())
            throw Invalid(graph, "allocations", a, "invalid rank " + to_string(graph.allocations[a].rank));

    const auto n = graph.phases.size();
    Structure s{&graph};
    s.pred.resize(n);
    s.succ.resize(n);
    s.exchange.resize(n);
    s.reg.resize(graph.ranks.size());
    s.root.resize(n);
    std::iota(s.root.begin(), s.root.end(), Index{0});
    inspect_phases(s);
    inspect_exchanges(s);
    inspect_registrations(s, zero_cost);
    return s;
}

void check_rows(const Structure& s, std::span<const Submission> rows) {
    const auto& graph = *s.g;
    const auto n = graph.phases.size();
    struct Seen {
        Index submitted, waited;
    };
    const Index absent = rows.size();
    std::vector<Seen> seen(n, {absent, absent});
    std::vector<bool> started(graph.ranks.size());
    for (Index i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        const auto p = row.phase;
        if (p >= n) throw Invalid(graph, "submissions", i, "invalid phase " + to_string(p));
        const auto rank = graph.phases[p].rank;
        if (seen[p].submitted != absent)
            throw Invalid(graph, "submissions", i, join_text({"duplicate phase ", to_string(p), " on rank ",
                to_string(rank), " conflicts with submission ", to_string(seen[p].submitted)}));
        if (!started[rank] && s.reg[rank] && (s.reg[rank] != p || !row.waits.empty()))
            throw Invalid(graph, "submissions", i, "registration must be first without waits on rank " +
                to_string(rank));
        for (const auto parent : row.waits) {
            if (parent >= n || parent == p || seen[parent].waited == i)
                throw Invalid(graph, "submissions", i, join_text({"invalid wait ", to_string(parent),
                    " for phase ", to_string(p)}));
            seen[parent].waited = i;
        }
        seen[p].submitted = i;
        started[rank] = true;
    }
    for (Index p = 0; p < n; ++p)
        if (seen[p].submitted == absent) throw Invalid(graph, "missing", p, "phase not submitted");
}

}  // namespace costmodel::planning
