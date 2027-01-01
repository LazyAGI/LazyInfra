#include "rank/builder.hpp"

#include "planning/topology.hpp"

#include <numeric>

namespace costmodel::rank {

void Builder::define(Index value, Index phase) {
    auto& v = values.at(value);
    CM_CHECK(!v.initial && v.producer == absent, "multiple producers for value ", value);
    v.producer = phase;
}

void Builder::edge(Index from, Index to) {
    CM_CHECK(from != to && from < q.phases.size(), "invalid phase edge ", from, " -> ", to);
    q.phases.at(to).predecessors.push_back(from);
}

void Builder::occupy(Index phase, Index value, bool write) {
    auto& v = values.at(value);
    auto& p = q.phases.at(phase);
    (write ? p.writes : p.reads).push_back({value, v.block, v.version, 0, 0});
    referenced.at(v.block) = true;
}

void Builder::transfer(Index phase, Index value, const Port& port, bool write) {
    auto& v = values.at(value);
    auto& p = q.phases.at(phase);
    auto& records = write ? p.writes : p.reads;
    auto& allocation = q.allocations.at(v.block);
    CM_CHECK(allocation.rank == p.rank && port.count, "invalid access at phase ", phase);
    vector<Span> spans, charges;
    if (v.slice) {
        spans = v.slice->physical(port.domain);
        if (port.indirect) charges = v.slice->physical(port.charges);
    }
    const auto& domain = v.slice ? spans : port.domain;
    for (auto s : domain) {
        CM_CHECK(s.lo < s.hi && s.hi <= Bit(allocation.bytes) * 8, "invalid bit range at phase ", phase);
        touches[v.block].push_back({s, phase, v.version, write ? Use::write : Use::read});
    }
    const auto& billed = port.indirect ? (v.slice ? charges : port.charges) : domain;
    for (Index i = 0; i < port.count; ++i) {
        for (auto s : billed) {
            Bytes offset = Bytes(s.lo / 8), end = Bytes((s.hi + 7) / 8);
            CM_CHECK(end > offset && end <= allocation.bytes, "invalid byte range at phase ", phase);
            records.push_back({value, v.block, v.version, offset, end - offset});
            referenced[v.block] = true;
        }
    }
    if (billed.empty()) occupy(phase, value, write);
}

void Builder::whole(Index phase, Index value, Bytes bytes, bool write) {
    if (!write) dependencies.emplace_back(value, phase);
    const auto& source = values.at(value);
    Port p;
    if (source.view) {
        CM_CHECK(!write && source.view->bytes == bytes, "invalid gradient view");
        p.domain = full_spans(*source.view, source.shift, false);
    } else if (bytes) p.domain.push_back({0, Bit(bytes) * 8});
    transfer(phase, value, p, write);
}

void Builder::resolve_accesses() {
    for (const auto& [value, consumer] : dependencies) {
        const auto& v = values.at(value);
        CM_CHECK(v.initial || v.producer != absent, "unresolved value ", value,
                 " consumed at ", q.identities.at(consumer));
        if (auto it = segments.find(value); it != segments.end()) {
            // Scan can recover intersecting physical writers. Alias publications
            // have no writes of their own, so even a data read needs all of them.
            if (!v.view && std::ranges::any_of(q.phases.at(consumer).reads, [&](const Access& a) {
                    return a.value == value && a.bytes;
                })) continue;
            for (Index writer : it->second) edge(writer, consumer);
        }
        if (v.producer != absent) edge(v.producer, consumer);
    }
    // Number all symbolic references by the independent expansion order,
    // including forward references to another replica's later microbatch.
    vector<Index> sequence(order.size()), positions(order.size());
    std::iota(sequence.begin(), sequence.end(), Index{0});
    std::sort(sequence.begin(), sequence.end(), [&](Index a, Index b) {
        return std::tie(order[a], q.phases[a].rank, a) < std::tie(order[b], q.phases[b].rank, b);
    });
    for (Index i = 0; i < sequence.size(); ++i) positions[sequence[i]] = i;
    for (auto& group : q.adjustments) {
        CM_CHECK(group.estimate + group.delta == group.expected, "incorrect adjusted total on ", group.group);
        for (auto& member : group.members) {
            CM_CHECK(member.phase != absent, "missing adjustment member on ", group.group);
            member.phase = positions.at(member.phase);
        }
    }
    vector<Index> blocks(q.allocations.size(), absent), ids(values.size(), absent);
    Index next_value = 0;
    vector<StageNeed> phases;
    vector<string> names, rules;
    vector<Allocation> allocations;
    vector<vector<Touch>> uses;
    vector<Message> messages;
    phases.reserve(sequence.size());
    names.reserve(sequence.size());
    allocations.reserve(blocks.size());
    uses.reserve(blocks.size());
    std::unordered_set<string> unique;
    for (auto old : sequence) {
        auto& phase = q.phases[old];
        auto& name = q.identities[phase.instance];
        CM_CHECK(unique.insert(field(std::to_string(phase.rank)) + name).second,
                 "duplicate phase ", name, " on rank ", phase.rank);
        phase.instance = phases.size();
        for (auto& p : phase.predecessors) p = positions.at(p);
        for (auto* list : {&phase.reads, &phase.writes}) {
            for (auto& a : *list) {
                auto& slot = blocks.at(a.allocation);
                if (slot == absent) {
                    slot = allocations.size();
                    allocations.push_back(q.allocations.at(a.allocation));
                    auto& log = uses.emplace_back(std::move(touches[a.allocation]));
                    for (auto& touch : log)
                        if (touch.phase != absent) touch.phase = positions.at(touch.phase);
                }
                a.allocation = slot;
                auto& value = ids.at(a.value);
                if (value == absent) value = next_value++;
                a.value = value;
            }
        }
        if (phase.message) {
            auto message = q.messages.at(*phase.message);
            CM_CHECK(message.phase == old && message.source == phase.rank, "incorrect message owner");
            message.phase = phase.instance;
            phase.message = messages.size();
            messages.push_back(message);
        }
        phases.push_back(std::move(phase));
        names.push_back(std::move(name));
        rules.push_back(std::move(q.rules[old]));
    }
    for (auto& exchange : q.exchanges)
        for (auto& p : exchange.endpoints) p = positions.at(p);
    std::ranges::sort(q.exchanges, {}, [](const Exchange& e) { return e.endpoints.front(); });
    q.phases = std::move(phases);
    q.identities = std::move(names);
    q.rules = std::move(rules);
    q.allocations = std::move(allocations);
    q.messages = std::move(messages);
    touches = std::move(uses);
}

namespace {

bool writes(const Touch& x) { return x.mode == Use::write || x.mode == Use::initial; }

// Disjoint intervals of the most recent writer. Each replacement can split
// two existing intervals, regardless of how many intermediate readers exist.
class Writers {
    struct Entry { Bit end; const Touch* writer; };
    std::map<Bit, Entry> entries;

    auto first(Bit lo) {
        auto it = entries.lower_bound(lo);
        if (it != entries.begin() && std::prev(it)->second.end > lo) --it;
        return it;
    }

  public:
    bool visit(const Span& range, auto overlap) {
        Bit covered = range.lo;
        for (auto it = first(range.lo); it != entries.end() && it->first < range.hi; ++it) {
            overlap(*it->second.writer);
            if (it->first <= covered) covered = it->second.end;
        }
        return covered >= range.hi;
    }

    void assign(const Touch& x) {
        auto [lo, hi] = x.range;
        auto it = first(lo);
        while (it != entries.end() && it->first < hi) {
            auto [start, old] = *it;
            it = entries.erase(it);
            if (start < lo) entries.emplace(start, Entry{lo, old.writer});
            if (old.end > hi) entries.emplace(hi, old);
        }
        entries.emplace(lo, Entry{hi, &x});
    }
};

void scan(Builder& builder, const vector<Touch>& log, bool logical) {
    Writers last;
    for (auto& x : log) {
        bool defined = last.visit(x.range, [&](const Touch& w) {
            CM_CHECK(!logical || !writes(x) || w.version < x.version,
                     "overlapping writes, phases ", w.phase, " and ", x.phase);
            if (w.phase != absent && w.phase != x.phase && x.mode != Use::pin)
                builder.edge(w.phase, x.phase);
        });
        CM_CHECK(!logical || writes(x) || defined, "undefined bits at phase ", x.phase);
        if (writes(x)) last.assign(x);
    }
    Writers next;
    for (auto it = log.rbegin(); it != log.rend(); ++it) {
        if (writes(*it)) {
            next.assign(*it);
            continue;
        }
        next.visit(it->range, [&](const Touch& w) {
            CM_REQUIRE(CandidateRejected, it->mode != Use::pin, "overwritten export at phase ", w.phase);
            if (it->phase != w.phase) builder.edge(it->phase, w.phase);
        });
    }
}

vector<Index> topology(RankRequirements& q) {
    vector<Index> roots(q.phases.size());
    std::iota(roots.begin(), roots.end(), Index{0});
    vector<Index> seen(q.ranks.size(), absent);
    vector<bool> assigned(roots.size());
    for (auto& row : q.exchanges) {
        CM_CHECK(!row.endpoints.empty() && (row.kind != "SendRecv" || row.endpoints.size() == 2),
                 "incomplete exchange ", row.communicator);
        auto root = *std::ranges::min_element(row.endpoints);
        for (auto p : row.endpoints) {
            auto r = q.phases.at(p).rank;
            CM_CHECK(seen.at(r) != root && !assigned.at(p), "duplicate endpoint ", p);
            seen[r] = root;
            assigned[p] = true;
            roots[p] = root;
        }
    }
    vector<planning::Edge> arcs;
    for (Index i = 0; i < q.phases.size(); ++i) {
        auto& pred = q.phases[i].predecessors;
        std::sort(pred.begin(), pred.end());
        pred.erase(std::unique(pred.begin(), pred.end()), pred.end());
        for (auto p : pred) arcs.push_back({p, i});
    }
    CM_REQUIRE(CandidateRejected, planning::order(roots, arcs, false, false).cycle.empty(),
               "cyclic storage or data dependencies");
    auto order = planning::order(roots, arcs, true, true);
    CM_REQUIRE(CandidateRejected, order.cycle.empty(), "cyclic rendezvous at ", order.cycle.front().from);
    vector<Index> position(roots.size());
    for (Index i = 0; i < order.sequence.size(); ++i) position[order.sequence[i]] = i;
    for (auto& p : roots) p = position[p];
    return roots;
}

} // namespace

void Builder::link_and_check() {
    vector<Index> packed;
    for (Index i = 0; i < touches.size(); ++i) {
        auto& log = touches[i];
        std::ranges::sort(log, {}, [](const Touch& t) { return std::tie(t.version, t.mode, t.phase); });
        scan(*this, log, true);
        if (std::ranges::any_of(log, [](auto& t) { return t.range.lo % 8 || t.range.hi % 8; }))
            packed.push_back(i);
    }
    auto position = topology(q);
    for (auto i : packed) {
        auto& log = touches[i];
        std::erase_if(log, [](const Touch& t) { return t.phase == absent; });
        for (auto& t : log) t.range = {t.range.lo / 8, (t.range.hi + 7) / 8};
        std::ranges::sort(log, {}, [&](const Touch& t) {
            return std::tuple(position[t.phase], t.phase, writes(t));
        });
        scan(*this, log, false);
    }
    if (!packed.empty()) topology(q);
}

} // namespace costmodel::rank
