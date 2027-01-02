#include "search/placement.hpp"
#include "rank/builder.hpp"

#include <numeric>

namespace costmodel::search {
namespace {

struct Filter {
    Big lower, slots;
    vector<string> ops;
    bool labeled;

    Filter(const RankNeed& x, bool labeled) : lower(x.W + x.U + x.B), slots(x.slots), labeled(labeled) {
        for (auto& [name, amount] : x.compute)
            if (amount > 0) ops.push_back(name);
    }
    bool operator<(const Filter& b) const {
        return std::tie(lower, slots, ops, labeled) < std::tie(b.lower, b.slots, b.ops, b.labeled);
    }
    bool universal(const Devices& cards) const {
        return lower <= cards.min_bytes && slots <= cards.min_slots && (!labeled || cards.labeled) &&
               std::ranges::all_of(ops, [&](auto& name) { return cards.common.contains(name); });
    }
    string_view conflict(const Device& d) const {
        if (lower > d.available_bytes) return "capacity";
        if (slots > d.sm_count) return "SM slots";
        for (auto& name : ops)
            if (!d.ops_per_ns.contains(name)) return name;
        if (labeled && !d.nvlink_domain) return "unknown nvlink_domain";
        return {};
    }
    [[noreturn]] void reject(size_t r, const Device& d) const {
        CM_THROW(CandidateRejected, "rank ", r, " device ", d.device_id, " incompatible ", conflict(d),
                 ", required bytes ", lower, ", available ", d.available_bytes,
                 ", required slots ", slots, ", available ", d.sm_count);
    }
};

string missing(const RankRequirements& q, const Message& m, const string& src, const string& dst) {
    std::ostringstream message;
    message << "missing directed link " << m.source << "->" << m.destination
            << " (" << src << "->" << dst << ") phase " << m.phase;
    for (size_t i = 0; i < q.exchanges.size(); ++i) {
        const auto& e = q.exchanges[i];
        if (std::ranges::find(e.endpoints, m.phase) == e.endpoints.end()) continue;
        message << " exchange " << i << " group " << e.communicator << " " << e.kind;
        break;
    }
    if (m.phase < q.phases.size()) message << " " << q.identities.at(q.phases[m.phase].instance);
    return message.str();
}

} // namespace

vector<size_t> check_devices(const HardwareIndex& h, size_t world, const vector<string>& ids) {
    if (ids.empty()) return {};
    CM_REQUIRE(CandidateRejected, ids.size() == world, "expected ", world, " devices, got ", ids.size());
    vector<size_t> fixed;
    std::unordered_set<size_t> seen;
    for (auto& id : ids) {
        auto it = h.by_id.find(id);
        CM_REQUIRE(CandidateRejected, it != h.by_id.end() && seen.insert(it->second).second,
                   "rank ", fixed.size(), " unknown or duplicate device ", id);
        fixed.push_back(it->second);
    }
    return fixed;
}

void check_fixed(const HardwareIndex& h, const RankRequirements& q, std::span<const size_t> fixed) {
    auto& devices = h.model->devices;
    for (size_t r = 0; r < fixed.size(); ++r) {
        auto& card = devices.at(fixed[r]);
        Filter filter(q.ranks.at(r), false);
        if (!filter.conflict(card).empty()) filter.reject(r, card);
    }
    for (auto& m : q.messages) {
        const auto& src = devices[fixed[m.source]].device_id;
        const auto& dst = devices[fixed[m.destination]].device_id;
        if (!h.links.contains({src, dst})) throw CandidateRejected(missing(q, m, src, dst));
    }
}

void Devices::prepare(bool with_links) {
    std::call_once(ordered, [&] {
        const auto& devices = hardware.model->devices;
        order.resize(devices.size());
        std::iota(order.begin(), order.end(), 0);
        std::ranges::sort(order, [&](size_t a, size_t b) {
            const auto& x = devices[a];
            const auto& y = devices[b];
            if (x.available_bytes != y.available_bytes) return x.available_bytes > y.available_bytes;
            return x.device_id < y.device_id;
        });
        min_bytes = devices[order.back()].available_bytes;
        min_slots = devices.front().sm_count;
        for (auto& [op, _] : devices.front().ops_per_ns) common.insert(op);
        for (auto& d : devices) {
            labeled &= d.nvlink_domain.has_value();
            min_slots = std::min(min_slots, d.sm_count);
            std::erase_if(common, [&](auto& name) { return !d.ops_per_ns.contains(name); });
        }
    });
    if (!with_links) return;
    std::call_once(connected, [&] {
        Adjacency graph(order.size());
        for (auto& [edge, _] : hardware.links) {
            auto& [a, b] = edge;
            if (a != b) graph.out[hardware.by_id.at(a)].push_back(hardware.by_id.at(b));
        }
        graph.prepare();
        links = std::move(graph);
    });
}

vector<size_t> domains(const Mesh& m, const vector<string>& axes, size_t world) {
    vector<size_t> parent(world);
    std::iota(parent.begin(), parent.end(), 0);
    if (axes.empty()) return parent;
    rank::Layout layout(m);
    auto root = [&](size_t r) {
        while (r != parent[r]) {
            parent[r] = parent[parent[r]];
            r = parent[r];
        }
        return r;
    };
    for (auto& name : axes) {
        if (m.degree(name) == 1) continue;
        for (size_t r = 0; r < world; ++r) {
            auto a = root(r);
            auto b = root(layout.group(name, r).front());
            parent[std::max(a, b)] = std::min(a, b);
        }
    }
    for (size_t r = 0; r < world; ++r) parent[r] = root(r);
    return parent;
}

Problem::Problem(Devices& devices, const Mesh& m, const vector<string>& axes, const RankRequirements& q)
    : cards(devices), q(q), need(q.ranks.size()), group(domains(m, axes, q.ranks.size())),
      size(group.size()) {
    devices.prepare(!q.messages.empty());
    for (auto& message : q.messages) need.out.at(message.source).push_back(message.destination);
    need.prepare();
    for (auto g : group) local |= ++size[g] > 1;
}

State::State(const Problem& p, bool cache)
    : p(p), free(p.cards.order.size(), true), at(p.group.size(), none), bound(at.size()), caching(cache) {
    std::map<Filter, Mask> rows;
    std::unordered_set<Mask, Hash, Equal> unique;
    auto all = std::make_shared<Bits>(free);
    for (size_t r = 0; r < at.size(); ++r) {
        auto [it, fresh] = rows.try_emplace(Filter(p.q.ranks[r], p.size[p.group[r]] > 1));
        auto& [filter, bits] = *it;
        if (fresh) {
            if (filter.universal(p.cards)) {
                bits = all;
            } else {
                bits = std::make_shared<Bits>(p.cards.order.size());
                for (auto d : p.cards.order)
                    if (filter.conflict(p.cards[d]).empty()) bits->set(d);
                if (!bits->count()) filter.reject(r, p.cards[p.cards.order.front()]);
                bits = *unique.insert(bits).first;
            }
        }
        mask.push_back(bits);
    }
}

bool State::collect(Node& node, size_t last) {
    // Intersect once per distinct backing row. Materialized sets can coalesce
    // again after devices have been occupied.
    std::unordered_map<const Bits*, size_t> by_row;
    std::unordered_map<Mask, size_t, Hash, Equal> by_value;
    for (size_t r = 0; r < at.size(); ++r) {
        if (at[r] != none) continue;
        node.unplaced.set(r);
        auto [row, fresh] = by_row.try_emplace(mask[r].get());
        if (fresh) {
            Mask allowed = mask[r];
            if (free.count() != p.cards.order.size()) {
                allowed = std::make_shared<Bits>(*allowed);
                allowed->combine(free, true);
            }
            if (!allowed->count()) {
                CM_CHECK(last != none, "empty initial mask at rank ", r);
                return note("rank ", r, " lost its last device ", p.cards[at[last]].device_id,
                            " to rank ", last);
            }
            auto [it, added] = by_value.try_emplace(allowed, node.groups.size());
            if (added) node.groups.push_back({std::move(allowed), {}});
            row->second = it->second;
        }
        node.groups[row->second].ranks.push_back(r);
        auto g = p.group[r];
        if (p.size[g] > 1 && !bound[g]) node.independent = false;
        if (node.independent)
            for (auto u : p.need.out[r])
                if (at[u] == none) node.independent = false;
    }
    return true;
}

std::optional<bool> State::nested(Node& node) {
    vector<const Group*> order;
    for (auto& g : node.groups) order.push_back(&g);
    std::ranges::sort(order, {}, [](const Group* g) {
        return std::pair{g->allowed->count(), g->ranks.front()};
    });
    for (size_t i = 1; i < order.size(); ++i)
        if (!order[i - 1]->allowed->subset(*order[i]->allowed)) return std::nullopt;
    size_t used = 0;
    for (auto* g : order) {
        used += g->ranks.size();
        if (used > g->allowed->count())
            return note("rank ", g->ranks.front(), " needs ", used,
                        " eligible devices, have ", g->allowed->count());
    }
    // Each choice removes exactly one option from all subsequent rows.
    for (auto* g : order) {
        auto cursor = p.cards.order.begin();
        for (auto r : g->ranks) {
            while (!allowed(r, *cursor)) ++cursor;
            at[r] = *cursor;
            free.reset(*cursor++);
        }
    }
    return true;
}

bool State::paired(const Node& root) {
    if (root.groups.size() != 1) return false;
    for (size_t r = 0; r < at.size(); ++r) {
        if (p.need.either[r].size() != 1 || p.need.both[r].size() != 1) return false;
        auto peer = p.need.both[r].front();
        auto group = p.group[r];
        if (peer == r || (p.local && (p.size[group] != 2 || p.group[peer] != group))) return false;
    }
    const auto& eligible = *root.groups.front().allowed;
    const auto& links = p.cards.links.both;
    for (auto d = eligible.next(); d != none; d = eligible.next(d + 1)) {
        if (links[d].size() != 1) return false;
        auto other = links[d].front();
        if (!eligible.test(other) || (p.local && p.domain(d) != p.domain(other))) return false;
    }

    // Both graphs are disjoint pairs. The first unplaced rank wins every tie,
    // its peer has a single choice, then all remaining rows are equal again.
    auto cursor = p.cards.order.begin();
    for (size_t r = 0; r < at.size(); ++r) {
        if (at[r] != none) continue;
        while (!allowed(r, *cursor)) ++cursor;
        auto d = *cursor++;
        auto other = links[d].front();
        at[r] = d;
        at[p.need.both[r].front()] = other;
        free.reset(d);
        free.reset(other);
        if (p.local) bound[p.group[r]] = p.domain(d);
    }
    return true;
}

void State::bind(size_t r, size_t d) {
    auto g = p.group[r];
    bool constrain = p.size[g] > 1 && !bound[g];
    if (constrain) bound[g] = p.domain(d);
    at[r] = d;
    free.reset(d);
    ++trials;
    for (size_t u = 0; u < at.size(); ++u) {
        if (at[u] != none) continue;
        bool local = constrain && p.group[u] == g;
        bool outgoing = p.need.has(r, u), incoming = p.need.has(u, r);
        if (!local && !outgoing && !incoming) continue;
        size_t left = 0, last = none, source = none;
        for (auto e : p.cards.order) {
            if (!allowed(u, e)) continue;
            if (local && p.domain(e) != bound[g]) source = none;
            else if (outgoing && !p.cards.links.has(d, e)) source = r;
            else if (incoming && !p.cards.links.has(e, d)) source = u;
            else {
                ++left;
                continue;
            }
            if (mask[u].use_count() != 1) mask[u] = std::make_shared<Bits>(*mask[u]);
            trail.emplace_back(u, e);
            mask[u]->reset(e);
            last = e;
        }
        if (left || !conflict.empty()) continue;
        if (last == none) {
            note("rank ", u, " lost its last device ", p.cards[d].device_id, " to rank ", r);
        } else if (source == none) {
            note("rank ", u, " cannot join domain ", *bound[g], " of ", p.cards[d].device_id);
        } else {
            auto destination = source == r ? u : r;
            auto it = std::ranges::find_if(p.q.messages, [&](const Message& m) {
                return m.source == source && m.destination == destination;
            });
            auto& src = p.cards[source == r ? d : last];
            auto& dst = p.cards[source == r ? last : d];
            note(missing(p.q, *it, src.device_id, dst.device_id));
        }
    }
}

bool State::memo(bool save) {
    if (!caching || (!save && failed.empty())) return false;
    try {
        // Free-card numbers are canonical within this candidate. Include exactly
        // the remaining domain and directed adjacency relations of this subproblem.
        flow::Key key;
        vector<size_t> ids;
        for (auto d : p.cards.order)
            if (free.test(d)) ids.push_back(d);
        key.add(ids.size());
        key.add(at.size() - (p.cards.order.size() - ids.size()));
        bool labels = false, edges = false;
        for (size_t r = 0; r < at.size(); ++r) {
            if (at[r] != none) continue;
            key.add(r);
            auto g = p.group[r];
            if (p.size[g] > 1) {
                labels = true;
                key.add(bound[g].has_value());
                if (bound[g]) key.add(string(*bound[g]));
            }
            Index word = 0;
            for (size_t j = 0; j < ids.size(); ++j) {
                if (mask[r]->test(ids[j])) word |= Index(1) << (j % 64);
                if (j % 64 == 63 || j + 1 == ids.size()) key.add(std::exchange(word, 0));
            }
            for (auto v : p.need.out[r]) edges |= at[v] == none;
        }
        for (auto d : ids) {
            if (labels) {
                key.add(p.domain(d).has_value());
                if (auto label = p.domain(d)) key.add(string(*label));
            }
            if (edges) {
                for (size_t j = 0; j < ids.size(); ++j)
                    if (p.cards.links.has(d, ids[j])) key.add(j);
                key.add(ids.size());
            }
        }
        auto value = key.take();
        if (save) {
            failed.insert(std::move(value));
        } else if (failed.contains(value)) {
            ++hits;
            return true;
        } else {
            ++misses;
        }
    } catch (const HostLimit&) {
        failed.clear();
        caching = false;
    }
    return false;
}

bool State::solve() {
    struct Frame {
        size_t rank, cursor = 0, mark = 0;
        Domain prior{};
        bool retry = false;
    };
    vector<Frame> stack;
    bool check_edges = true;
    for (;;) {
        {
            Node node(at.size());
            if (collect(node, stack.empty() ? none : stack.back().rank)) {
                if (!node.unplaced.count()) return true;
                auto result = node.independent ? nested(node) : std::nullopt;
                if (result == true) return true;
                if (!result && bounds(node, check_edges) && !memo(false)) {
                    if (stack.empty() && paired(node)) return true;
                    auto& g = *std::ranges::min_element(node.groups, {}, [](const Group& g) {
                        return std::pair{g.allowed->count(), g.ranks.front()};
                    });
                    stack.push_back({g.ranks.front()});
                }
            }
        }
        while (true) {
            if (stack.empty()) return false;
            auto& frame = stack.back();
            auto r = frame.rank;
            auto g = p.group[r];
            if (at[r] != none) {
                while (trail.size() > frame.mark) {
                    auto [u, d] = trail.back();
                    trail.pop_back();
                    mask[u]->set(d);
                }
                bound[g] = frame.prior;
                free.set(at[r]);
                at[r] = none;
                frame.retry = true;
                ++undos;
            }
            auto& order = p.cards.order;
            while (frame.cursor < order.size() && !allowed(r, order[frame.cursor])) ++frame.cursor;
            if (frame.cursor == order.size()) {
                if (stack.size() > 1) memo(true);
                stack.pop_back();
                continue;
            }
            frame.mark = trail.size();
            frame.prior = bound[g];
            check_edges = frame.retry;
            bind(r, order[frame.cursor++]);
            break;
        }
    }
}

vector<string> place(Devices& cards, const Mesh& m, const vector<string>& axes, const RankRequirements& q,
                     bool cache, Prediction& report) {
    Problem problem(cards, m, axes, q);
    State state(problem, cache);
    bool success = state.solve();
    rank::increment(report.calls, "placement_trials", state.trials);
    rank::increment(report.calls, "placement_undos", state.undos);
    rank::increment(report.calls, "placement_augmentations", state.augmentations);
    rank::increment(report.cache_hits, "placement_failure", state.hits);
    rank::increment(report.cache_misses, "placement_failure", state.misses);
    if (!success) throw CandidateRejected(state.conflict);
    vector<string> ids;
    ids.reserve(state.at.size());
    Bits assigned(cards.order.size());
    for (size_t r = 0; r < state.at.size(); ++r) {
        auto d = state.at[r];
        auto g = problem.group[r];
        CM_CHECK(d != none && !assigned.test(d) && state.mask[r]->test(d), "invalid device at rank ", r);
        assigned.set(d);
        CM_CHECK(problem.size[g] == 1 ||
                 (state.bound[g] && state.bound[g] == problem.domain(d)), "invalid domain at rank ", r);
        ids.push_back(cards[d].device_id);
    }
    for (auto& m : q.messages)
        CM_CHECK(cards.links.has(state.at[m.source], state.at[m.destination]), "missing edge at phase ", m.phase);
    return ids;
}

} // namespace costmodel::search
