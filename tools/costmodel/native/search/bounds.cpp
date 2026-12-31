#include "search/placement.hpp"

namespace costmodel::search {

void Adjacency::prepare() {
    vector<vector<size_t>> in(out.size());
    for (size_t u = 0; u < out.size(); ++u) {
        auto& row = out[u];
        std::ranges::sort(row);
        row.erase(std::unique(row.begin(), row.end()), row.end());
        for (auto v : row) in.at(v).push_back(u);
    }
    either.resize(out.size());
    both.resize(out.size());
    for (size_t u = 0; u < out.size(); ++u) {
        std::ranges::set_union(out[u], in[u], std::back_inserter(either[u]));
        std::ranges::set_intersection(out[u], in[u], std::back_inserter(both[u]));
    }
}

namespace {

bool fits(State& s, string_view reason, const vector<size_t>& sizes, const vector<size_t>& rooms) {
    std::map<size_t, size_t, std::greater<>> counts;
    for (auto n : sizes) ++counts[n];
    size_t need = 0;
    for (auto [threshold, count] : counts) {
        need += count;
        size_t have = 0;
        for (auto n : rooms) have += n / threshold;
        if (need > have) return s.note(reason, " size ", threshold, " needs ", need, " groups, have ", have);
    }
    return true;
}

bool domain_bound(State& s, const Bits& devices) {
    std::map<string_view, size_t> capacity;
    for (auto d = devices.next(); d != none; d = devices.next(d + 1))
        if (auto name = s.p.domain(d)) ++capacity[*name];
    vector<size_t> left(s.at.size());
    for (size_t r = 0; r < s.at.size(); ++r) {
        auto g = s.p.group[r];
        if (s.at[r] == none && s.p.size[g] > 1) ++left[g];
    }
    vector<size_t> sizes, rooms;
    for (size_t g = 0; g < left.size(); ++g) {
        if (!left[g]) continue;
        if (s.bound[g]) {
            auto& available = capacity[*s.bound[g]];
            if (available < left[g])
                return s.note("domain ", *s.bound[g], " needs ", left[g], " devices, have ", available);
            available -= left[g];
        } else {
            sizes.push_back(left[g]);
        }
    }
    for (auto& [_, n] : capacity) rooms.push_back(n);
    return fits(s, "domain", sizes, rooms);
}

using Neighbors = vector<vector<size_t>>;

vector<size_t> components(const Neighbors& graph, Bits left, auto keep) {
    vector<size_t> sizes, queue;
    for (auto r = left.next(); r != none; r = left.next(r + 1)) {
        queue.clear();
        left.reset(r);
        queue.push_back(r);
        for (size_t i = 0; i < queue.size(); ++i) {
            auto u = queue[i];
            for (auto v : graph[u]) {
                if (!left.test(v) || !keep(u, v)) continue;
                left.reset(v);
                queue.push_back(v);
            }
        }
        sizes.push_back(queue.size());
    }
    return sizes;
}

// A matching consumes both colors in a bipartite component. In a component
// with an odd cycle, each pair still needs a vertex outside any independent set.
size_t pair_capacity(const Neighbors& graph, const Bits& usable, auto keep) {
    struct Component {
        size_t side[2]{};
        bool bipartite = true;
        size_t independent = 0;
    };
    vector<Component> parts;
    vector<size_t> id(graph.size(), none), queue;
    vector<unsigned char> color(graph.size()), blocked(graph.size());
    vector<size_t> degree(graph.size());
    for (auto r = usable.next(); r != none; r = usable.next(r + 1)) {
        if (id[r] != none) continue;
        queue.clear();
        queue.push_back(r);
        id[r] = parts.size();
        auto& part = parts.emplace_back();
        for (size_t i = 0; i < queue.size(); ++i) {
            auto d = queue[i];
            ++part.side[color[d]];
            for (auto e : graph[d]) {
                if (!usable.test(e) || !keep(d, e)) continue;
                ++degree[d];
                if (id[e] == none) {
                    id[e] = id[d];
                    color[e] = 1 - color[d];
                    queue.push_back(e);
                } else if (color[e] == color[d]) {
                    part.bipartite = false;
                }
            }
        }
    }
    // Interleaving components by degree preserves the per-component order.
    vector<vector<size_t>> buckets(graph.size());
    for (auto d = usable.next(); d != none; d = usable.next(d + 1))
        if (!parts[id[d]].bipartite) buckets[degree[d]].push_back(d);
    for (auto& bucket : buckets) {
        for (auto d : bucket) {
            if (blocked[d]) continue;
            ++parts[id[d]].independent;
            for (auto e : graph[d])
                if (usable.test(e) && keep(d, e)) blocked[e] = true;
        }
    }
    size_t possible = 0;
    for (auto& part : parts) {
        size_t n = part.side[0] + part.side[1];
        possible += part.bipartite ? std::min(part.side[0], part.side[1])
                                   : std::min(n / 2, n - part.independent);
    }
    return possible;
}

bool connectivity(State& s, const Bits& ranks, const Bits& devices, bool local, bool check_edges) {
    auto& p = s.p;
    auto& link = p.cards.links;
    auto same_group = [&](size_t u, size_t v) { return !local || p.group[u] == p.group[v]; };
    auto same_domain = [&](size_t d, size_t e) {
        return !local || (p.domain(d).has_value() && p.domain(d) == p.domain(e));
    };
    if (check_edges) {
        for (auto mode : {&Adjacency::either, &Adjacency::both}) {
            auto sizes = components(p.need.*mode, ranks, same_group);
            auto rooms = components(link.*mode, devices, same_domain);
            if (!fits(s, local ? "domain connectivity" : "link connectivity", sizes, rooms)) return false;
        }
    }
    Bits left = ranks;
    size_t required = 0;
    for (auto u = left.next(); u != none; u = left.next(u + 1)) {
        left.reset(u);
        for (auto v : p.need.both[u]) {
            if (!left.test(v) || !same_group(u, v)) continue;
            left.reset(v);
            ++required;
            break;
        }
    }
    if (!required) return true;
    size_t possible = pair_capacity(link.both, devices, same_domain);
    return required <= possible ||
           s.note(local ? "domain" : "link", " needs ", required, " bidirectional pairs, have ", possible);
}

// This matching only proves coverage. The search still chooses its own first
// placement in minimum-domain, rank and device order.
bool cover(State& s, const Node& node) {
    auto& cards = s.p.cards;
    for (auto& group : node.groups)
        if (group.ranks.size() > group.allowed->count())
            return s.note("rank ", group.ranks.front(), " needs ", group.ranks.size(),
                          " distinct devices, have ", group.allowed->count());
    if (node.unplaced.count() != s.at.size() || node.groups.size() == 1) return true;
    vector<size_t> owner(cards.order.size(), none), paired(s.at.size(), none), queue;
    vector<size_t> parent(owner.size());
    for (size_t root = 0; root < s.at.size(); ++root) {
        if (s.mask[root]->count() == s.free.count()) continue;
        std::ranges::fill(parent, none);
        queue.clear();
        queue.push_back(root);
        size_t end = none;
        for (size_t i = 0; i < queue.size() && end == none; ++i) {
            size_t r = queue[i];
            const auto& row = *s.mask[r];
            for (auto d = row.next(); d != none; d = row.next(d + 1)) {
                if (parent[d] != none) continue;
                parent[d] = r;
                if (owner[d] == none) {
                    end = d;
                    break;
                }
                queue.push_back(owner[d]);
            }
        }
        if (end == none) {
            if (s.conflict.empty()) {
                std::ostringstream message;
                message << "no distinct devices for rank " << root << " among";
                for (auto d : cards.order)
                    if (parent[d] != none) message << ' ' << cards[d].device_id;
                s.note(message.str());
            }
            return false;
        }
        ++s.augmentations;
        while (end != none) {
            size_t u = parent[end];
            owner[end] = u;
            end = std::exchange(paired[u], end);
        }
    }
    return true;
}

} // namespace

bool State::bounds(const Node& node, bool check_edges) {
    Bits available(p.cards.order.size());
    for (auto& group : node.groups) available.combine(*group.allowed, false);
    if (available.count() < node.unplaced.count())
        return note("need ", node.unplaced.count(), " eligible devices, have ", available.count());
    auto order = p.cards.order.begin();
    for (auto r : p.heaviest) {
        if (at[r] != none) continue;
        while (!available.test(*order)) ++order;
        auto& card = p.cards[*order++];
        if (p.lower[r] > card.available_bytes)
            return note("rank ", r, " needs ", p.lower[r], " bytes, remaining capacity ", card.available_bytes);
    }
    if (p.local && !domain_bound(*this, available)) return false;
    if (!p.q.messages.empty()) {
        if (!connectivity(*this, node.unplaced, available, false, check_edges)) return false;
        if (p.local && !connectivity(*this, node.unplaced, available, true, check_edges)) return false;
    }
    return cover(*this, node);
}

} // namespace costmodel::search
