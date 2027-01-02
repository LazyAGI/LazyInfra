#pragma once

#include <algorithm>
#include <functional>
#include <optional>
#include <queue>
#include <span>

#include "common/types.hpp"

namespace costmodel::planning {

enum class Source { hard, wait, fifo };
struct Edge {
    Index from, to;
    Source source = Source::hard;
};

struct Walk {
    std::vector<Index> sequence;
    std::vector<Edge> cycle;
};

// root[p] is the smallest phase in p's rendezvous, or p for a local phase.
// Keep the original edges, including parallel edges between two rendezvous.
inline Walk order(std::span<const Index> root, std::span<const Edge> arcs, bool join, bool stable) {
    const auto unit = [&](Index p) { return join ? root[p] : p; };
    const auto n = root.size();
    std::vector<std::vector<size_t>> out(n);
    std::vector<size_t> degree(n);
    for (size_t i = 0; i < arcs.size(); ++i) {
        out[unit(arcs[i].from)].push_back(i);
        ++degree[unit(arcs[i].to)];
    }

    std::vector<Index> sorted;
    sorted.reserve(n);
    std::priority_queue<Index, std::vector<Index>, std::greater<>> heap;
    auto ready = [&](Index u) {
        if (stable) heap.push(u);
        else sorted.push_back(u);
    };
    size_t units = 0;
    for (Index i = 0; i < n; ++i) {
        if (unit(i) != i) continue;
        ++units;
        if (!degree[i]) ready(i);
    }
    // The output prefix also serves as the FIFO when stability isn't needed.
    for (size_t i = 0; i < sorted.size() || !heap.empty(); ++i) {
        if (stable) {
            sorted.push_back(heap.top());
            heap.pop();
        }
        for (auto j : out[sorted[i]]) {
            auto v = unit(arcs[j].to);
            if (!--degree[v]) ready(v);
        }
    }
    if (sorted.size() == units) return {std::move(sorted), {}};

    // Every residual unit has an incoming edge from another residual unit.
    std::vector<std::optional<size_t>> incoming(n), first(n);
    for (size_t i = 0; i < arcs.size(); ++i) {
        auto v = unit(arcs[i].to);
        if (!incoming[v] && degree[unit(arcs[i].from)]) incoming[v] = i;
    }
    Index v = 0;
    while (!degree[v]) ++v;
    std::vector<Edge> cycle;
    while (!first[v]) {
        first[v] = cycle.size();
        cycle.push_back(arcs[incoming[v].value()]);
        v = unit(cycle.back().from);
    }
    cycle.erase(cycle.begin(), cycle.begin() + *first[v]);
    std::reverse(cycle.begin(), cycle.end());
    return {{}, std::move(cycle)};
}

} // namespace costmodel::planning
