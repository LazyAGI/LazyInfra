#pragma once

// Physical-rank projection of Domain.initial for repeated, static device DAGs.
// Adjacency and resource descriptors belong to the template. Readiness, the
// critical path, memory pressure and stream tails belong to a physical row.
#include <algorithm>
#include <cstdint>
#include <queue>
#include <tuple>
#include <vector>
#include "common/host_budget.hpp"

namespace costmodel::planning::periodic {
using columns::Id;
using columns::add;
using columns::product;
using RowId = uint32_t;
using List = std::vector<RowId>;
constexpr RowId missing = UINT32_MAX;

inline void check(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

struct Instruction {
    RowId rank, peer;
    Id call;
    bool eager, gradient, collective;
    Id duration, released;
    std::vector<Id> durations;
    List choices, parents, global, children, broadcasts, starts, finishes;
};

struct Allocation {
    RowId rank, acquire;
    Id size;
    bool persistent;
    List release;
    std::vector<Id> sizes;

    Id bytes(RowId copy) const { return sizes.empty() ? size : sizes[copy]; }
};

struct Event {
    Id critical = 0;
    Id incoming = 0, footprint = 0, released = 0;
    RowId leader = missing, next = missing, waiting = 0, sync = 0;
    bool done = false;
};

struct Rank {
    Id live = 0, future = 0, largest = 0;
    std::vector<Id> available;
    Id total = 0, initial = 0, charged = 0, reserved = 0;
    std::vector<RowId> ready, retired;
    bool pressure = false;
};

class Scheduler {
    const RowId width, copies, count;
    const Id capacity;
    std::vector<Event> events;
    std::vector<Rank> ranks;
    List readers, pending;
    std::map<RowId, List> reuse;
    std::vector<Id> ends;
    bool defer = false;

    RowId rank(RowId i) const { return (i / count) * width + rows[i % count].rank; }
    Id duration(RowId i) const {
        const auto& r = rows[i % count];
        return r.durations.empty() ? r.duration : r.durations[i / count];
    }
    template<class F> void members(RowId head, F visit) const {
        for (auto id = head; id != missing; id = events[id].next) visit(id);
    }
    template<class F> void parents(RowId id, F visit) const {
        const auto& row = rows[id % count];
        const auto start = id - id % count;
        for (auto p : row.parents) visit(start + p);
        for (auto p : row.global)
            for (RowId j = 0; j < copies; ++j) visit(j * count + p);
    }

    void prepare() {
        for (RowId i = 0; i < events.size(); ++i) {
            if (events[i].leader == missing) events[i].leader = i;
            events[i].released = rows[i % count].released;
        }
        for (RowId i = 0; i < count; ++i) {
            auto& row = rows[i];
            for (auto p : row.parents) {
                check(p < i, "non-topological repeated dependency");
                rows[p].children.push_back(i);
            }
            for (auto p : row.global) {
                check(p < i, "non-topological repeated barrier");
                rows[p].broadcasts.push_back(i);
            }
            defer |= row.gradient;
            check(!row.choices.empty() && row.rank < width && row.peer < width, "invalid repeated stream choices");
        }
        // One reverse pass in row order, including all copies at a fence.
        for (RowId stop = count; stop > 0;) {
            RowId index = --stop;
            auto& row = rows[index];
            Id across = 0;
            for (RowId copy = 0; copy < copies; ++copy) {
                RowId i = copy * count + index;
                auto& event = events[i];
                event.critical = add(event.critical, duration(i));
                across = std::max(across, event.critical);
                for (auto p : row.parents) {
                    auto& parent = events[i - index + p];
                    parent.critical = std::max(parent.critical, event.critical);
                }
            }
            for (auto p : row.global)
                for (RowId j = 0; j < copies; ++j) {
                    auto& parent = events[j * count + p];
                    parent.critical = std::max(parent.critical, across);
                }
        }
        for (RowId i = 0; i < events.size(); ++i) {
            auto& head = events[events[i].leader];
            head.critical = std::max(head.critical, events[i].critical);
        }
    }

    void allocations() {
        readers.resize(product(buffers.size(), copies));
        for (RowId j = 0; j < buffers.size(); ++j) {
            auto& buf = buffers[j];
            check(buf.rank < width, "invalid repeated buffer owner");
            if (buf.acquire != missing) rows.at(buf.acquire).starts.push_back(j);
            for (auto end : buf.release) check(end < count, "invalid repeated release");
            if (!buf.persistent) {
                if (buf.release.empty() && buf.acquire != missing) buf.release.push_back(buf.acquire);
                for (auto end : buf.release) rows.at(end).finishes.push_back(j);
            }
            for (RowId copy = 0; copy < copies; ++copy) {
                auto& r = ranks.at(copy * width + buf.rank);
                auto n = buf.bytes(copy);
                auto offset = copy * count;
                if (buf.acquire == missing) r.initial = add(r.initial, n);
                else {
                    check(buf.size >= n && buf.size - n <= r.total, "invalid repeated allocation");
                    r.total -= buf.size - n;
                    if (buf.persistent) r.reserved = add(r.reserved, n);
                    else if (rows[buf.acquire].peer == buf.rank) {
                        auto& incoming = events[offset + buf.acquire].incoming;
                        incoming = add(incoming, n);
                    }
                }
                for (auto end : buf.release) {
                    auto& event = events.at(offset + end);
                    if (!buf.sizes.empty()) {
                        check(n <= buf.size && event.released >= buf.size - n, "invalid released bytes");
                        event.released -= buf.size - n;
                    }
                    if (!buf.persistent && rows[end].peer == buf.rank) {
                        event.footprint = add(event.footprint, n);
                        r.largest = std::max(r.largest, event.footprint);
                    }
                }
            }
        }
    }

    void acquire(RowId i, bool compact) {
        auto copy = i / count;
        for (auto j : rows[i % count].starts) {
            auto& buf = buffers[j];
            auto& r = ranks[copy * width + buf.rank];
            auto n = buf.bytes(copy);
            r.live = add(r.live, n);
            if (buf.persistent) r.future -= n;
            if (r.total <= capacity) continue;
            if (r.live > capacity) r.pressure = true;
            if (compact) {
                r.charged = add(r.charged, n);
                if (r.charged > capacity) {
                    auto& hint = reuse[i];
                    hint.insert(hint.end(), r.retired.begin(), r.retired.end());
                    r.retired.clear();
                    r.charged = r.live;
                }
            }
        }
    }
    void retire(RowId i, bool compact) {
        auto copy = i / count;
        for (auto j : rows[i % count].finishes) {
            auto& buf = buffers[j];
            if (--readers[copy * buffers.size() + j]) continue;
            auto& r = ranks[copy * width + buf.rank];
            auto n = buf.bytes(copy);
            check(n <= r.live, "release before allocation in scheduler");
            r.live -= n;
            if (compact && n && r.total > capacity)
                for (auto end : buf.release) r.retired.push_back(copy * count + end);
        }
    }


    RowId owner(RowId i) const { return (i / count) * width + rows[i % count].peer; }

    RowId syncs(RowId i, RowId lane) const {
        RowId waits = 0;
        parents(i, [&](RowId p) { waits += rank(i) != rank(p) || lanes[p] != lane; });
        return waits;
    }

    void place(RowId head, bool compact) {
        members(head, [&](RowId i) {
            auto& available = ranks[rank(i)].available;
            Id earliest = 0, release = 0;
            parents(i, [&](RowId p) { earliest = std::max(earliest, ends[p]); });
            if (compact && reuse.contains(i))
                for (auto p : reuse.at(i)) release = std::max(release, ends[p]);
            auto best = std::tuple{columns::NO_ID, columns::NO_ID, missing, missing};
            for (auto lane : rows[i % count].choices) {
                auto start = std::max(earliest, available.at(lane));
                auto delay = release > start ? release - start : 0;
                best = std::min(best, std::tuple{delay, start, syncs(i, lane), lane});
            }
            auto [delay, start, waits, lane] = best;
            available[lane] = ends[i] = add(start, duration(i));
            lanes[i] = lane;
            order.push_back(i);
        });
    }

    void place_deferred(const List& heads) {
        // Stable insertion of receive-side work immediately before its next
        // consumer. The collective itself still issues at the eager position.
        List deadline(events.size(), missing);
        for (auto i : heads) {
            auto& row = rows[i % count];
            if (!row.gradient || row.collective || events[i].next != missing) continue;
            parents(i, [&](RowId p) {
                if (rows[p % count].gradient) deadline[i] = heads.size();
            });
        }
        for (RowId stop = heads.size(); stop > 0;) {
            auto pos = --stop;
            auto head = heads[pos];
            auto due = deadline[head] == missing ? pos : deadline[head];
            members(head, [&](RowId i) {
                parents(i, [&](RowId p) {
                    if (deadline[p] != missing) deadline[p] = std::min(deadline[p], due);
                });
            });
        }
        List first(heads.size() + 1, missing), next(events.size(), missing);
        for (auto it = heads.rbegin(); it != heads.rend(); ++it) {
            auto& due = deadline[*it];
            if (due == missing) continue;
            auto& front = first[due];
            next[*it] = front;
            front = *it;
        }
        for (RowId pos = 0; pos <= heads.size(); ++pos) {
            for (auto i = first[pos]; i != missing; i = next[i]) place(i, false);
            if (pos < heads.size() && deadline[heads[pos]] == missing) place(heads[pos], false);
        }
    }

    void reset() {
        for (auto& r : ranks) {
            r.live = r.charged = r.initial;
            r.future = r.reserved;
            r.pressure = false;
            r.ready.clear();
            std::fill(r.available.begin(), r.available.end(), 0);
        }
        for (RowId copy = 0; copy < copies; ++copy)
            for (RowId j = 0; j < buffers.size(); ++j)
                readers[copy * buffers.size() + j] = buffers[j].release.size();
        std::fill(pending.begin(), pending.end(), copies);
        std::fill(ends.begin(), ends.end(), 0);
        for (RowId i = 0; i < events.size(); ++i) {
            auto& head = events[events[i].leader];
            head.done = false;
            auto& row = rows[i % count];
            head.waiting += row.global.size();
            for (auto p : row.parents)
                if (events[i - i % count + p].leader != events[i].leader) ++head.waiting;
        }
    }

    auto priority(RowId i) const {
        auto& event = events[i];
        auto& row = rows[i % count];
        return std::tuple{!(row.eager || row.gradient), ~event.critical, ~event.released,
                          event.sync, rank(i), row.call, i};
    }

    RowId relieve(RowId current) {
        auto& r = ranks[owner(current)];
        if (r.total <= capacity) return current;
        auto demand = add(add(r.live, r.future), add(events[current].incoming, r.largest));
        auto& ready = r.ready;
        auto choice = std::find(ready.begin(), ready.end(), current);
        if (demand > capacity) {
            auto less = [&](RowId a, RowId b) {
                auto delta = [&](RowId i) {
                    return static_cast<__int128>(events[i].incoming) - events[i].footprint;
                };
                return std::tuple{delta(a), priority(a)} < std::tuple{delta(b), priority(b)};
            };
            choice = std::min_element(ready.begin(), ready.end(), less);
        }
        check(choice != ready.end(), "missing ready instruction");
        current = *choice;
        *choice = ready.back();
        ready.pop_back();
        return current;
    }

    template<class Compare> void dispatch(Compare later, bool compact) {
        reset();
        List heads;
        order.clear();
        std::priority_queue<RowId, List, Compare> queue(later);
        auto admit = [&](RowId i) {
            auto& r = ranks[owner(i)];
            if (!compact) {
                auto& event = events[i];
                event.sync = missing;
                for (auto lane : rows[i % count].choices)
                    event.sync = std::min(event.sync, syncs(i, lane));
                if (r.total > capacity) r.ready.push_back(i);
            }
            queue.push(i);
        };
        for (RowId i = 0; i < events.size(); ++i)
            if (events[i].leader == i && !events[i].waiting) admit(i);
        auto signal = [&](RowId id) {
            auto head = events[id].leader;
            check(events[head].waiting > 0, "duplicate scheduler signal");
            if (!--events[head].waiting) admit(head);
        };
        while (!queue.empty()) {
            auto head = queue.top();
            if (events[head].done) {
                queue.pop();
                continue;
            }
            if (!compact) head = relieve(head);
            if (head == queue.top()) queue.pop();
            events[head].done = true;
            members(head, [&](RowId i) { acquire(i, compact); });
            members(head, [&](RowId i) { retire(i, compact); });
            // Domain.initial chooses lanes lazily unless it must see the
            // entire sequence first to defer reduction tails or compact it.
            if (defer || compact) heads.push_back(head);
            else place(head, false);
            members(head, [&](RowId i) {
                auto index = i % count;
                const auto& row = rows[index];
                for (auto child : row.children) {
                    auto id = i - index + child;
                    if (events[id].leader != head) signal(id);
                }
                if (!--pending[index])
                    for (auto child : row.broadcasts)
                        for (RowId k = 0; k < copies; ++k) signal(k * count + child);
            });
        }
        if (compact) {
            for (auto head : heads) place(head, true);
        } else if (defer) place_deferred(heads);
        check(order.size() == events.size(), "cyclic repeated schedule");
    }

    bool exceeded() const {
        return std::any_of(ranks.begin(), ranks.end(), [](auto& r) { return r.pressure; });
    }

    void compact() {
        // Match Domain._compact. A second order is usable only if every
        // device fits, otherwise keep the original schedule for reporting.
        List position(events.size());
        for (RowId j = 0; j < order.size(); ++j) position[order[j]] = j;
        using Key = std::pair<Id, RowId>;
        std::vector<Key> keys(events.size(), Key{columns::NO_ID, 0});
        for (auto& buf : buffers) {
            if (buf.persistent || buf.acquire == missing) continue;
            for (RowId copy = 0; copy < copies; ++copy) {
                if (!ranks[copy * width + buf.rank].pressure || !buf.bytes(copy)) continue;
                RowId base = copy * count;
                Key key{~buf.bytes(copy), position[base + buf.acquire]};
                for (auto end : buf.release) {
                    auto& target = keys[events[base + end].leader];
                    target = std::min(key, target);
                }
            }
        }
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            auto key = keys[events[*it].leader];
            if (key.first == columns::NO_ID) continue;
            parents(*it, [&](RowId p) {
                auto& target = keys[events[p].leader];
                target = std::min(key, target);
            });
        }
        auto original = std::move(order);
        auto assignment = lanes;
        dispatch([&](RowId a, RowId b) {
            return std::tie(keys[a], position[a]) > std::tie(keys[b], position[b]);
        }, true);
        if (exceeded()) {
            order = std::move(original);
            lanes = std::move(assignment);
        }
    }

public:
    std::vector<Instruction> rows;
    std::vector<Allocation> buffers;
    List order;
    std::vector<uint8_t> lanes;

    Scheduler(RowId width, RowId copies, RowId count, Id capacity, const std::vector<Id>& totals)
        : width(width), copies(copies), count(count), capacity(capacity),
          events(product(count, copies)), ranks(product(width, copies)),
          pending(count), ends(events.size()), rows(count), lanes(events.size()) {
        check(totals.size() == width, "invalid repeated allocation totals");
        for (RowId i = 0; i < ranks.size(); ++i) ranks[i].total = totals[i % width];
        order.reserve(events.size());
    }

    void joint(RowId period, const List& group) {
        check(period && copies % period == 0 && !group.empty(), "invalid scheduler group");
        for (RowId i : group) check(i < period * count, "invalid repeated member");
        for (RowId copy = 0; copy < copies; copy += period) {
            RowId previous = missing;
            for (RowId index : group) {
                auto i = copy * count + index;
                check(events[i].leader == missing, "duplicate repeated member");
                events[i].leader = copy * count + group.front();
                if (previous != missing) events[previous].next = i;
                previous = i;
            }
        }
    }

    void run() {
        auto streams = 0u;
        for (auto& row : rows)
            for (auto lane : row.choices) {
                check(lane <= UINT8_MAX, "invalid repeated lane");
                streams = std::max(streams, lane + 1);
            }
        for (auto& r : ranks) r.available.resize(streams);
        prepare();
        allocations();
        dispatch([&](RowId a, RowId b) { return priority(a) > priority(b); }, false);
        if (exceeded()) compact();
    }
};

}  // namespace costmodel::planning::periodic
