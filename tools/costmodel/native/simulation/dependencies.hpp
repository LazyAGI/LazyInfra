#pragma once

#include <memory_resource>
#include <unordered_map>

#include "simulation/clock.hpp"
#include "planning/sealed.hpp"
#include "common/storage.hpp"

namespace costmodel::sim {

using columns::require;

struct Port {
    Id id, signal;
    bool indexed = false;
};

struct Delivery {
    Id row, port, signal;
};

// The sealed inverse CSR also serves named ports. Registration counts every
// operand in original order, but stores subscribers only for runtime edges.
struct PortIndex {
    virtual void visit_consumers(Id signal) = 0;
    virtual bool before(Id a, Id b) const = 0;
};

struct DependencyStats {
    Id ports = 0, immediate = 0, candidates = 0, delivered = 0, duplicates = 0;
    Id fresh = 0, ignored = 0, retries = 0, ready = 0, retired = 0;
};

using columns::SignalMemory;

// retry() coalesces attempts without disturbing the first insertion. Resolve
// members in that order before sorting any admissible device requests.
class Dependencies {
    struct State {
        Id row = NO_ID, generation = 0, missing = 0, ready_ns = 0;
        Id next_free = NO_ID;
        bool submitted = false, ready = false, queued = false;
    };
    struct Subscriber {
        Token token;
        Id target_order, port;
    };
    Budget& budget_;
    const columns::Plan* plan_;
    PortIndex* index_ = nullptr;
    Id free_ = NO_ID;
    std::vector<State> states_;
    std::vector<Token> queue_, processing_;
    SignalMemory memory_{budget_};
    std::pmr::unsynchronized_pool_resource pool_{&memory_};
    std::pmr::unordered_map<Id, std::vector<Subscriber>> subscribers_{&pool_};
    std::pmr::unordered_map<Id, Id> extra_signals_{&pool_};

    State& state(Id row) {
        auto& entry = states_.at(rows.active[row]-1);
        require(entry.row == row, "inactive dependency consumer");
        return entry;
    }
    bool live(Token token) const {
        const auto& entry = states_[token.slot];
        return entry.row != NO_ID && entry.generation == token.generation;
    }
    Token activate(Id row) {
        require(!rows.active[row], "consumer already registered");
        Id index = free_;
        if (index == NO_ID) {
            index = states_.size();
            make_room(states_, budget_, "dependencies.active");
            states_.emplace_back();
        }
        auto& entry = states_[index];
        Id generation = add(entry.generation, 1);
        free_ = entry.next_free;
        entry = State{row, generation};
        rows.active.set(row, index+1);
        retry(row);
        return {index, generation};
    }
    void accept(State& entry, Port port) {
        ++stats.ports;
        if (published(port.signal)) {
            ++stats.immediate;
            make_room(immediate, budget_, "dependencies.immediate");
            immediate.push_back({entry.row, port.id, port.signal});
        } else {
            ++entry.missing;
        }
    }
    void deliver(State& entry, Id port, Id signal) {
        require(entry.missing > 0, "duplicate port delivery");
        make_room(wakes, budget_, "dependencies.wakes");
        wakes.push_back({entry.row, port, signal});
        --entry.missing;
        ++stats.delivered;
    }
    void mark(Id signal, Id now) {
        if (signal < size()) {
            auto word = signal / 64;
            rows.published.set(word, rows.published[word] | (Id{1} << (signal%64)));
            rows.finish.set(signal, now);
        } else {
            extra_signals_.emplace(signal, now);
        }
    }
    void notify(Id signal) {
        if (!index_) return notify_other(signal);
        auto first = wakes.size();
        index_->visit_consumers(signal);
        notify_other(signal);
        if (wakes.size() > first + 1) {
            std::sort(wakes.begin()+first,wakes.end(),[&](const Delivery& a, const Delivery& b) {
                return a.row == b.row ? index_->before(a.port,b.port) : a.row < b.row;
            });
        }
    }
    void notify_other(Id signal) {
        if (plan_ && signal < size()) {
            for (Id target : plan_->successors(signal)) {
                ++stats.candidates;
                if (rows.active[target]) deliver(state(target), signal, signal);
            }
        }
        if (subscribers_.empty()) return;
        auto found = subscribers_.find(signal);
        if (found == subscribers_.end()) return;
        auto& links = found->second;
        if (!index_) std::sort(links.begin(), links.end(), [](const Subscriber& a, const Subscriber& b) {
            return std::tie(a.target_order, a.port) < std::tie(b.target_order, b.port);
        });
        for (const auto& link : links) {
            if (live(link.token)) deliver(states_[link.token.slot], link.port, signal);
            else ++stats.retired;
        }
        subscribers_.erase(found);
    }

public:
    columns::ExecutionRows rows;
    DependencyStats stats;
    std::vector<Id> fresh;
    std::vector<Delivery> immediate, wakes;

    Dependencies(Budget& budget, Id count, Id max_releases = 0, const columns::Plan* plan = nullptr)
        : budget_(budget), plan_(plan), rows(budget, count, max_releases) {
        require(!plan || count == plan->size(), "dependency row count");
    }
    Id size() const { return rows.active.size(); }
    bool published(Id signal) const {
        return signal < size() ? (rows.published[signal/64] >> (signal%64)) & 1
                               : extra_signals_.contains(signal);
    }
    Id finish(Id signal) const {
        require(published(signal), "unpublished signal");
        return signal < size() ? rows.finish[signal] : extra_signals_.at(signal);
    }
    void forget(Id signal) {
        require(signal >= size(), "static signal cannot retire");
        extra_signals_.erase(signal);
    }

    void retry(Id row) {
        auto& entry = state(row);
        if (entry.queued) return;
        make_room(queue_, budget_, "dependencies.retry");
        queue_.push_back({rows.active[row]-1, entry.generation});
        entry.queued = true;
    }
    void submitted(Id row) {
        auto& entry = state(row);
        require(!entry.submitted, "duplicate submission");
        entry.submitted = true;
        retry(row);
    }
    Id missing(Id row) { return state(row).missing; }
    bool ready(Id row) { return state(row).ready; }
    Id ready_ns(Id row) {
        require(ready(row), "consumer not ready");
        return state(row).ready_ns;
    }
    void index(PortIndex& index) {
        require(!plan_, "already indexed by row");
        index_ = &index;
    }
    void indexed(Id target, Id signal, std::span<const Port> ports) {
        ++stats.candidates;
        auto& entry = state(target);
        for (auto port : ports)
            if (port.indexed && port.signal == signal) deliver(entry,port.id,signal);
    }

    // Static complete(row) needs no port table. Named ports can mix
    // indexed and runtime subscriptions in a single registration.
    bool join(Id row) {
        require(plan_ && !published(row), "invalid static registration");
        immediate.clear();
        auto token = activate(row);
        auto& entry = states_[token.slot];
        stats.duplicates += plan_->duplicate(row);
        for (Id p : plan_->predecessors(row)) accept(entry, {p, p});
        return !entry.missing;
    }
    bool join(Id row, Id sort_key, std::span<const Port> ports) {
        require(!plan_, "use one subscription path per frame");
        immediate.clear();
        auto token = activate(row);
        auto& entry = states_[token.slot];
        for (Port port : ports) {
            accept(entry, port);
            if (!port.indexed && !published(port.signal)) {
                auto& links = subscribers_[port.signal];
                make_room(links, budget_, "dependencies.links");
                links.push_back({token, sort_key, port.id});
            }
        }
        return !entry.missing;
    }
    void retire(Id row) {
        auto& entry = state(row);
        entry.row = NO_ID;
        entry.next_free = std::exchange(free_, rows.active[row]-1);
        rows.active.set(row, 0);
    }

    // Numeric signal IDs are interned in sort_key order. Release callbacks
    // observe the entire batch before the first consumer gets a notification.
    template<class Release>
    void publish(Id now, std::span<const Id> signals, Release release) {
        fresh.clear();
        wakes.clear();
        for (Id signal : signals) {
            if (published(signal)) {
                ++stats.ignored;
                continue;
            }
            make_room(fresh, budget_, "dependencies.signals");
            mark(signal, now);
            fresh.push_back(signal);
            ++stats.fresh;
        }
        if (fresh.size() > 1) std::sort(fresh.begin(), fresh.end());
        for (Id signal : fresh) release(signal);
        for (Id signal : fresh) notify(signal);
    }
    void publish(Id now, std::span<const Id> signals) {
        publish(now, signals, [](Id) {});
    }
    // Resource waiters re-enter first, then signal consumers, then timers.
    void wake() {
        for (const auto& item : wakes) retry(item.row);
    }
    bool waiting() const { return !queue_.empty(); }

    bool qualify(Id row, Id now) {
        auto& entry = state(row);
        if (entry.ready || !entry.submitted || entry.missing) return false;
        if (plan_) {
            Id latest = 0, cause = NO_ID;
            for (Id p : plan_->predecessors(row)) {
                Id time = rows.finish[p];
                if (cause == NO_ID || time > latest) {
                    latest = time;
                    cause = p;
                }
            }
            if (cause != NO_ID) rows.cause.set(row, cause+1);
        }
        ++stats.ready;
        entry.ready = true;
        entry.ready_ns = now;
        return true;
    }
    void fallback(Id row) {
        state(row).ready = false;
        retry(row);
    }
    template<class Bind, class Ready, class Request>
    void dispatch(Id now, Bind bind, Ready on_ready, Request request) {
        processing_.clear();
        processing_.swap(queue_);
        for (auto token : processing_) {
            if (!live(token)) continue;
            auto& entry = states_[token.slot];
            entry.queued = false;
            ++stats.retries;
            Id row = entry.row;
            if (!bind(row)) retry(row);
            else if (qualify(row, now)) on_ready(row);
        }
        for (auto token : processing_) {
            if (live(token) && states_[token.slot].ready) request(states_[token.slot].row);
        }
    }
};

}  // namespace costmodel::sim
