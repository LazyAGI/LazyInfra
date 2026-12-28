#pragma once

#include <chrono>
#include <optional>
#include <tuple>

#include "common/dense.hpp"
#include "common/exact.hpp"

namespace costmodel::sim {

using columns::add;
using columns::Budget;
using columns::Id;
using columns::NO_ID;

// Charge the whole replacement while the old buffer is still resident. Fault
// in every element before another admission (the budget samples resident pages).
template<class T>
void make_room(std::vector<T>& items, Budget& budget, const char* point) {
    if (items.size() < items.capacity()) return;
    Id count = items.empty() ? 8 : add(items.size(), items.size());
    Id bytes = columns::product(count, sizeof(T));
    auto allocation = budget.allocate(point, bytes);
    std::vector<T> replacement(count);
    auto page = reinterpret_cast<volatile std::byte*>(replacement.data());
    for (Id i = 0; i < bytes; i += 4096) page[i] = page[i];
    if (bytes) page[bytes-1] = page[bytes-1];
    std::move(items.begin(), items.end(), replacement.begin());
    replacement.resize(items.size());
    items.swap(replacement);
    budget.allocated = add(budget.allocated, bytes);
}

struct Token {
    Id slot = NO_ID, generation = 0;
    bool operator==(const Token&) const = default;
};

// Stale entries own their original ordering information even after slot reuse.
struct Notice {
    Id due, execution, key, stage, revision;
    Token token;
    bool operator<(const Notice& b) const {
        return std::tie(due, key, stage, revision) <
               std::tie(b.due, b.key, b.stage, b.revision);
    }
};

struct Action {
    Id calls = 0, nanoseconds = 0;
};

struct ActionProfile {
    Action advance, estimate, submit, admit, instant;
};

// Only diagnostic runs read the wall clock in the event loop.
class ActionTimer {
    using Time = std::chrono::steady_clock;
    Action* measured_;
    Time::time_point start_;
public:
    ActionTimer(bool enabled, Action& action) : measured_(enabled ? &action : nullptr) {
        if (measured_) start_ = Time::now();
    }
    ~ActionTimer() {
        if (measured_) {
            auto elapsed = Time::now() - start_;
            measured_->nanoseconds += std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
            ++measured_->calls;
        }
    }
};

struct ClockStats {
    Id batches = 0, simultaneous = 0, timers = 0, instant = 0;
    Id top_reads = 0, position_reads = 0, max_levels = 0, moves = 0;
    Id peak = 0, schedules = 0, updates = 0, cancels = 0, valid = 0, stale = 0;
};

struct Progress {
    Id origin = 0;
    Exact remaining, speed;
};

struct Interval {
    Id start, end;
    Exact speed, consumed, remaining;
};

class Clock {
    struct Slot {
        Id generation = 0, execution = 0, key = 0, stage = 0, revision = 0;
        Id position = NO_ID, next_free = NO_ID;
        bool live = false;
        Progress progress;
    };

    Budget& budget_;
    bool retain_;
    std::vector<Slot> slots_;
    std::vector<Notice> heap_;
    Id free_ = NO_ID, pending_ = 0;

    Slot& slot(Token token) {
        auto& entry = slots_.at(token.slot);
        if (!entry.live || entry.generation != token.generation)
            throw std::invalid_argument("retired clock slot");
        return entry;
    }
    bool valid(const Notice& notice) const {
        const Slot& entry = slots_[notice.token.slot];
        return entry.live && entry.generation == notice.token.generation &&
               entry.revision == notice.revision && entry.position != NO_ID;
    }
    void place(Id index, const Notice& notice) {
        heap_[index] = notice;
        if (valid(notice)) slots_[notice.token.slot].position = index;
    }
    void repair(Id index, const Notice& notice) {
        Id levels = 0;
        if (index && notice < heap_[(index-1)/2]) {
            while (index && notice < heap_[(index-1)/2]) {
                Id parent = (index-1)/2;
                place(index, heap_[parent]);
                index = parent;
                ++levels;
            }
        } else {
            while (index < heap_.size()/2) {
                Id child = 2*index+1;
                if (child+1 < heap_.size() && heap_[child+1] < heap_[child]) ++child;
                if (!(heap_[child] < notice)) break;
                place(index, heap_[child]);
                index = child;
                ++levels;
            }
        }
        place(index, notice);
        stats.max_levels = std::max(stats.max_levels, levels);
        stats.moves += levels;
    }
    void erase(Id position) {
        Notice last = heap_.back();
        heap_.pop_back();
        if (position < heap_.size()) repair(position, last);
    }

public:
    Id now = 0;
    Arithmetic math;
    ClockStats stats;
    bool profile = false;
    ActionProfile actions;

    explicit Clock(Budget& budget, bool retain_stale = false)
        : budget_(budget), retain_(retain_stale), math(budget) {}

    Token open(Id execution, Id sort_key, Id stage = 0) {
        Id index = free_;
        if (index == NO_ID) {
            index = slots_.size();
            make_room(slots_, budget_, "clock.slots");
            slots_.emplace_back();
        }
        Slot& entry = slots_[index];
        auto generation = add(entry.generation, 1);
        free_ = entry.next_free;
        entry = Slot{generation, execution, sort_key, stage, 0, NO_ID, NO_ID, true, {}};
        return {index, generation};
    }
    Id size() const { return heap_.size(); }
    std::span<const Notice> heap() const { return heap_; }
    Id pending_count() const { return pending_; }
    bool due_now() const { return !heap_.empty() && heap_.front().due == now; }
    const Notice* pending(Token token) {
        ++stats.position_reads;
        auto position = slot(token).position;
        return position == NO_ID ? nullptr : &heap_[position];
    }
    Notice schedule(Token token, Id due) {
        if (due < now) throw std::invalid_argument("notification in past");
        Slot& entry = slot(token);
        Id revision = add(entry.revision, 1);
        bool update = entry.position != NO_ID;
        if (!update || retain_) {
            make_room(heap_, budget_, "clock.heap");
            entry.position = heap_.size();
            heap_.emplace_back();
        }
        entry.revision = revision;
        Notice notice{due, entry.execution, entry.key, entry.stage, revision, token};
        repair(entry.position, notice);
        ++stats.schedules;
        if (entry.stage) ++stats.timers;
        if (update) ++stats.updates;
        else ++pending_;
        stats.peak = std::max<Id>(stats.peak, size());
        return notice;
    }
    bool cancel(Token token) {
        auto& entry = slot(token);
        if (entry.position == NO_ID) return false;
        Id index = std::exchange(entry.position, NO_ID);
        if (!retain_) erase(index);
        --pending_;
        ++stats.cancels;
        return true;
    }
    void close(Token token) {
        cancel(token);
        auto& entry = slot(token);
        entry.live = false;
        entry.progress = {};
        entry.next_free = std::exchange(free_, token.slot);
    }
    const Progress& progress(Token token) { return slot(token).progress; }

    void begin(Token token, const Exact& duration) {
        if (math.compare(duration, {}) < 0) throw std::invalid_argument("negative duration");
        cancel(token);
        slot(token).progress = {now, duration, {}};
    }
    Interval settle(Token token) {
        auto& phase = slot(token).progress;
        Id origin = phase.origin;
        Exact work;
        if (origin != now && !phase.speed.zero()) {
            work = math.mul(math.make(now-origin), phase.speed);
            if (math.compare(work, phase.remaining) >= 0) {
                work = phase.remaining;
                phase.remaining = {};
            } else {
                phase.remaining = math.sub(phase.remaining, work);
            }
        }
        phase.origin = now;
        return {origin, now, phase.speed, work, phase.remaining};
    }
    // Call settle first when the caller must account for the old rate interval.
    std::optional<Notice> price(Token token, const Exact& speed, bool demand_changed = false) {
        auto& phase = slot(token).progress;
        if (math.compare(speed, {}) < 0 || math.compare(speed, math.make(1)) > 0)
            throw std::invalid_argument("speed outside [0,1]");
        if (!demand_changed && !math.compare(speed, phase.speed) && pending(token))
            return {};
        if (phase.origin != now) settle(token);
        if (speed.zero()) {
            cancel(token);
            phase.speed = {};
            return {};
        }
        auto left = math.compare(speed, math.make(1)) ? math.div(phase.remaining, speed)
                                                      : phase.remaining;
        auto due = add(now, math.ceil(left).as_count());
        auto result = schedule(token, due);
        phase.speed = speed;
        return result;
    }
    // next() is a peek except for obsolete heads. pop() never discards stale
    // notices strictly beyond this batch, even if they have the same owner.
    template<class Stale>
    std::optional<Id> next(Stale stale) {
        while (!heap_.empty()) {
            ++stats.top_reads;
            Notice first = heap_.front();
            if (valid(first)) return first.due;
            erase(0);
            ++stats.stale;
            stale(first);
        }
        return {};
    }
    std::optional<Id> next() { return next([](const Notice&) {}); }

    template<class Stale>
    void pop(std::vector<Notice>& batch, Stale stale) {
        batch.clear();
        auto due = next(stale);
        if (!due) return;
        while (!heap_.empty() && heap_.front().due == *due) {
            Notice first = heap_.front();
            if (valid(first)) {
                make_room(batch, budget_, "clock.batch");
                batch.push_back(first);
                slots_[first.token.slot].position = NO_ID;
                --pending_;
                ++stats.valid;
            } else {
                stale(first);
                ++stats.stale;
            }
            erase(0);
        }
        ++stats.batches;
        if (batch.size() > 1) ++stats.simultaneous;
        now = *due;
    }
    void pop(std::vector<Notice>& batch) { pop(batch, [](const Notice&) {}); }
};

// All ranks execute in one caller. Settle the entire batch, then let the
// reactor release leases, publish, continue phases, wake and dispatch timers.
// Cursor, trace and terminal policies belong to the owning run.
template<class Reactor>
void run(Clock& clock, Reactor& reactor) {
    std::vector<Notice> batch;
    auto stale = [&](const Notice& notice) { reactor.stale(notice); };
    auto advance = [&] {
        ActionTimer timer(clock.profile, clock.actions.advance);
        clock.pop(batch, stale);
        reactor.advance(std::span<const Notice>(batch));
    };
    while (reactor.running()) {
        {
            ActionTimer timer(clock.profile, clock.actions.instant);
            if (reactor.instant()) continue;
        }
        if (clock.due_now() && clock.next(stale) == clock.now) {
            advance();
            continue;
        }
        if (reactor.stop()) break;
        {
            ActionTimer timer(clock.profile, clock.actions.submit);
            if (reactor.submit()) continue;
        }
        {
            ActionTimer timer(clock.profile, clock.actions.admit);
            if (reactor.admit()) continue;
        }
        if (reactor.boundary()) continue;
        reactor.estimate();
        if (!clock.pending_count()) {
            reactor.stall();
            break;
        }
        Id due = clock.next(stale).value();
        reactor.before_advance(due);
        advance();
    }
}

}  // namespace costmodel::sim
