// With Boost headers on the include path, compile from tools/costmodel.
// c++ -std=c++20 -Inative tests/clock_core.cpp -o clock_core
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>

#include "simulation/dispatch.hpp"

using namespace costmodel::sim;
using costmodel::columns::Dense;
using costmodel::columns::Graph;
using costmodel::columns::Plan;
using costmodel::Exact;
using Ids = std::vector<Id>;

namespace {

// Local host/graph fixtures drive the real dependency queues and clock.
using costmodel::columns::require;
namespace columns = costmodel::columns;

struct Group {
    Id remaining;
    Id checks = 0;
    void arrive() {
        require(remaining > 0, "duplicate group arrival");
        --remaining;
    }
    bool complete() {
        ++checks;
        return !remaining;
    }
};

struct HostDepth {
    Id limit, used = 0;
    bool full() const { return used == limit; }
    void start() {
        require(used > 0, "unheld host slot");
        --used;
    }
};

// A host queue owns a cursor, not a copy of the bound submission order.
// Flexible queues use the caller's submitted bit to skip earlier bypasses.
class HostQueue {
    columns::Slice queue_;
    Id cursor_ = 0, busy_ = NO_ID;
    bool fixed_;

public:
    Id probes = 0;
    explicit HostQueue(columns::Slice queue, bool fixed = true)
        : queue_(queue), fixed_(fixed) {}

    bool busy() const { return busy_ != NO_ID; }
    Id head() {
        if (busy() || cursor_ == queue_.size()) return NO_ID;
        ++probes;
        return queue_[cursor_];
    }
    template<class Submitted, class Missing, class Safe, class Full>
    Id select(Submitted submitted, Missing missing, Safe safe, Full full) {
        if (fixed_) {
            auto row = head();
            return row == NO_ID || missing(row) ? NO_ID : row;
        }
        if (busy()) return NO_ID;
        Id deferred = NO_ID;
        for (Id pos = cursor_; pos < queue_.size(); ++pos) {
            ++probes;
            Id row = queue_[pos];
            if (submitted(row)) {
                if (pos == cursor_) ++cursor_;
                continue;
            }
            if (missing(row) || !safe(row)) continue;
            if (!full(row)) return row;
            if (deferred == NO_ID) deferred = row;
        }
        return deferred;
    }
    bool submit(Id row, HostDepth& depth) {
        require(!busy() && row != NO_ID, "invalid host dispatch");
        require(!fixed_ || (cursor_ < queue_.size() && queue_[cursor_] == row),
                "fixed submission order");
        if (depth.full()) return false;
        ++depth.used;
        busy_ = row;
        return true;
    }
    void submitted(Id row) {
        require(busy() && busy_ == row, "host completion mismatch");
        busy_ = NO_ID;
        if (fixed_) ++cursor_;
    }
};

using Edges = std::map<Id, std::vector<Id>>;

struct Stall {
    std::string_view status, reason;
    std::vector<Id> path;
};

// Missing endpoints anywhere preclude a closed deadlock. Keys are supplied
// in original insertion order to retain graphlib's producer-first DFS witness.
inline Stall diagnose(const Edges& edges, std::span<const Id> order) {
    Edges consumers;
    std::vector<Id> nodes;
    auto visit = [&](Id id) {
        if (consumers.try_emplace(id).second) nodes.push_back(id);
    };
    for (Id row : order) {
        visit(row);
        if (edges.at(row).empty()) return {"PENDING", "unresolved", {row}};
        for (Id parent : edges.at(row)) {
            if (!edges.contains(parent) || edges.at(parent).empty())
                return {"PENDING", "unresolved", {row, parent}};
            visit(parent);
            consumers[parent].push_back(row);
        }
    }
    Jobs seen;
    std::map<Id, Id> depth;
    std::vector<Id> path, next;
    for (Id root : nodes) {
        if (!seen.insert(root).second) continue;
        depth[root] = 0;
        path.push_back(root);
        next.push_back(0);
        while (!path.empty()) {
            Id row = path.back();
            auto& children = consumers.at(row);
            if (next.back() == children.size()) {
                depth.erase(row);
                path.pop_back();
                next.pop_back();
                continue;
            }
            Id child = children[next.back()++];
            if (depth.contains(child)) {
                std::vector<Id> cycle(path.begin()+depth.at(child), path.end());
                cycle.push_back(child);
                std::reverse(cycle.begin(), cycle.end());
                return {"REJECTED", "deadlock", std::move(cycle)};
            }
            if (!seen.insert(child).second) continue;
            depth[child] = path.size();
            path.push_back(child);
            next.push_back(0);
        }
    }
    return {"PENDING", "unresolved", {}};
}

inline Stall transition(Id start, const std::map<Id, Id>& transitions) {
    Jobs seen;
    std::vector<Id> path;
    while (transitions.contains(start)) {
        path.push_back(start);
        if (!seen.insert(start).second)
            return {"REJECTED", "control_no_progress", std::move(path)};
        start = transitions.at(start);
    }
    return {"COMPLETE", {}, {start}};
}

// Two ranks, one host thread each. Row 2 has a duplicate tail and waits
// for both rows 0 and 1. Row 3 registers late after row 2's zero stages.
struct Script {
    Budget budget;
    Graph graph{budget, Ids{0,0,0,2,3}, Ids{1,0,2}, Ids{0,0,1,1}};
    Plan plan{budget, graph, Ids{0,1,2,3}, Ids{0,0,0,0}, Ids{NO_ID,NO_ID,0,2},
              Ids{0,1,0,0}};
    Dependencies deps{budget, 4, 0, &plan};
    Clock clock{budget};
    HostQueue queues[2]{HostQueue(plan.queue(0)), HostQueue(plan.queue(1))};
    HostDepth depths[2]{{1},{1}};
    Token tokens[4];
    Id finished = 0;
    Ids zero;
    bool blocked[4]{};
    std::ostringstream stream;

    void log(const char* kind, Id id) { stream << clock.now << "." << kind << id << " "; }
    bool running() const { return finished != 4; }
    bool stop() const { return false; }
    bool boundary() const { return false; }
    void stale(const Notice&) { throw std::logic_error("stale in compact mode"); }
    void stall() { throw std::logic_error("unexpected stall"); }
    void estimate() {}
    void before_advance(Id due) { require(due > clock.now, "advance"); }
    void submitted(Id row) {
        queues[plan.rank(row)].submitted(row);
        deps.submitted(row);
        log("submitted", row);
    }
    bool submit() {
        bool changed = false;
        for (Id rank : {0,1}) {
            auto& queue = queues[rank];
            Id row = queue.head();
            if (row == NO_ID) continue;
            if (!queue.submit(row, depths[rank])) {
                if (!blocked[row]) log("blocked", row);
                blocked[row] = true;
                continue;
            }
            changed = true;
            deps.join(row);
            log("register", row);
            for (auto port : deps.immediate) log("immediate", port.signal);
            log("submit", row);
            if (row == 3) submitted(row);
            else clock.schedule(clock.open(row, 4+row, 1), clock.now + (row == 2 ? 3 : 1));
        }
        return changed;
    }
    void phase(Id row, Id duration) {
        log("phase", row);
        clock.begin(tokens[row], clock.math.make(duration));
        if (duration) clock.price(tokens[row], clock.math.make(1));
        else zero.push_back(row);
    }
    bool admit() {
        Ids requests;
        deps.dispatch(clock.now, [](Id) { return true; },
                      [&](Id row) { log("ready", row); },
                      [&](Id row) { requests.push_back(row); });
        for (Id row : requests) {
            depths[plan.rank(row)].start();
            tokens[row] = clock.open(row, row);
            log("start", row);
            phase(row, row < 2 ? 3 : 0);
        }
        return !requests.empty();
    }
    void complete(Ids rows) {
        deps.publish(clock.now, rows, [&](Id id) {
            if (id == 0) require(deps.published(1), "release before batch marking");
            log("release", id);
        });
        for (auto id : rows) {
            log("finish", id);
            deps.retire(id);
            clock.close(tokens[id]);
            ++finished;
        }
        for (auto id : deps.fresh) log("publish", id);
        deps.wake();
        for (auto item : deps.wakes) {
            require(item.row == 2 && item.port == item.signal, "wrong consumer");
            log("wake", item.signal);
        }
    }
    bool second = false;
    bool instant() {
        if (zero.empty()) return false;
        Ids batch;
        batch.swap(zero);
        if (batch.front() == 2 && !second) {
            second = true;
            phase(2, 0);
        } else complete(std::move(batch));
        return true;
    }
    void advance(std::span<const Notice> notices) {
        Ids rows;
        for (auto notice : notices) {
            if (notice.stage) continue;
            require(clock.settle(notice.token).remaining.zero(), "missed deadline");
            rows.push_back(notice.execution);
        }
        complete(rows);
        for (auto notice : notices) {
            if (notice.stage) {
                submitted(notice.execution);
                clock.close(notice.token);
            }
        }
    }
};

void timeline() {
    Script s;
    run(s.clock, s);
    std::string expected =
        "0.register0 0.submit0 0.register1 0.submit1 "
        "1.submitted0 1.submitted1 1.blocked2 1.ready0 1.ready1 1.start0 1.phase0 1.start1 1.phase1 "
        "1.register2 1.submit2 "
        "4.release0 4.release1 4.finish0 4.finish1 4.publish0 4.publish1 4.wake0 4.wake1 "
        "4.submitted2 4.blocked3 4.ready2 4.start2 4.phase2 4.phase2 "
        "4.release2 4.finish2 4.publish2 4.register3 4.immediate2 4.submit3 "
        "4.submitted3 4.ready3 4.start3 4.phase3 4.release3 4.finish3 4.publish3 ";
    std::cout << s.stream.str() << std::endl;
    require(s.stream.str() == expected, "host timeline");
    auto stats = s.deps.stats;
    require(stats.duplicates == 2 && stats.delivered == 2 && stats.immediate == 1 &&
            s.deps.rows.cause[2] == 2 && !stats.ignored, "causal tie or tail duplication");
    require(!s.depths[0].used && !s.depths[1].used, "unreleased depth");
}

std::string reprice(bool retain) {
    Budget budget;
    Clock c(budget, retain);
    auto a = c.open(7, 7);
    auto b = c.open(8, 8);
    auto cancelled = c.open(6, 6);
    auto timer = c.open(3, 12, 1);
    c.begin(a, c.math.make(10));
    c.begin(b, c.math.make(10));
    c.price(a, c.math.make(1));
    require(!c.price(a, c.math.make(1)), "unchanged estimate");
    c.price(b, {});
    c.schedule(cancelled, 4);
    require(c.cancel(cancelled) && !c.cancel(cancelled), "cancel once");
    c.close(cancelled);
    auto reused = c.open(9, 9, 1);
    require(cancelled.slot == reused.slot && reused.generation > cancelled.generation, "reuse");
    c.schedule(reused, 12);
    c.schedule(timer, 2);
    std::ostringstream events, expired;
    auto record = [](std::ostringstream& log, const Notice& n) {
        log << n.due << "." << n.execution << "/" << n.stage << "/" << n.revision << " ";
    };
    std::vector<Notice> batch;
    auto stale = [&](const Notice& n) { record(expired, n); };
    while (c.next(stale)) {
        c.pop(batch, stale);
        for (auto n : batch) {
            record(events, n);
            if (n.token == timer) {
                auto work = c.settle(a).consumed;
                if (c.now == 2) {
                    require(work.as_count() == 2, "first interval");
                    c.price(a, c.math.make(1,2));
                    c.schedule(timer, 3);
                } else if (c.now == 3) {
                    require(!c.math.compare(work, c.math.make(1,2)), "fractional progress");
                    require(c.settle(b).remaining.as_count() == 10, "zero speed");
                    c.price(b, c.math.make(1));
                    c.schedule(timer, 6);
                } else {
                    require(!c.math.compare(work, c.math.make(3,2)), "half speed");
                    c.price(a, c.math.make(1));
                    c.close(timer);
                }
            } else {
                if (!n.stage) require(c.settle(n.token).remaining.zero(), "early deadline");
                c.close(n.token);
            }
        }
    }
    std::cout << "notices " << events.str() << "stale " << expired.str() << std::endl;
    require(events.str() == "2.3/1/1 3.3/1/2 6.3/1/3 12.7/0/3 12.9/1/1 13.8/0/1 ",
            "notification order");
    require(expired.str() == (retain ? "4.6/0/1 10.7/0/1 18.7/0/2 " : ""),
            "obsolete notifications");
    require(c.stats.valid == 6 && c.stats.stale == (retain ? 3 : 0), "unexpected completion");
    return events.str();
}

std::string ports(bool shuffle) {
    Budget budget;
    Dependencies deps(budget, 7);
    std::unordered_map<Id, Id> keys;
    if (shuffle) keys.reserve(1024);
    for (Id i = 0; i < 7; ++i) keys.emplace(shuffle ? i : 6-i, shuffle ? 6-i : i);
    deps.join(1, keys.at(1), std::array{Port{8,20}, Port{4,20}});
    deps.join(2, keys.at(2), std::array{Port{6,20}, Port{9,21}});
    deps.join(3, keys.at(3), std::array{Port{7,20}});
    deps.retire(3);
    deps.join(4, keys.at(4), std::array{Port{0,22}});
    deps.submitted(1);
    deps.submitted(2);
    std::ostringstream events;
    auto wakes = [&](Id now) {
        deps.wake();
        for (auto d : deps.wakes)
            events << now << ".wake" << d.row << "/" << d.port << "/" << d.signal << " ";
    };
    auto dispatch = [&](Id now, bool bound) {
        Ids ready;
        deps.dispatch(now, [&](Id row) { return row != 2 || bound; },
                      [&](Id row) {
                          ready.push_back(row);
                          events << now << ".ready" << row << " ";
                      }, [](Id) {});
        return ready;
    };
    require(dispatch(0, true).empty(), "early ready");
    deps.publish(1, Ids{20,20});
    wakes(1);
    require(dispatch(1, true) == Ids{1}, "partial dependency");
    deps.publish(2, Ids{21,20});
    wakes(2);
    require(dispatch(2, false).empty() && dispatch(3, true) == Ids{2}, "dynamic binding");
    require(deps.missing(4) == 1 && deps.stats.ignored == 2 && deps.stats.fresh == 2 &&
            deps.stats.retired == 1, "stale subscriber or repeated publication");
    // Frame 1 still sees frame 0's lane tail while another reader is retired.
    deps.retire(1);
    require(deps.join(5, keys.at(5), std::array{Port{0,20}}), "cross-frame tail");
    for (auto d : deps.immediate)
        events << "4.immediate" << d.row << "/" << d.port << "/" << d.signal << " ";
    deps.submitted(5);
    require(dispatch(4, true) == Ids{5}, "late registration");
    deps.forget(20);
    require(!deps.published(20), "retired tail");
    std::cout << events.str() << "\n";
    require(events.str() == "1.wake2/6/20 1.wake1/4/20 1.wake1/8/20 1.ready1 2.wake2/9/21 "
                            "3.ready2 4.immediate5/0/20 4.ready5 ", "delivery order");
    return events.str();
}

void static_order() {
    Budget budget;
    Graph graph(budget, Ids{0,0,1,2}, Ids{0,0}, Ids{0,1,1}, Ids{0,2,1});
    Plan plan(budget, graph, Ids{0,1,2}, Ids{0,1,2}, Ids{NO_ID,NO_ID,NO_ID}, Ids{0,0,0});
    Dependencies deps(budget, 3, 0, &plan);
    deps.join(1);
    deps.join(2);
    deps.publish(0, Ids{0});
    require(deps.wakes.size() == 2 && deps.wakes[0].row == 2 && deps.wakes[1].row == 1,
            "static consumer order");
    std::cout << "0.wake" << deps.wakes[0].row << " 0.wake" << deps.wakes[1].row << "\n";
}

void safety() {
    Budget budget;
    Feasibility f;
    f.jobs = {{1,{0,1,{}, {}, {2}}}, {2,{0,2,{}, {}, {}}}};
    require(!f.can_release(budget, Jobs{1}), "slot deadlock");
    require(f.can_release(budget, Jobs{2}), "safe bypass");
    f.jobs[1].dependencies.clear();
    f.jobs[2].group = 1;
    require(!f.can_release(budget, Jobs{1}), "joint requires two slots");
    f.limits[0] = 2;
    require(f.can_release(budget, Jobs{1}), "joint fits");
    f.jobs = {{1,{0,1,{}, {}, {3}}}, {2,{1,2,{}, {}, {1}}}, {3,{2,3,{2},{}, {}}}};
    require(f.can_release(budget, Jobs{1}), "speculative host ancestor");
    f.jobs[2].gates = {1};
    require(!f.can_release(budget, Jobs{1}), "cross-frame host gate");
    Dense order(budget, Ids{1,2,3});
    HostQueue flexible({&order,0,3}, false), fixed({&order,0,3});
    auto missing = [](Id row) { return row == 1; };
    auto no = [](Id) { return false; };
    auto safe = [](Id) { return true; };
    require(fixed.select(no, missing, safe, no) == NO_ID && fixed.probes == 1, "fixed head");
    require(flexible.select(no, missing, safe, no) == 2, "flexible bypass");
    require(flexible.select(no, no, safe, missing) == 2, "other rank not full");
    require(flexible.select(no, no, [](Id row) { return row == 3; }, no) == 3, "unsafe skipped");
    std::cout << "flexible states " << f.states << " visits " << f.visits << "\n";

    auto check = [](const Stall& s, std::string_view reason, Ids path) {
        require(s.status == (reason == "unresolved" ? "PENDING" : "REJECTED") &&
                s.reason == reason && s.path == path, "stall witness");
        std::cout << s.status << " " << s.reason;
        for (Id id : s.path) std::cout << " " << id;
        std::cout << "\n";
    };
    check(diagnose({{1,{2}},{2,{1}},{3,{4}}}, Ids{1,2,3}), "unresolved", {3,4});
    check(diagnose({{1,{2}},{2,{}}}, Ids{1,2}), "unresolved", {1,2});
    check(diagnose({}, {}), "unresolved", {});
    check(diagnose({{1,{2}},{2,{3}},{3,{1}}}, Ids{1,2,3}), "deadlock", {1,2,3,1});
    check(transition(0, {{0,1},{1,2},{2,1}}), "control_no_progress", {0,1,2,1});
}

void ordering() {
    Ids peers{2,5};
    std::vector<RequestOrder> values{{7,4,1,1,9,true}, {4,4,2,0,2}, {3,6,0,0,2},
                                     {6,4,1,2,2,false,0,0,0,peers}, {1,4,1,2,2},
                                     {0,9,8,3,3}, {5,4,1,1,2}, {2,4,1,2,2,false,1}};
    std::sort(values.begin(), values.end());
    Ids keys;
    for (auto v : values) keys.push_back(v.key);
    require(keys == Ids{0,5,1,2,6,4,3,7}, "arbitration order");
}

void wide_deadlines() {
    Budget budget;
    Clock c(budget);
    auto stage = c.open(5, 5);
    c.begin(stage, c.math.make(UINT64_MAX));
    require(c.price(stage, c.math.make(1))->due == UINT64_MAX, "maximum deadline");
    bool rejected = false;
    try {
        c.price(stage, c.math.make(1,2));
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected && c.pending(stage)->due == UINT64_MAX, "overflow changed deadline");
    std::vector<Notice> notices;
    c.pop(notices);
    require(c.settle(stage).consumed.as_count() == UINT64_MAX, "wide interval");
    c.begin(stage, c.math.make(1));
    try {
        c.price(stage, c.math.make(1));
    } catch (const std::overflow_error&) {
        require(!c.pending(stage), "wrapped deadline");
        return;
    }
    throw std::logic_error("overflow did not fail");
}

void complexity(Id n) {
    Budget budget;
    Clock clock(budget);
    std::vector<Token> tokens;
    for (Id i = 0; i < n; ++i) {
        tokens.push_back(clock.open(i, i));
        clock.schedule(tokens.back(), n-i);
    }
    for (Id i = 0; i < n; ++i) {
        Id prior = clock.stats.top_reads;
        require(clock.next().has_value() && clock.stats.top_reads == prior+1, "linear top");
        prior = clock.stats.position_reads;
        require(clock.pending(tokens[i])->execution == i && clock.stats.position_reads == prior+1,
                "linear position lookup");
        clock.schedule(tokens[i], 2*n+i);
    }
    std::vector<Notice> batch;
    for (Id i = 0; i < n; ++i) {
        clock.pop(batch);
        require(batch.size() == 1 && batch.front().execution == i, "deadline order");
    }
    auto stats = clock.stats;
    require(stats.max_levels <= Id(std::bit_width(n-1)) && !stats.stale && !clock.size(),
            "nonlogarithmic heap");
    Dense rows(budget, n, n);
    HostQueue fixed({&rows,0,n});
    require(fixed.head() == 0 && fixed.probes == 1, "fixed head scan");
    std::cout << "heap " << n << " levels " << stats.max_levels << " moves " << stats.moves
              << " top " << stats.top_reads << " position " << stats.position_reads
              << " stale " << stats.stale << " fixed " << fixed.probes << "\n";
}

}  // namespace

int main() {
    timeline();
    require(reprice(false) == reprice(true), "stale policy affects valid order");
    require(ports(false) == ports(true), "unordered storage affects output");
    static_order();
    safety();
    ordering();
    wide_deadlines();
    for (Id n : {1024,16384,65536}) complexity(n);
    for (Id n : {64,128,256}) {
        Group group{n};
        for (Id i = 0; i < n; ++i) group.arrive();
        require(group.complete() && group.checks == 1, "group rescan");
        std::cout << "members " << n << " checks " << group.checks << "\n";
    }
}
