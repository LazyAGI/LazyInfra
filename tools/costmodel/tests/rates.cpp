// With Boost headers on the include path, compile from tools/costmodel.
// c++ -std=c++20 -Inative tests/rates.cpp native/simulation/rates.cpp -o rates
// CPU-only rate and clock regression checks. Optional stdin drives batch replay.
#include <iostream>
#include <map>

#include "simulation/rates.hpp"

using namespace costmodel;
using namespace costmodel::sim;

namespace {

// Replay retains observations across later joins and releases. Take the
// same snapshots as the production observer before mutating the rate set.
struct Batch : RateResult {
    std::vector<Rate> rates;
};

struct TestRates : Rates {
    using Rates::Rates;
    Batch rebalance() {
        Batch batch{Rates::rebalance(), {}};
        for (const auto& view : batch.views) batch.rates.push_back(view.snapshot());
        batch.views.clear();
        return batch;
    }
};

void check(bool value, const char* reason) {
    if (!value) throw std::logic_error(reason);
}

Arithmetic math;
Exact q(int64_t n, int64_t d = 1) { return math.make(n, d); }

void equal(const Exact& actual, const Exact& wanted) {
    check(!math.compare(actual, wanted), "fraction mismatch");
}

void expected(const Batch& result, const std::map<Id, Exact>& speeds) {
    check(result.reason.empty() && result.rates.size() == speeds.size(), "affected component");
    Id i = 0;
    for (auto& [key, speed] : speeds) {
        const auto& rate = result.rates.at(i++);
        check(rate.key == key, "key order");
        equal(rate.speed, speed);
        std::cout << ' ' << key << '=' << rate.speed.rational() << '@' << rate.weight.rational();
    }
    std::cout << '\n';
}

void pending(const Batch& result, const std::string& reason, Id location,
             std::vector<Id> keys) {
    check(result.rates.empty() && result.reason == reason && result.location == location, "failure");
    check(result.work.size() == keys.size(), "failure work");
    std::cout << reason << ' ' << location;
    for (size_t i = 0; i < keys.size(); ++i) {
        check(result.work[i].key == keys[i], "failure order");
        std::cout << ' ' << keys[i];
    }
    std::cout << '\n';
}

Service solo(Id port, Id amount = 10) {
    Service service;
    service.demands = {{port, q(amount)}};
    return service;
}

void closure() {
    Budget budget;
    TestRates rates(budget, math);
    rates.capacity(0, q(8));
    rates.capacity(1, q(10));
    rates.join(99, Service{});
    expected(rates.rebalance(), {{99, q(1)}});
    auto bridge = solo(0);
    bridge.demands.push_back({1, q(10)});
    auto right = solo(1);
    right.weight = q(4, 5);
    rates.join(3, right);
    rates.join(1, solo(0));
    rates.join(2, bridge);
    expected(rates.rebalance(), {{1, q(2, 5)}, {2, q(2, 5)}, {3, q(3, 5)}});
    expected(rates.rebalance(), {});
    rates.leave(1);
    expected(rates.rebalance(), {{2, q(1, 2)}, {3, q(1, 2)}});
    rates.capacity(0, {});
    expected(rates.rebalance(), {{2, {}}, {3, q(1)}});
    rates.capacity(0, q(8));
    rates.join(1, solo(0));
    rates.leave(2);
    expected(rates.rebalance(), {{1, q(4, 5)}, {3, q(1)}});
    rates.leave(3);
    rates.leave(1);
    auto packet = solo(1);
    packet.owner = 1;
    rates.join(1, packet);
    rates.join(2, packet);
    rates.join(3, solo(1));
    expected(rates.rebalance(), {{1, q(1, 4)}, {2, q(1, 4)}, {3, q(1, 2)}});
    rates.leave(2);
    rates.leave(1);
    rates.join(1, solo(1, 5));
    expected(rates.rebalance(), {{1, q(1)}, {3, q(1, 2)}});
    rates.join(5, solo(7, 0));
    pending(rates.rebalance(), "capacity", 7, {1, 3, 5, 99});
    rates.capacity(7, {});
    expected(rates.rebalance(), {{5, q(1)}});
}

void calibration() {
    Budget budget;
    Service a = solo(1, 4), b = solo(1, 6);
    a.domain = b.domain = 9;
    a.profile = {10, -1, 2};
    b.profile = {11, 3, 1};
    a.variable_resource = b.variable_resource = 2;
    a.lower = q(3, 4);
    // The table order differs from execution order. HBM starts at zero.
    Correction first{a.profile, {{1, q(4)}, {2, q(8)}}, q(2), q(1)};
    Correction second{b.profile, {{1, q(6)}, {2, q(4)}}, q(1), q(1)};
    Calibration low{9, 20, q(0), q(1), {second, first}, {}};
    auto high = low;
    high.begin = q(1);
    high.end = q(2);
    high.combination = 21;
    high.members[1].cap = q(1, 4);
    TestRates rates(budget, math);
    rates.calibration(low);
    rates.calibration(high);
    rates.capacity(1, q(10));
    rates.capacity(2, q(10));
    rates.join(1, a);
    rates.join(2, b);
    auto missing = rates.rebalance();
    pending(missing, "uncovered_combo", 9, {1, 2});
    equal(missing.work.front().lower, q(3, 4));
    rates.load(9, q(1, 2));
    auto selected = rates.rebalance();
    expected(selected, {{1, q(1)}, {2, q(1, 2)}});
    check(selected.rates.front().combination == 20, "combination");
    equal(selected.rates.front().demands.back().amount, q(8));
    equal(selected.rates.front().weight, q(2));
    rates.load(9, q(1));
    selected = rates.rebalance();
    expected(selected, {{1, q(1, 4)}, {2, q(1)}});
    check(selected.rates.front().combination == 21, "load boundary");
    rates.load(9, q(2));
    pending(rates.rebalance(), "uncovered_combo", 9, {1, 2});
    rates.leave(2);
    auto reset = rates.rebalance();
    expected(reset, {{1, q(1)}});
    check(reset.rates[0].demands.size() == 1 && reset.rates[0].combination == NO_ID, "solo reset");
    equal(reset.rates[0].weight, q(5, 2));
    rates.load(9, {});
    rates.join(3, solo(2));
    expected(rates.rebalance(), {{1, q(1)}, {3, q(1)}});
    rates.join(2, b);
    expected(rates.rebalance(), {{1, q(2, 3)}, {2, q(1, 3)}, {3, q(1, 3)}});
    rates.leave(2);
    expected(rates.rebalance(), {{1, q(1)}, {3, q(1)}});
    rates.leave(3);
    b.domain = 8;
    rates.join(2, b);
    pending(rates.rebalance(), "uncovered_combo", 1, {1, 2});
    rates.leave(2);
    b.domain = 9;
    for (auto profile : {Participant{11, 3, 2}, Participant{11, -1, 1}, Participant{12, 3, 1}}) {
        b.profile = profile;
        rates.join(2, b);
        pending(rates.rebalance(), "uncovered_combo", 9, {1, 2});
        rates.leave(2);
    }
    b.profile = second.profile;
    for (int fault : {0, 1, 2, 3}) {
        TestRates bad(budget, math);
        auto spec = low;
        if (fault == 0) spec.members[1].demands[0].amount = q(5);
        if (fault == 1) spec.disabled = "invalid_sample";
        if (fault == 2) bad.calibration(low);
        if (fault == 3) spec.members[0].demands.push_back({77, {}});
        bad.calibration(spec);
        bad.load(9, {});
        bad.join(1, a);
        bad.join(2, b);
        auto failure = bad.rebalance();
        pending(failure, fault == 1 ? "invalid_sample" : "uncovered_combo", 9, {1, 2});
        check(failure.work[1].demands.size() == 1, "partial correction leaked into failure");
    }
    TestRates duplicate(budget, math);
    auto repeated = first;
    repeated.weight = q(1);
    duplicate.calibration({9, 22, q(0), q(1), {first, repeated}, {}});
    duplicate.capacity(1, q(10));
    duplicate.capacity(2, q(6));
    duplicate.load(9, {});
    duplicate.join(3, a);
    duplicate.join(1, a);
    expected(duplicate.rebalance(), {{1, q(1, 2)}, {3, q(1, 4)}});
    TestRates relaxed(budget, math, false, false);
    a.estimated = b.estimated = true;
    relaxed.capacity(1, q(5));
    relaxed.join(1, a);
    for (Id domain : {a.domain, NO_ID}) {
        b.domain = domain;
        relaxed.join(2, b);
        expected(relaxed.rebalance(), {{1, q(5, 8)}, {2, q(5, 12)}});
        relaxed.leave(2);
    }
}

template<class Action>
void reject(Budget& budget, const char* point, Action action) {
    budget.limit = 1;
    try {
        action();
        throw std::logic_error("missed guard");
    } catch (const columns::MemoryLimit& fail) {
        check(point == std::string(fail.point) && fail.required >= fail.limit, "guard mismatch");
        std::cout << "guard " << point << '\n';
    }
    budget.limit = NO_ID;
}

void guards() {
    Budget budget;
    Arithmetic guarded(budget);
    reject(budget, "rates.state", [&] { TestRates test(budget, guarded); });
    TestRates rates(budget, guarded);
    reject(budget, "rates.load", [&] { rates.load(1, q(0)); });
    rates.load(1, q(0));
    Correction item{{1}, {{1, q(10)}}, q(1), q(1)};
    Calibration spec{1, 1, q(0), q(1), {item, item}, {}};
    reject(budget, "rates.calibration", [&] { rates.calibration(spec); });
    rates.calibration(spec);
    reject(budget, "rates.pool", [&] { rates.capacity(1, q(10)); });
    rates.capacity(1, q(10));
    rates.join(1, solo(1));
    expected(rates.rebalance(), {{1, q(1)}});
    rates.capacity(1, q(5));
    reject(budget, "rates.workspace", [&] { rates.rebalance(); });
    expected(rates.rebalance(), {{1, q(1, 2)}});

    auto large = q(INT64_MAX);
    reject(budget, "exact.wide", [&] { guarded.mul(large, large); });
    check(!guarded.wide_ops && !guarded.wide_values, "wide result leaked");
    auto squared = guarded.mul(large, large);
    Integer denominator = -(Integer(1) << 300);
    auto tiny = guarded.make(Integer(-1), denominator);
    reject(budget, "exact.wide", [&] { guarded.div(squared, tiny); });
    auto result = guarded.div(squared, tiny);
    check(result.rational() == Rational(Integer(INT64_MAX) * INT64_MAX << 300), "wide retry");
    rates.capacity(1, tiny);
    auto priced = rates.rebalance();
    expected(priced, {{1, guarded.div(tiny, q(10))}});
    check(guarded.max_bits >= 425 && guarded.wide_ops, "wide accounting");
}

void invalid_services() {
    Budget budget;
    TestRates rates(budget, math);
    rates.capacity(1, q(5));
    rates.join(1, solo(1));
    expected(rates.rebalance(), {{1, q(1, 2)}});
    for (int fault : {0, 1, 2, 3, 4, 5, 6}) {
        auto service = solo(1);
        if (fault == 0) service.weight = {};
        if (fault == 1) service.cap = q(-1);
        if (fault == 2) service.shared_cap = q(2);
        if (fault == 3) service.demands.push_back({1, q(2)});
        if (fault == 4) service.demands.front().amount = q(-3);
        if (fault == 6) service.profile.channels = 0;
        try {
            rates.join(fault == 5 ? 1 : 2, service);
            throw std::logic_error("accepted invalid service");
        } catch (const std::invalid_argument&) {
            expected(rates.rebalance(), {});
        }
    }
    rates.join(2, solo(1));
    expected(rates.rebalance(), {{1, q(1, 4)}, {2, q(1, 4)}});
}

// A correction may both reorder the fixed ports and add a variable port.
// Grow both maps, remove all the nodes, then inspect the earlier batches.
void lifetime(bool full) {
    Budget budget;
    TestRates rates(budget, math, full);
    Service a;
    a.demands = {{4, q(1)}, {2, q(1)}};
    a.variable_resource = 5;
    a.profile.point = 3;
    a.domain = 6;
    auto b = a;
    b.profile.point = 7;
    b.demands.push_back({5, q(1)});
    Correction first{a.profile, {{5, q(2)}, {2, q(1)}, {4, q(1)}}, q(1), q(1)};
    Correction second{b.profile, {{2, q(1)}, {4, q(1)}}, q(1), q(1)};
    rates.calibration({6, 3, {}, q(1), {second, first}, {}});
    rates.load(6, {});
    rates.join(30, b);
    rates.join(10, a);
    auto missing = rates.rebalance();
    check(missing.reason == "capacity" && missing.location == 2, "first missing port");
    rates.capacity(4, q(5));
    rates.capacity(2, q(2));
    rates.capacity(5, q(1));
    for (Id id = 100; id < 228; ++id) {
        rates.join(id, solo(id));
        rates.capacity(id, q(10));
    }
    auto batch = rates.rebalance();
    check(batch.rates.size() == 130, "rehashed membership");
    for (Id id = 100; id < 228; ++id) rates.leave(id);
    rates.leave(30);
    rates.leave(10);
    check(missing.work.size() == 2 && missing.work[0].demands.size() == 3, "owned witness");
    check(batch.rates[0].demands.front().resource == 5 &&
          batch.rates[1].demands.size() == 2, "owned correction");
    equal(batch.rates[0].speed, q(1, 2));
    equal(batch.rates[1].speed, q(1));
}

void scaling() {
    for (Id n : {8, 16, 32}) {
        Budget budget;
        TestRates rates(budget, math);
        auto packet = solo(1);
        packet.owner = packet.domain = 1;
        rates.capacity(1, q(10));
        for (Id i = 0; i < n; ++i) rates.join(i, packet);
        auto batch = rates.rebalance();
        check(batch.rates.size() == n, "size");
        for (auto& rate : batch.rates) equal(rate.speed, q(1, n));
        for (Id i = 0; i < n; ++i) rates.leave((5*i) % n);
        auto& stats = rates.stats();
        check(stats.attachments == 3*n && stats.detachments == 3*n, "constant operations");
        check(stats.links == 3*n && stats.visited == n, "one scan per membership");
        std::cout << "scale " << n << ' ' << stats.attachments << ' ' << stats.detachments
                  << ' ' << stats.visited << ' ' << stats.links << '\n';
    }
}

// Synthetic batches exercise key reuse, nonlocal updates, zero speeds, and
// ties. Keep clock notices live across batches, including unrelated changes.
void replay(bool full) {
    Budget budget;
    Clock clock(budget);
    TestRates rates(budget, clock.math, full);
    std::map<Id, Token> tokens;
    std::map<Id, Rate> current;
    auto read = []() {
        int64_t numerator, denominator;
        std::cin >> numerator >> denominator;
        return q(numerator, denominator);
    };
    std::string action;
    while (std::cin >> action) {
        Id key;
        std::cin >> key;
        if (action == "time") {
            clock.now = key;
            for (auto& [id, token] : tokens) clock.settle(token);
        } else if (action == "limit") {
            rates.capacity(key, read());
        } else if (action == "leave") {
            rates.leave(key);
            clock.close(tokens.at(key));
            tokens.erase(key);
            current.erase(key);
        } else if (action == "join") {
            Service service;
            Id count;
            std::cin >> service.owner >> service.domain >> count;
            service.weight = read();
            service.cap = read();
            service.shared_cap = read();
            for (Id i = 0; i < count; ++i) {
                Id resource;
                std::cin >> resource;
                service.demands.push_back({resource, read()});
            }
            rates.join(key, service);
            tokens[key] = clock.open(key, key);
            clock.begin(tokens.at(key), q(2048 + key));
        } else {
            check(action == "price", "unknown action");
            auto batch = rates.rebalance();
            check(batch.reason.empty(), "unexpected failure");
            for (auto& rate : batch.rates) {
                clock.price(tokens.at(rate.key), rate.speed);
                current[rate.key] = std::move(rate);
            }
            check(tokens.size() == current.size(), "missing member");
            std::cout << "batch " << key << ' ' << clock.now << '\n';
            for (auto& [id, rate] : current) {
                auto token = tokens.at(id);
                auto notice = clock.pending(token);
                std::cout << id << ' ' << rate.weight.rational() << ' ' << rate.speed.rational()
                          << ' ' << clock.progress(token).remaining.rational() << ' '
                          << (notice ? notice->due : NO_ID);
                for (auto& [resource, amount] : rate.demands)
                    std::cout << ' ' << resource << '=' << amount.rational();
                std::cout << '\n';
            }
        }
        check(bool(std::cin), "invalid replay input");
    }
    auto& stats = rates.stats();
    std::cout << "stats " << stats.batches << ' ' << stats.priced << ' '
              << stats.visited << ' ' << stats.links << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) replay(std::string(argv[1]) == "full");
    else {
        closure();
        calibration();
        guards();
        invalid_services();
        lifetime(false);
        lifetime(true);
        scaling();
    }
}
