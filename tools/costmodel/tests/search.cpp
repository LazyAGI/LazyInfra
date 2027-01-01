#include "search/search.hpp"

#include <iostream>
#include <numeric>
#include <random>

using namespace costmodel;
using namespace costmodel::search;

namespace {

// Sweep partial allocations without assuming the allocator's exact rounding.
void check_refunds(auto build) {
    for (Bytes limit = 64; limit <= 65536; limit += 64) {
        Ledger ledger(limit);
        bool completed = false;
        try {
            BudgetScope scope({}, {}, ledger);
            build();
            completed = true;
        } catch (const HostLimit&) {
        }
        auto usage = ledger.usage();
        CM_CHECK(!usage.live && !usage.pending, "unreleased storage at limit ", limit, ": ", usage.live);
        if (completed) return;
    }
    CM_CHECK(false, "construction did not fit");
}

void enumeration() {
    SearchConstraints c{};
    c.allowed_degrees = {{"tp", {4, 2, 2, 1}}, {"gtp", {1, 2, 3, 4, 6, 8}},
                         {"dp", {2, 3, 4, 5}}, {"fsdp", {1, 2, 3}}, {"etp", {1, 2, 3}},
                         {"ep", {1, 2}}, {"cp", {2, 1}}, {"pp", {1, 2}}};
    vector<string> expected, actual;
    for (Int t : {1, 2, 4})
        for (Int g : {1, 2, 3, 4, 6, 8})
            for (Int f : {1, 2, 3})
                for (Int d : {2, 3, 4, 5})
                    for (Int e : {1, 2, 3})
                        for (Int a : {1, 2})
                            for (Int b : {1, 2})
                                for (Int p : {1, 2}) {
                                    try {
                                        Mesh m({{"tp", t}, {"gtp", g}, {"fsdp", f}, {"dp", d},
                                                {"etp", e}, {"ep", a}, {"cp", b}, {"pp", p}});
                                        expected.push_back(mesh_id(m));
                                    } catch (const flow::Error&) {}
                                }
    Prediction report;
    enumerate(c, report, [&](Mesh m) {
        CM_CHECK_EQ(checked_world(m), size_t(m.tp * m.dp * m.ep * m.cp * m.pp));
        actual.push_back(mesh_id(m));
    });
    CM_CHECK(actual == expected && !actual.empty());
    c.allowed_degrees = {{"tp", {1, 2}}, {"gtp", {4}}};
    actual.clear();
    enumerate(c, report, [&](Mesh m) { actual.push_back(mesh_id(m)); });
    CM_CHECK(actual == vector<string>({"mesh/1/4/0/1/1/1/1/1/4/0/0", "mesh/2/2/0/1/1/1/1/1/4/0/0"}));

    c.allowed_degrees = {{"tp", {1, 2}}, {"gtp", {1, 2}}, {"fsdp", {2, 4}}, {"dp", {5, 7}}};
    report = {};
    enumerate(c, report, [](Mesh) { CM_CHECK(false); });
    CM_CHECK(report.calls["search_dp_checks"] == 4 && report.calls["search_gtp_checks"] == 0);
    c.allowed_degrees = {{"tp", {1ULL << 32}}, {"dp", {1ULL << 31}}};
    bool overflow = false;
    try {
        enumerate(c, report, [](Mesh) {});
    } catch (const flow::Error& e) {
        overflow = string_view(e.what()).find("overflow") != string_view::npos;
    }
    CM_CHECK(overflow);

    ValidatedInputs inputs;
    for (Index length : {~Index(0), ~Index(0), Index(2), Index(1)})
        inputs.batches.push_back({{}, 1, length, length, 0});
    CM_CHECK(assign(inputs, 2) == vector<Index>({0, 1, 0, 1}));
    Mesh m({{"tp", 4}, {"fsdp", 2}, {"cp", 2}, {"ep", 2}, {"dp", 4}, {"pp", 2}, {"etp", 2}});
    check_refunds([&] { CM_CHECK_EQ(checked_world(m), 128); });
    auto groups = domains(m, {"dp", "etp"}, checked_world(m));
    vector<size_t> members;
    for (size_t i = 0; i < groups.size(); ++i)
        if (!groups[i]) members.push_back(i);
    CM_CHECK(members == vector<size_t>({0, 1, 4, 5, 32, 33, 36, 37}));
}

HardwareModel machine(size_t count, auto linked) {
    HardwareModel h;
    for (size_t d = 0; d < count; ++d)
        h.devices.push_back({std::to_string(1000 + d), std::to_string(d / 2), 256, 1, {}, 64});
    for (size_t d = 0; d < count; ++d)
        for (size_t e = 0; e < count; ++e)
            if (d != e && linked(d, e))
                h.links.push_back({h.devices[d].device_id, h.devices[e].device_id, "bus", 4, Exact(1, 3)});
    return h;
}

void prices() {
    auto h = machine(2, [](auto, auto) { return true; });
    RankRequirements q;
    q.ranks.resize(2);
    for (auto& r : q.ranks) r.hbm = 32;
    q.messages = {{0, 1, 16, 0}, {1, 0, 16, 1}};
    for (bool shared : {false, true}) {
        h.links[0].resource_id = shared ? "bus" : "out";
        auto hardware = index_hardware(h);
        Prediction report;
        Prices rates;
        for (bool cache : {true, true, false}) {
            auto step = rates.estimate(hardware, q, {"1000", "1001"}, cache, report);
            CM_CHECK_EQ(step, shared ? Exact(26, 3) : Exact(29, 6));
        }
        CM_CHECK_EQ(report.cache_hits["search_route"], 2);
    }
    // Equal durations break ties by resource ID. Even a sub-ULP latency
    // difference must take precedence over that tie-breaker.
    h.links.push_back({"1000", "1001", "alternate", 8, Exact(25, 3)});
    q.messages = {{0, 1, 64, 0}, {1, 0, 64, 1}};
    for (bool tie : {true, false}) {
        if (!tie) h.links.back().latency_ns += Exact(1, Big(1) << 70);
        auto hardware = index_hardware(h);
        auto best = quote_route(hardware, "1000", "1001", 64);
        CM_CHECK_EQ(best.duration, Exact(49, 3));
        CM_CHECK_EQ(best.edge, &h.links[tie ? 2 : 0]);
        CM_CHECK_EQ(route(hardware, "1000", "1001", 64), best.edge);
        CM_CHECK(!route(hardware, "1000", "missing", 64));
        Prediction report;
        Prices rates;
        for (bool cache : {true, true, false})
            CM_CHECK_EQ(rates.estimate(hardware, q, {"1000", "1001"}, cache, report),
                        tie ? Exact(101, 6) : Exact(98, 3));
    }
    Rows rows;
    for (auto name : {"1", "c", "a", "b", "0"}) {
        auto& c = rows.emplace_back();
        c.candidate_id = name;
        if (name[0] < 'a') c.rejection = "no";
        else c.estimated_step_ns = 1;
    }
    *rows[2].estimated_step_ns += Exact(1, Big(1) << 70);
    std::ranges::sort(rows, earlier);
    string ids;
    for (auto& c : rows) ids += c.candidate_id;
    CM_CHECK(ids == "bca01");
}

vector<string> solve(const HardwareModel& h, const Mesh& m, const RankRequirements& q,
                     bool local, bool cache, Prediction& report) {
    auto index = index_hardware(h);
    Devices cards(index);
    try {
        return place(cards, m, local ? vector<string>{"tp"} : vector<string>{}, q, cache, report);
    } catch (const CandidateRejected& e) {
        CM_CHECK(*e.what());
        return {};
    }
}

void cuts() {
    for (bool cache : {false, true}) {
        auto check = [&](const HardwareModel& h, size_t ranks, bool local, bool feasible) {
            RankRequirements q;
            q.ranks.resize(ranks);
            for (size_t r = 0; r < ranks; ++r) {
                q.messages.push_back({r, r ^ 1, 1, r});
                q.ranks[r].compute["op"] = 1;
            }
            Prediction report;
            auto out = solve(h, Mesh({{"tp", 2}, {"dp", ranks / 2}}), q, local, cache, report);
            CM_CHECK_EQ(out.size(), feasible ? ranks : 0);
            if (!feasible) CM_CHECK_EQ(report.calls["placement_trials"], 0);
        };
        auto cards = [&](size_t n, auto linked) {
            auto h = machine(n, linked);
            for (auto& d : h.devices) d.ops_per_ns["op"] = 1;
            return h;
        };
        for (size_t side : {8, 9}) {
            auto h = cards(18, [=](auto a, auto b) { return (a < side) == (b < side); });
            check(h, 18, false, side == 8);
            h = cards(18, [](auto, auto) { return true; });
            for (size_t d = 0; d < 18; ++d) h.devices[d].nvlink_domain = d < side ? "a" : "b";
            check(h, 18, true, side == 8);
        }
        for (size_t extra : {0, 1, 30}) {
            auto h = cards(32, [=](auto a, auto b) {
                return (a < 15) != (b < 15) ||
                       (extra && std::min(a, b) == extra && std::max(a, b) == extra + 1);
            });
            check(h, 32, false, extra == 30);
        }
        auto h = cards(64, [](auto a, auto b) { return a < 62 || b < 62; });
        check(h, 64, true, false);
        check(h, 64, false, true);
        h = cards(66, [](auto a, auto b) { return a / 2 == b / 2; });
        h.devices[63].ops_per_ns.clear();
        h.devices[65].ops_per_ns.clear();
        check(h, 64, true, false);
        h.devices[65].ops_per_ns["op"] = 1;
        check(h, 64, true, true);

        RankRequirements q;
        q.ranks.resize(5);
        h = machine(5, [](auto, auto) { return false; });
        vector<string> choices{"AB", "AB", "BC", "AC", "ABCDE"};
        for (size_t r = 0; r < 5; ++r) {
            auto op = std::to_string(r);
            q.ranks[r].compute[op] = 1;
            for (char device : choices[r]) h.devices[device - 'A'].ops_per_ns[op] = 1;
        }
        Prediction report;
        Mesh m({{"dp", 5}});
        CM_CHECK(solve(h, m, q, false, cache, report).empty());
        CM_CHECK_EQ(report.calls["placement_trials"], 0);
        CM_CHECK_EQ(report.calls["placement_augmentations"], 3);
        h.devices[2].ops_per_ns.erase("3");
        h.devices[3].ops_per_ns["3"] = 1;
        CM_CHECK_EQ(solve(h, m, q, false, cache, report).size(), 5);
    }
}

// Small independent exhaustive search. Recompute all eligible cards after
// every assignment, without masks, early bounds or failed-state memoization.
vector<string> first(const HardwareModel& h, const RankRequirements& q, bool local) {
    vector<string> result(q.ranks.size());
    std::set<std::pair<string, string>> links;
    for (auto& e : h.links) links.emplace(e.source, e.destination);
    auto allowed = [&](size_t r, const Device& d) {
        if (q.ranks[r].W > d.available_bytes || std::ranges::find(result, d.device_id) != result.end())
            return false;
        if (local && !d.nvlink_domain) return false;
        if (local && !result[r ^ 1].empty())
            for (const auto& other : h.devices)
                if (other.device_id == result[r ^ 1] && d.nvlink_domain != other.nvlink_domain) return false;
        for (auto& m : q.messages) {
            if (m.source == r && !result[m.destination].empty() &&
                !links.contains({d.device_id, result[m.destination]})) return false;
            if (m.destination == r && !result[m.source].empty() &&
                !links.contains({result[m.source], d.device_id})) return false;
        }
        return true;
    };
    auto visit = [&](auto& self) -> bool {
        size_t next = result.size();
        vector<const Device*> best;
        for (size_t r = 0; r < result.size(); ++r) {
            if (!result[r].empty()) continue;
            vector<const Device*> choices;
            for (auto& d : h.devices)
                if (allowed(r, d)) choices.push_back(&d);
            if (next == result.size() || choices.size() < best.size()) {
                next = r;
                best = std::move(choices);
            }
        }
        if (next == result.size()) return true;
        std::ranges::sort(best, [](auto* a, auto* b) {
            if (a->available_bytes == b->available_bytes) return a->device_id < b->device_id;
            return a->available_bytes > b->available_bytes;
        });
        for (auto* d : best) {
            result[next] = d->device_id;
            if (self(self)) return true;
            result[next].clear();
        }
        return false;
    };
    if (!visit(visit)) result.clear();
    return result;
}

void directed_cuts() {
    for (bool cache : {false, true}) {
        for (bool local : {false, true}) {
            auto linked = [](auto a, auto b) { return (a < 3) == (b < 3) || a + 3 == b; };
            auto h = machine(6, linked);
            for (auto& d : h.devices) d.nvlink_domain = "shared";
            Mesh mesh({{"tp", 6}});
            RankRequirements q;
            q.ranks.resize(6);
            for (size_t r = 0; r < 6; ++r) q.messages.push_back({r, (r + 1) % 6, 1, r});
            Prediction report;
            CM_CHECK(first(h, q, false).empty());
            CM_CHECK(solve(h, mesh, q, local, cache, report).empty());
            CM_CHECK_EQ(report.calls["placement_trials"], 0);

            auto bridge = machine(7, [&](auto a, auto b) { return a == 6 || b == 6 || linked(a, b); });
            for (auto& d : bridge.devices) d.nvlink_domain = "shared";
            bridge.devices.back().nvlink_domain = "external";
            auto out = solve(bridge, mesh, q, local, cache, report);
            if (local) {
                CM_CHECK(out.empty());
                CM_CHECK_EQ(report.calls["placement_trials"], 0);
            } else {
                CM_CHECK_EQ(out.size(), 6);
                CM_CHECK(out == first(bridge, q, false));
            }

            auto check = [&] {
                auto expected = first(h, q, false);
                CM_CHECK_EQ(expected.size(), 6);
                CM_CHECK(solve(h, mesh, q, local, cache, report) == expected);
            };
            q.messages.pop_back();
            check(); // Acyclic pipeline across the cut.
            q.messages.push_back({5, 0, 1, 5});
            h.links.push_back({"1005", "1001", "bus", 4, 0});
            check(); // A single return link closes the ring.
            h.links.pop_back();
            q.messages.back().destination = 3;
            q.messages.push_back({2, 0, 1, 2});
            check(); // Two cycles joined by a one-way bridge.
        }
    }
}

void disjoint_pairs() {
    Mesh mesh({{"tp", 2}, {"dp", 2}});
    for (bool local : {false, true}) {
        RankRequirements q;
        q.ranks.resize(4);
        for (size_t r = 0; r < 4; ++r) {
            q.ranks[r].W = 128;
            q.messages.push_back({r, local ? r ^ 1 : 3 - r, 1, r});
        }
        auto h = machine(8, [](auto a, auto b) { return (a ^ 1) == b || (a == 7 && b == 3); });
        h.devices[0].available_bytes = h.devices[1].available_bytes = 64;
        h.devices[7].available_bytes = 512;
        std::ranges::reverse(h.devices);
        auto check = [&](bool backtrack) {
            auto expected = first(h, q, local);
            CM_CHECK_EQ(expected.size(), 4);
            for (bool cache : {false, true}) {
                Prediction report;
                CM_CHECK(solve(h, mesh, q, local, cache, report) == expected);
                CM_CHECK((report.calls["placement_trials"] > 0) == backtrack);
                CM_CHECK((report.calls["placement_undos"] > 0) == backtrack);
            }
        };
        check(false);
        h.devices[1].available_bytes = 64; // Highest-capacity card loses its only mutual peer.
        check(true);
    }
}

void compare() {
    std::mt19937 rng(734);
    std::mt19937 reorder(479);
    Mesh m({{"tp", 2}, {"dp", 2}});
    Prediction report;
    auto reverse = machine(4, [](auto, auto) { return true; });
    for (auto& card : reverse.devices) card.nvlink_domain = "shared";
    std::ranges::reverse(reverse.devices);
    RankRequirements pair;
    pair.ranks.resize(2);
    pair.messages = {{0, 1, 1, 0}, {1, 0, 1, 1}};
    vector<string> expected_pair{"1000", "1001"};
    CM_CHECK(first(reverse, pair, true) == expected_pair);
    for (bool cache : {false, true})
        CM_CHECK(solve(reverse, Mesh({{"tp", 2}}), pair, true, cache, report) == expected_pair);
    for (size_t i = 0; i < 500; ++i) {
        auto h = machine(4 + rng() % 3, [&](auto, auto) { return rng() % 5 < 3; });
        for (auto& d : h.devices) d.available_bytes = 1 + rng() % 4;
        if (i % 7 == 0) h.devices.front().nvlink_domain.reset();
        RankRequirements q;
        q.ranks.resize(4);
        for (size_t r = 0; r < 4; ++r) {
            q.ranks[r].W = 1 + rng() % 3;
            for (size_t t = 0; t < 4; ++t)
                if (r != t && rng() % 4 == 0) q.messages.push_back({r, t, 1, r});
        }
        bool local = i % 2;
        auto expected = first(h, q, local);
        for (bool shuffled : {false, true}) {
            if (shuffled) {
                std::ranges::shuffle(h.devices, reorder);
                CM_CHECK(first(h, q, local) == expected, "reference order changed ", i);
            }
            for (bool cache : {false, true})
                CM_CHECK(expected == solve(h, m, q, local, cache, report), "placement mismatch ", i);
        }
    }
    CM_CHECK(report.calls["placement_undos"] > 0);
}

void full_step() {
    auto program = flow::Json::parse(R"({
        "entry":"Net", "inputs":["@x"], "exports":["y"], "outputs":{"y":"Net/f:0"},
        "records":{}, "communications":[],
        "flows":{"Net":{"layer":"Net","flow":"Net","inputs":["@x"],"outputs":["Net/f:0"],"wires":{}}},
        "operators":[{"path":"Net/f","line":1,"op":"Linear","args":{"out":8},"inputs":["@x"]}]
    })");
    auto hardware = std::make_shared<HardwareModel>();
    string op = "TensorCore.bf16xbf16.fp32";
    hardware->devices = {{"large", {}, 265, 1, {{op, 16}}, 4}, {"small", {}, 201, 1, {{op, 16}}, 4}};
    auto load = std::make_shared<Workload>();
    for (Index length : {2, 4, 2})
        load->microbatches.push_back({{length}, length, {{"x", {{"shape", {length, 8}}, {"batch", false}}}}});
    flow::Registry registry;
    auto models = flow::ModelIRBuilder(registry).build_many(
        program, load->logical_inputs(), flow::GradientTargets{.targets = flow::Names{}}, flow::Json::object());
    Mesh mesh({{"dp", 2}});
    auto& model = models.models.front();
    auto goals = model->goals.portable();
    check_refunds([&] { CM_CHECK(model->goals.portable() == goals); });
    auto part = flow::partition(model, mesh, flow::Json::object(), true);
    auto& summary = part->summary();
    check_refunds([&] {
        auto copy = *part;
        CM_CHECK(copy.summary() == summary);
    });
    Rows seeds;
    for (int i = 0; i < 16; ++i) seeds.push_back({.candidate_id = std::to_string(i), .mesh = mesh});
    for (bool cache : {false, true}) {
        models.cache = cache;
        for (size_t workers : {1, 4}) {
            RequestContext ctx;
            Offers proofs;
            ctx.offers = &proofs;
            ctx.workers = workers;
            auto rows = search_space(ctx, models, load, hardware, seeds);
            CM_CHECK_EQ(ctx.report.calls.at("search_partition"), cache ? 2 : 32);
            CM_CHECK_EQ(ctx.report.cache_hits["partition"], cache ? 30 : 0);
            CM_CHECK_EQ(proofs.rows.size(), rows.size());
            CM_CHECK_EQ(proofs.bodies.size(), 1);
            auto first = matched(ctx, models, *load, rows.front());
            CM_CHECK(first && first->ranks[0].B == 0 && first->ranks[0].hbm == 384 &&
                     first->ranks[1].hbm == 256);
            for (auto& row : rows) {
                CM_CHECK(row.rejection.empty() && row.device_by_rank == vector<string>({"small", "large"}));
                CM_CHECK_EQ(matched(ctx, models, *load, row), first);
            }
            auto& tail = rows.back();
            std::ranges::reverse(tail.device_by_rank);
            CM_CHECK_EQ(matched(ctx, models, *load, tail), first);
            tail.replica_by_microbatch = {1, 0, 1};
            CM_CHECK(!matched(ctx, models, *load, tail));

            ctx.constraints = SearchConstraints{{{"dp", {2}}}, {}, Exact(1, 128), 8};
            auto screened = screen_all(ctx, models, *load, flow::Json::object());
            CM_CHECK_EQ(screened.size(), 1);
            auto& c = screened.front();
            CM_CHECK(c.replica_by_microbatch == vector<Index>({0, 1, 0}) &&
                     c.device_by_rank == vector<string>({"small", "large"}));
            CM_CHECK(c.estimated_bytes_by_rank == vector<Bytes>({201, 265}) && c.estimated_step_ns == 128);
            auto need = matched(ctx, models, *load, c);
            CM_CHECK(need && need->ranks[0].B == 9 && need->ranks[1].B == 9);
            CM_CHECK(!matched(ctx, models, *load, rows.front()));
        }
    }
}

} // namespace

int main() {
    enumeration();
    prices();
    cuts();
    directed_cuts();
    disjoint_pairs();
    compare();
    full_step();
    std::cout << "checked enumeration, overflow, exact costs, cuts and 500 asymmetric topologies" << std::endl;
}
