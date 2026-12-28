// With Boost headers on the include path, compile from tools/costmodel.
// c++ -std=c++20 -Inative -Itests -DCOSTMODEL_CHECK_INDICES tests/memory.cpp native/simulation/memory.cpp -o memory
#include <iostream>

#include "simulation/memory.hpp"

using namespace costmodel::sim;

namespace {

void check(bool value, const char* message) {
    if (!value) throw std::logic_error(message);
}

template<class Error, class Fn>
void expect(Fn action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::logic_error("expected failure");
}

MemoryRequest bytes(Id size, Id pool = 0, Id ordinal = 0) {
    return {.size = size, .pool = pool, .ordinal = ordinal, .accesses = {}};
}

Reservation group(Memory& memory, std::initializer_list<MemoryRequest> requests, Id time = 0) {
    auto result = memory.reserve_group(requests, false, time);
    memory.check_indices();
    return result;
}

Allocation allocate(Memory& memory, MemoryRequest request, Id time = 0) {
    auto result = group(memory, {request}, time);
    check(result.status == "START", "expected admission");
    return result.allocations.at(0);
}

void lifecycle() {
    Budget budget;
    Memory memory(budget);
    memory.domain(0, 0, 8);
    memory.pool(0, 0, 0, {.blocking = true, .ideal = true});
    std::vector<MemorySnapshot> changes;
    memory.observe([&](MemorySnapshot& snapshot) { changes.push_back(std::move(snapshot)); });

    auto first = bytes(8);
    first.storage = 11;
    first.accesses = {7, 5, 5, 7, 9};
    first.capture = 3;
    auto aid = allocate(memory, first);
    check(memory.lookup(0, 0, 11) == aid, "storage identity");
    check(memory.block(aid)->accesses == std::vector<Id>{5, 7, 9}, "unique release tokens");
    expect<std::invalid_argument>([&] { group(memory, {first}); });
    check(!memory.release(aid, 1) && changes.back().delayed == std::vector{aid}, "delayed");
    check(!memory.release(aid, 1) && changes.size() == 2, "duplicate owner release");
    check(!memory.cancel(aid, 2, 5) && !memory.cancel(aid, 2, 7), "alias cancellation");
    check(changes.size() == 2, "partial cancellation published a snapshot");
    check(!memory.cancel(aid, 2, 7), "unread cancellation");
    check(memory.block(aid)->accesses == std::vector<Id>{5, 9}, "last live alias");
    check(!memory.release(aid, 3, 5) && !memory.release(aid, 3, 5), "double delivery");
    check(!memory.release(aid, 3, NO_ID, 4) && !memory.release(aid, 3, NO_ID, 3), "capture");
    check(memory.block(aid)->accesses == std::vector<Id>{9}, "remaining reader");

    Memory trial = memory;
    trial.limit(0, 0, 7);
    check(trial.release(aid, 4, 9), "sandbox release");
    check(group(trial, {bytes(8)}).reason == "physical", "sandbox limit");
    check(changes.size() == 5 && memory.block(aid), "sandbox changed parent");
    auto wait = group(memory, {bytes(8)}, 4);
    check(wait.status == "WAIT" && wait.holders == std::vector{aid}, "holder");
    check(wait == group(memory, {bytes(8)}, 4), "equal wait details");
    check(wait != group(memory, {bytes(8)}, 5), "snapshot time");
    check(memory.release(aid, 5, 9), "reader completion");
    check(!memory.lookup(0, 0, 11), "retired storage");
    auto second = allocate(memory, first, 5);
    check(!memory.release(aid, 5) && memory.lookup(0, 0, 11) == second, "late delivery");
    check(changes.size() == 7 && changes[5].total == 0 && changes[6].total == 8, "reuse order");
    check(changes[5].time_ns == 5 && changes[6].time_ns == 5, "same-tick reuse");
    check(memory.peak(0, 0) == 8 && second.generation == 2, "same-tick accounting");
    check(changes.front().blocks.at(0).allocation == aid && changes.front().blocks[0].owner
          && changes.front().blocks[0].accesses == std::vector<Id>{5, 7, 9},
          "deferred snapshot must retain original owner and accesses");
    std::cout << "lifecycle snapshots=" << changes.size() << " generations=" << second.generation
              << " reuse_ns=" << changes.back().time_ns << " peak=" << memory.peak(0, 0) << '\n';
}

void boundary() {
    for (Id capacity : {44031, 44032}) {
        Budget budget;
        Memory memory(budget);
        memory.domain(0, 0, capacity);
        memory.pool(0, 0, 0, {.ideal = true});
        group(memory, {bytes(8192, 0, 1), bytes(1024)});
        auto before = memory.snapshot(0, 0);
        check(before.requested == 9216 && before.blocks.front().size == 1024, "initial weights");
        auto result = group(memory, {bytes(32768), bytes(2048, 0, 1)}, 7);
        if (capacity == 44031) {
            check(result.status == "FAILED" && result.reason == "physical", "one byte below");
            check(result.actual->total == 41984 && result.actual->time_ns == 7, "tentative snapshot");
            check(result.holders.size() == 2 && result.required == 2048, "committed holders");
            check(memory.snapshot(0, 0) == before && memory.peak(0, 0) == 9216, "atomic input");
        } else {
            check(result.status == "START" && memory.peak(0, 0) == capacity, "exact capacity");
            check(memory.peak_time(0, 0) == 7, "peak time");
        }
        std::cout << "capacity=" << capacity << " status=" << result.status
                  << " peak=" << memory.peak(0, 0) << '\n';
    }
}

void fragmentation() {
    Budget budget;
    Memory memory(budget);
    memory.domain(0, 0, 12288);
    memory.pool(0, 0, 0, {.minimum = 12288});
    auto ids = group(memory, {bytes(4096), bytes(4096, 0, 1), bytes(4096, 0, 2)}).allocations;
    memory.release(ids[0], 1);
    memory.release(ids[2], 1);
    auto failure = group(memory, {bytes(6144)});
    check(failure.reason == "fragmentation" && failure.actual->maximum == 4096, "two holes");
    check(failure.actual->pools[0].free == 8192 && failure.holders == std::vector{ids[1]}, "free sum");
    memory.release(ids[1], 2);
    check(memory.snapshot(0, 0).maximum == 12288, "coalescing");
    auto current = allocate(memory, bytes(6144), 2);
    check(current == Allocation{0, 0, 0, 0, 0, 4}, "address reused");
    check(!memory.release(ids[0], 2) && memory.block(current), "stale generation");
    std::cout << failure.reason << " max=" << failure.actual->maximum
              << " reused_generation=" << current.generation << '\n';
}

void pressure() {
    Budget budget;
    Memory memory(budget);
    memory.domain(0, 0, 80, 8, 40, 4);
    memory.pool(0, 0, 0, {.align = 4, .split = 5, .growth = 8, .minimum = 12, .quota = 32, .pinned = true});
    memory.pool(0, 0, 1, {.ideal = true});
    auto pinned = allocate(memory, bytes(13));
    auto other = allocate(memory, bytes(28, 1));
    auto outside = bytes(4);
    outside.outside = true;
    auto host = allocate(memory, outside);
    auto snapshot = memory.snapshot(0, 0);
    check(snapshot.in_use == 44 && snapshot.requested == 41 && snapshot.reserved == 44, "alignment");
    check(snapshot.pinned == 24 && snapshot.outside == 12 && snapshot.total == 56, "pinned subset");
    auto fail = group(memory, {bytes(17)});
    check(fail.reason == "pinned" && fail.holders == std::vector{pinned, host}, "pinned pressure");
    check(memory.release(host, 0) && memory.release(other, 0), "external release");
    auto second = allocate(memory, bytes(9));
    check(group(memory, {bytes(1)}).reason == "pinned", "pressure order");
    auto limit = group(memory, {bytes(41, 1)});
    check(limit.reason == "physical" && limit.holders == std::vector{pinned, second}, "physical pressure");
    check(memory.pinned_peak(0, 0) == 36 && memory.live_peak(0, 0) == 56, "usage peaks");
    memory.release(second, 1);
    memory.release(pinned, 1);
    check(memory.trim(0, 0, 0, 1) == std::vector<Id>{0, 3}, "explicit trim");
    check(memory.snapshot(0, 0).pinned == 4, "trim pinned");
    memory.pool(0, 0, 2, {.quota = 8});
    auto item = allocate(memory, bytes(8, 2));
    auto quota = group(memory, {bytes(1, 2)});
    check(quota.reason == "quota" && quota.holders == std::vector{item}, "quota");
    std::cout << "pressure=" << fail.reason << ',' << quota.reason << ',' << limit.reason
              << " live_peak=" << memory.live_peak(0, 0) << " pinned_peak=" << memory.pinned_peak(0, 0) << '\n';
}

void rollback() {
    Budget budget;
    Memory memory(budget);
    memory.domain(0, 0, 24);
    memory.domain(1, 0, 1);
    memory.pool(1, 0, 0, {.ideal = true});
    memory.pool(0, 0, 0, {.return_empty = true, .transferable = true});
    memory.pool(0, 0, 1, {.return_empty = true});
    memory.pool(0, 0, 2, {.minimum = 8});
    auto held = group(memory, {bytes(8, 1), bytes(8), bytes(2, 2)}).allocations;
    memory.release(held[0], 1);
    memory.release(held[1], 1);
    auto before = memory.snapshot(0, 0);
    Memory limited = memory;
    limited.limit(0, 0, 16);
    check(group(limited, {bytes(4)}).reason == "physical", "reserved hole bypassed limit");
    auto remote = bytes(2);
    remote.device = 1;
    std::array requests{remote, bytes(3, 2), bytes(16, 1)};
    std::vector<Id> order;
    memory.observe([&](auto& snap) { order.push_back(snap.device); });
    auto commit = [&] { order.push_back(9); };
    auto failure = memory.reserve_group(requests, true, 3, commit);
    check(failure.status == "FALLBACK" && failure.reason == "physical", "prefetch");
    check(failure.returns.empty() && failure.allocations.empty(), "no partial results");
    check(memory.snapshot(0, 0) == before && order.empty(), "eviction and split rollback");
    memory.check_indices();
    requests.front().size = 1;
    expect<std::logic_error>([&] {
        memory.reserve_group(requests, false, 4, [] { throw std::logic_error("slots"); });
    });
    check(memory.snapshot(0, 0) == before && order.empty(), "slot failure rollback");
    check(memory.snapshot(1, 0).generation == 0 && memory.peak(1, 0) == 0, "second domain rollback");
    auto ok = memory.reserve_group(requests, false, 4, commit);
    check(order == std::vector<Id>{9, 0, 1}, "publish order");
    check(ok.returns == std::vector<std::array<Id, 4>>{{0, 0, 1, 1}, {0, 0, 0, 0}}, "return order");
    check(ok.allocations[0] == Allocation{0, 0, 1, 3, 0, 4}, "next segment and generation");
    check(memory.block(ok.allocations[1])->size == 3, "split");
    check(group(memory, {bytes(0, 1), bytes(0, 3)}).status == "PENDING", "missing pool");
    check(order.size() == 3, "missing pool committed");
    std::cout << "rollback entries=" << memory.stats().rollback_entries
              << " evictions=" << memory.stats().evictions << " callback_order=9,0,1\n";
}

void scaling(Id count) {
    Budget budget;
    Memory memory(budget);
    memory.domain(0, 0, count * 64);
    memory.pool(0, 0, 0, {.minimum = 64});
    std::vector<MemoryRequest> requests;
    for (Id i = 0; i < count; ++i) {
        Id length = 16 + (i * 23) % 17;
        requests.push_back(bytes(length, 0, 2*i));
        requests.push_back(bytes(64 - length, 0, 2*i+1));
    }
    auto result = memory.reserve_group(requests);
    check(result.status == "START", "scale group");
    for (Id i = 0; i < count; ++i) memory.release(result.allocations[2*i], 1);
    auto before = memory.snapshot(0, 0);
    check(before.segments.size() == count, "segment count");
    auto rollback = group(memory, {bytes(8), bytes(64, 0, 1)});
    check(rollback.status == "FAILED" && memory.snapshot(0, 0) == before, "split rollback");
    Id visits = 0, max_steps = 0;
    for (Id size = 1; size <= 32; ++size) {
        std::array<Id, 3> expected{NO_ID, NO_ID, NO_ID};
        for (auto& row : before.segments) {
            for (auto [offset, length] : row.free) {
                ++visits;
                if (length >= size) expected = std::min(expected, {length, row.segment, offset});
            }
        }
        auto stats = memory.stats();
        auto id = allocate(memory, bytes(size));
        Id steps = memory.stats().comparisons - stats.comparisons;
        max_steps = std::max(steps, max_steps);
        check(steps && steps <= Id{2} * std::bit_width(count), "red-black height");
        check(id.segment == expected[1] && id.block == expected[2], "exhaustive minimum");
        memory.release(id, 2);
        memory.check_indices();
        check(memory.snapshot(0, 0).segments == before.segments, "release reversal");
    }
    std::cout << "holes=" << count << " group=" << requests.size() << " searches=32"
              << " max_steps=" << max_steps << " height_bound=" << 2 * std::bit_width(count)
              << " exhaustive=" << visits << " holders=" << memory.stats().holder_visits
              << " snapshot_fragments=" << memory.stats().snapshot_fragments << '\n';
}

void guards() {
    Budget budget;
    Memory memory(budget);
    memory.domain(0, 0, NO_ID);
    memory.pool(0, 0, 0, {.align = 8});
    memory.pool(0, 0, 1, {.ideal = true});
    auto before = memory.snapshot(0, 0);
    expect<std::invalid_argument>([&] { group(memory, {bytes(9), bytes(1)}); });
    expect<std::overflow_error>([&] { group(memory, {bytes(9), bytes(NO_ID, 0, 1)}); });
    MemoryRequest large = bytes(2, 1);
    large.accesses.resize(32768);
    budget.limit = 1;
    expect<costmodel::columns::MemoryLimit>([&] { group(memory, {large}); });
    budget.limit = NO_ID;
    check(memory.snapshot(0, 0) == before, "guard rollback");
    allocate(memory, bytes(NO_ID, 1));
    check(group(memory, {bytes(1, 1)}).reason == "physical", "physical sum overflow");
    std::cout << "guards=duplicate,alignment,workspace,pressure\n";
}

}  // namespace

int main() {
    lifecycle();
    boundary();
    fragmentation();
    pressure();
    rollback();
    guards();
    for (Id holes : {64, 128, 256}) scaling(holes);
}
