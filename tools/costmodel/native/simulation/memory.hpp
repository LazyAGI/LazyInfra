#pragma once

#include <boost/container/small_vector.hpp>
#include <compare>
#include <functional>
#include <string>

#include "simulation/clock.hpp"

namespace costmodel::sim {

struct PoolPolicy {
    Id align = 1, split = 1, growth = 1, minimum = 1, quota = NO_ID;
    bool blocking = false, return_empty = false, transferable = false;
    bool pinned = false, ideal = false;
    bool operator==(const PoolPolicy&) const = default;
};

struct MemoryRequest {
    Id size, device = 0, domain = 0, pool = 0, ordinal = 0, storage = NO_ID, kind = 0;
    std::vector<Id> accesses;
    bool owner = true;
    Id capture = NO_ID;
    bool outside = false;
    auto location() const { return std::array{device, domain, pool, ordinal}; }
};

struct Allocation {
    Id device, domain, pool, segment, block, generation;
    auto operator<=>(const Allocation&) const = default;
};

struct Block {
    Allocation allocation;
    Id requested, size, storage, kind;
    std::vector<Id> accesses;
    bool owner;
    Id capture;
    bool outside;
    bool operator==(const Block&) const = default;
};

struct PoolSnapshot {
    Id pool, reserved, free, in_use, maximum;
    bool operator==(const PoolSnapshot&) const = default;
};

struct SegmentSnapshot {
    Id segment, pool, size;
    std::vector<std::pair<Id, Id>> free;
    bool operator==(const SegmentSnapshot&) const = default;
};

// Rows follow the original key order. The caller associates its active leases
// with each snapshot, including the new leases on a successful group.
struct MemorySnapshot {
    Id time_ns, device, domain, reserved, in_use, requested, outside, total, pinned;
    Id maximum, generation;
    std::vector<PoolSnapshot> pools;
    std::vector<SegmentSnapshot> segments;
    std::vector<Block> blocks;
    std::vector<Allocation> delayed;
    bool operator==(const MemorySnapshot&) const = default;
};

struct Reservation {
    std::string status;
    boost::container::small_vector<Allocation, 1> allocations;
    std::string reason;
    std::vector<Allocation> holders;
    std::array<Id, 4> location{};
    Id required = 0;
    std::shared_ptr<const MemorySnapshot> actual;
    std::vector<std::array<Id, 4>> returns;
    bool operator==(const Reservation&) const;
};

struct MemoryStats {
    Id searches = 0, comparisons = 0, max_steps = 0, evictions = 0;
    Id rollback_entries = 0, holder_visits = 0, snapshot_fragments = 0;
};

// Static drains have one ideal allocation identity per producer. Accounting,
// capacity tests and transaction order still belong to Memory.
struct IdealVersions {
    virtual bool live(Id row) const = 0;
    virtual void describe_live(MemorySnapshot&) const = 0;
    virtual void describe_block(MemorySnapshot&, Id row, const Allocation&) const = 0;
};

class Memory {
    struct State;
    std::unique_ptr<State> state_;
public:
    explicit Memory(Budget&);
    // A prefetch trial owns a deep copy without observers.
    Memory(const Memory&);
    Memory& operator=(const Memory&);
    Memory(Memory&&) noexcept;
    Memory& operator=(Memory&&) noexcept;
    ~Memory();

    void domain(Id device, Id domain, Id capacity, Id fixed = 0, Id pinned = NO_ID,
                Id fixed_pinned = 0);
    void pool(Id device, Id domain, Id pool, const PoolPolicy&);
    void ideal_versions(const IdealVersions&);
    void release_ideal(const Allocation&, Id bytes);
    void limit(Id device, Id domain, Id capacity);
    Reservation reserve_group(std::span<const MemoryRequest>, bool prefetch = false, Id time_ns = 0,
                              std::function<void()> commit_slots = {});
    bool release(const Allocation&, Id time_ns, Id access = NO_ID, Id capture = NO_ID);
    // Cancel one unread port. A published signal releases all its alias ports.
    bool cancel(const Allocation&, Id time_ns, Id access);
    std::vector<Id> trim(Id device, Id domain, Id pool, Id time_ns);
    const Block* block(const Allocation&) const;
    std::optional<Allocation> lookup(Id device, Id domain, Id storage) const;

    Id peak(Id device, Id domain) const;
    Id pinned_peak(Id device, Id domain) const;
    Id live_peak(Id device, Id domain) const;
    Id peak_time(Id device, Id domain) const;
    MemorySnapshot snapshot(Id device, Id domain, Id time_ns = 0) const;
    // Each callback receives its own snapshot and may move it into a queue.
    void observe(std::function<void(MemorySnapshot&)>);
    MemoryStats stats() const;
#ifdef COSTMODEL_CHECK_INDICES
    void check_indices() const;
#endif
};

}  // namespace costmodel::sim
