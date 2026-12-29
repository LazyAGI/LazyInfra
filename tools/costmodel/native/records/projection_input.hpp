#pragma once

#include "simulation/execution.hpp"
#include "records/facts.hpp"
#include "simulation/physics.hpp"
#include "records/records.hpp"

namespace costmodel::sim {

using columns::Value;
using records::Builder;
using Ids = std::vector<Id>;
using Pair = std::pair<Id, Id>;
using Pairs = std::vector<Pair>;
using Slots = std::map<Id, Id>;
using LinesByDevice = std::map<Id, std::set<Id>>;

struct Line {
    Allocation allocation;
    Id version, offset;
    auto operator<=>(const Line&) const = default;
};

struct ActiveState {
    Id row, qualified, start, ready;
    bool submitted, bound, fallback;
    const InFlight* flight;
    const Progress* progress;
    Ids missing;
};

struct Claim {
    boost::container::small_vector<Placement, 1> placements;
    std::vector<MemoryRequest> memory;
};
struct HeldState {
    Id owner, qualified, ready;
    bool trial, leased;
    const Claim* claim;
};
struct QueueState {
    Id frame;
    const Slots& positions;
    const std::map<Pair, Id>& cursors;
    const std::map<Pair, Id>& by_thread;
};
// The executor stays suspended throughout encoding. Borrow its live tables.
struct Snapshot {
    const std::map<Id, std::vector<Line>>& cache;
    const LinesByDevice& used;
    const Arbiter& arbiter;
    std::vector<ActiveState> active;
    std::vector<MemorySnapshot> pools;
    Slots slots, timers;
    std::vector<QueueState> queues;
    std::vector<HeldState> held;
};

struct Waits {
    const Ids& order;
    const std::map<Id, Ids>& edges;
    const std::set<Id>& pending_host;
};

// Port maps, bound instructions and messages are independent projections.
// Most physical events only need the scalar fields and instance.
enum class RowPart { core, ports, binding, transfer, pending };

struct RowInfo {
    Id frame, rank, profile, slot, stream, receiver;
    int64_t priority;
    Value key, member, instance, options, attributes, phase, stage, kind, physical;
    Value bound, ports, grid, transfer, publications, missing;
    std::span<const Id> group;
    std::span<const SlotNeed> slots;
};
struct UpdateInfo {
    FrameKey key;
    Value terminals, controls, lag, overflow, mesh;
    std::vector<std::pair<Id, Value>> posts;
};

struct Metadata {
    Id size, templates;
    bool multi, isolated, local, empty_boundary, summary;
    Recording recording;
    Value plan, source, work, sequence, sequence_key, slots, ranks, capacities, machines, unmatched;
    std::set<Pair> ideal;
    std::vector<MemorySnapshot> initial;
};

// All views are borrowed for the duration of a projection call. The source
// constructs generated identifiers in the caller's dictionary on demand.
struct ProjectionInput {
    Metadata meta;
    virtual ~ProjectionInput() = default;
    virtual Value symbol(Id id) const = 0;
    virtual Value port(Id id) const = 0;
    virtual std::span<const Port> registered_ports(Id) const { return {}; }
    virtual Id cancellation_order(Id) const { return NO_ID; }
    virtual Value execution(Builder&, Id row) const = 0;
    virtual Value signal(Builder&, Id id) const = 0;
    virtual Value storage(Builder&, Id id) const = 0;
    virtual Id acquire(Id storage) const = 0;
    virtual Value services(Id index) const = 0;
    virtual Value error(Builder&, Id index, Id row) const = 0;
    virtual RowInfo row(Builder&, Id row) const = 0;
    virtual RowInfo read(Builder& b, Id id, RowPart) const { return row(b,id); }
    virtual Value delivery(Builder& b, Id, Id token) const { return signal(b,token); }
    virtual UpdateInfo frame(Builder&, Id frame, bool posts = false) const = 0;
};

struct Totals {
    Id starts, resident;
    Slots sm;
    std::map<std::tuple<Id,Id,Id>,Id> first;
    std::map<Id, Exact> utilization;
    std::map<Id, Meter> exposure;
    std::vector<std::string> tags;
    Ids path;
    Pairs waits;
};

}  // namespace costmodel::sim
