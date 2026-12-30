#pragma once

#include <map>
#include <memory_resource>
#include <string>
#include <unordered_map>

#include "simulation/clock.hpp"
#include "simulation/memory.hpp"

namespace costmodel::sim {

// Block, SM and kernel limits use the same order throughout.
enum Footprint { threads, warps, registers, shared, blocks, fields };
using Usage = std::array<Id, fields>;
constexpr Usage unlimited{NO_ID, NO_ID, NO_ID, NO_ID, NO_ID};

struct Device {
    Id count, warp_width, register_unit, shared_unit;
    bool per_warp;
    Usage sm_limits, block_limits = unlimited;
};

struct Grid {
    Id device, remaining, threads, registers = 0, shared = 0;
    Id first = 0, sm_count = NO_ID, grid_peak = NO_ID;
    bool cooperative = false, exclusive = false;
    Usage limits = unlimited;
    std::vector<Id> calibrated;
    bool whole_work = false, uniform_cta = false;
};

struct Placement {
    Id device, first, issued;
    Usage usage;
    boost::container::small_vector<Id, 8> positions;
    Id wave_capacity = 0;
    bool operator==(const Placement&) const = default;
};

struct SlotNeed {
    Id resource, amount;
};

struct Request {
    Id key;
    std::vector<SlotNeed> slots;
    std::vector<Grid> grids;
    std::vector<MemoryRequest> memory;
    bool prefetch = false;

    // Repeated claims within a joint request are summed in first-seen order.
    void claim(Id resource, Id amount);
};

enum class ResourceClass { slot, grid, memory };
struct Resource {
    ResourceClass kind;
    Id id;
    auto operator<=>(const Resource&) const = default;
};

struct Admission {
    std::string status = "START", reason;
    Resource resource{ResourceClass::slot, NO_ID};
    std::vector<Id> owners;
    boost::container::small_vector<Placement, 1> placements;
    std::optional<Reservation> reservation;
    Id actual = NO_ID, required = NO_ID;

    bool started() const { return status == "START"; }
    bool fail(std::string state, std::string why, Resource conflict,
              Id value = NO_ID, Id needed = NO_ID);
};

struct LeaseStats {
    Id links = 0, unlinks = 0, scans = 0;
};

// Known memberships are removed through back-links. The linked lists only
// need enumeration to report a blocked request, in original key order.
class Arbiter {
    struct Link {
        Id owner, prev, next;
        Resource resource;
        Id amount;
    };
    struct Hold {
        boost::container::small_vector<Id, 2> links;
        std::pmr::vector<Placement> placements;
    };
    struct Slot {
        Id head = NO_ID, limit = 0, free = 0;
    };
    struct Machine {
        Device spec;
        Slot owners;
        std::vector<Usage> lanes;
        Id busy = 0, last = 0, integral = 0;
        void change(Id now, const Placement& placement, bool release);
    };

    Budget& budget_;
    std::vector<Link> links_;
    struct Lane { Id free, id; };
    std::vector<Lane> available_;
    Id free_link_ = NO_ID;
    std::pmr::unordered_map<Id, Hold> held_;
    std::unordered_map<Id, Slot> slots_;
    std::unordered_map<Id, Machine> devices_;

    Slot& slot(Resource resource);
    void attach(Resource resource, Id owner, Id amount, Hold& hold);
    bool blocked(Admission& result, Resource conflict);
    bool place(Admission& result, const Grid& grid, std::vector<Usage>* staged);
    bool attempt(Admission& result, const Request& request, Id now);

public:
    Memory memory;
    LeaseStats stats;
    std::vector<Resource> released;

    explicit Arbiter(Budget& budget, std::pmr::memory_resource* arena = std::pmr::get_default_resource())
        : budget_(budget), held_(arena), memory(budget) {}
    void capacity(Id resource, Id count);
    void device(Id id, const Device& spec);
    Id free(Id id) const { return slots_.at(id).free; }
    bool held(Id key) const { return held_.contains(key); }
    Id busy(Id id) const { return devices_.at(id).busy; }
    // Snapshot adapters supply the original resource order. Only the requested
    // slot or device is read, independently of the number of active owners.
    std::span<const Usage> lanes(Id id) const { return devices_.at(id).lanes; }
    std::vector<Id> owners(Resource resource);
    Id sm_time(Id id, Id now) const;
    Admission admit(const Request& request, Id now);
    void release(Id key, Id now);
};

}  // namespace costmodel::sim
