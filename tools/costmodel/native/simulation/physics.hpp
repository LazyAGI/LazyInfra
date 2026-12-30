#pragma once

#include <unordered_set>

#include "simulation/arbiter.hpp"
#include "simulation/dispatch.hpp"
#include "simulation/rates.hpp"

namespace costmodel::sim {

enum class Part { wait, launch, body, tail, record, save, restore };
enum class Event {
    ready, blocked, fallback, reserve, allocate, release, lease, release_lease,
    transfer, start, phase, pause, saved, restore, resumed, receive, finish,
    publish, wake, estimate, stale, interval, residency
};

struct Step {
    Part part;
    Exact duration;
    Service service;
};

struct Pause {
    Id signal, at, save, restore;
    bool armed = false;
};

struct Fetch {
    Id trigger;
    std::vector<Id> demand;
    bool host = false, idle = false;
};

struct Probe {
    Request request;
    std::vector<Id> release;
    bool resolved = true;
};

// Probe each mandatory group independently against the same hypothetical
// prefetch. Limits are the physical domain capacities less the reserve.
struct Guard {
    std::vector<Probe> probes;
    std::map<std::pair<Id, Id>, Id> limits;
    Id staging_bytes = NO_ID;
};

struct Message {
    Id key, sender, receiver, payload, wire;
    Id safe = NO_ID, readable = NO_ID;
    bool operator==(const Message&) const = default;
};

class Messages {
    SignalMemory backing_;
    std::pmr::vector<uint8_t> state_{&backing_};
    std::pmr::unordered_map<Id, Message> pending_;

public:
    Id payload = 0, wire = 0, sent = 0, received = 0;
    explicit Messages(Budget& budget, std::pmr::memory_resource* arena = nullptr)
        : backing_(budget, "message.state"), pending_(arena ? arena : &backing_) {}
    bool sent_already(Id key) const { return key < state_.size() && state_[key]; }
    void send(Id row, const Message& channel, Id posted);
    const Message& pending(Id key) const;
    Message arrive(Id row, Id key);
};

// A bound instance, materialized only when a device request is eligible.
// Row is a storage coordinate. Key, member and signal are independent dense
// orderings of the original execution, arbitration and publication keys.
struct Task {
    Id row, rank;
    Id key = row, member = key;
    int64_t priority = 0;
    std::vector<SlotNeed> slots;
    std::optional<Grid> grid;
    std::vector<MemoryRequest> memory;
    std::vector<Step> steps;
    Id wait = 0, record = 0;
    bool barrier = false;
    std::vector<Id> outputs;
    Id lease_until = NO_ID;
    std::optional<Message> channel;
    Id posted = NO_ID, receive = NO_ID;
    std::optional<Pause> pause;
    std::vector<Id> activity;
    Id placement = 0;

    void contribute(Request& request) {
        for (auto slot : slots) request.claim(slot.resource, slot.amount);
        if (grid) {
            placement = request.grids.size();
            request.grids.push_back(*grid);
        }
        if (request.memory.empty()) request.memory = std::move(memory);
        else for (auto& item : memory) request.memory.push_back(std::move(item));
        memory.clear();
    }
};

struct Meter {
    // Rank-local label identifiers. Additional labels may be interned by the
    // caller. The distinction between fused and crossed uses launch identity.
    static constexpr Id compute = 0, comm = 1, copy = 2, wait = 3, launch = 4,
                        tail = 5, record = 6, save = 7, restore = 8;
    std::map<std::vector<Id>, Id> partition;
    Id crossed = 0, fused = 0, exposed = 0;
    void change(Id now, std::span<const Id> labels, bool entering);
    void flush(Id now);
private:
    std::map<Id, Id> counts_;
    std::vector<Id> labels_;
    Id paired_ = 0, last_ = 0;
};

struct UsageMeter {
    Exact capacity, consumed, available;
    Id last = 0;
    void flush(Arithmetic& math, Id now);
};

struct InFlight {
    Task task;
    Token token;
    Id lease, group = NO_ID, index = 0, issued = 0;
    bool next_wave = false, active = false;
    std::optional<Part> switching;
    Exact paused;
    Demands demands;
    std::vector<Step> wave_template;
    Part part() const { return switching ? *switching : task.steps.at(index).part; }
};

struct Observation {
    Id signal = NO_ID, port = NO_ID;
    const Admission* admission = nullptr;
    const Allocation* allocation = nullptr;
    const Message* message = nullptr;
    const Notice* notice = nullptr;
    const Interval* interval = nullptr;
    const Rate* rate = nullptr;
};

struct Halt {
    std::string status, reason;
    Id location;
    std::optional<Admission> admission{};
    std::vector<RateResult::Witness> work{};
};

// The frame driver supplies host submission, terminal policy, binding and
// recording. Both compact and detailed paths call the same Clock::run loop.
class Physics {
    struct Candidate {
        Request request;
        std::vector<Task> tasks;
        std::vector<Id> members;
        RequestOrder order;
        bool retry = false;
    };
    enum class Action { access, capture, lease };
    struct Callback { Action action; Allocation allocation; Id owner = NO_ID; };
    struct Joint {
        Id count;
        std::vector<Id> arrivals;
    };
    struct Lease { Id remaining; };

    Budget& budget_;
    bool intervals_;
    SignalMemory arena_{budget_, "physics.sparse"};
    std::pmr::unsynchronized_pool_resource pool_{SignalMemory::node_pool(), &arena_};
    RateResult changes_;
    std::vector<Candidate> requests_;
    std::vector<Id> instant_, finished_, signals_, ordered_;
    std::set<Id> seen_, fallback_;
    std::pmr::unordered_set<Id> timers_{&pool_};
    std::pmr::unordered_map<Id, InFlight> flights_{&pool_};
    std::pmr::unordered_set<Id> keys_{&pool_};
    std::pmr::unordered_map<Id, Joint> groups_{&pool_};
    std::pmr::unordered_map<Id, Lease> leases_{&pool_};
    std::pmr::unordered_map<Id, std::vector<Callback>> callbacks_{&pool_};
    std::pmr::unordered_map<Id, Id> pause_timers_{&pool_};
    std::pmr::unordered_set<Id> pending_timers_{&pool_};
    std::set<Allocation> staged_;
    std::pmr::map<Resource, std::vector<Id>> blocked_{&pool_};
    std::pmr::unordered_map<Id, Admission> waits_{&pool_};

    void prepare(Id row);
    enum class Mode { demand, trial, wait };
    Mode mode(Id row);
    void block(Id row, Admission decision);
    void retry_released();
    bool subscribe(Id signal, Callback callback);
    void apply(Id signal, const Callback& callback);
    void publish(Id signal);
    void hold(Candidate& candidate, const Admission& decision);
    void start(Candidate& candidate, const Admission& decision);
    void stages(InFlight& flight, const Admission& decision);
    void phase(InFlight& flight);
    void begin(InFlight& flight, const Exact& duration);
    void end(InFlight& flight);
    void pause(Id row);
    void restore(InFlight& flight);
    void settle(InFlight& flight);
    void settle_active();
    void signal(Id id);
    void complete();
    void next(InFlight& flight);
    void activity(const InFlight& flight, bool entering);
    void arm_pause(Task& task);
    bool earlier(Id left, Id right) const;

public:
    Clock clock;
    Dependencies deps;
    Arbiter arbiter;
    Rates rates;
    Messages messages;
    std::map<Id, Meter> meters;
    std::map<Id, UsageMeter> work;
    Id starts = 0, finishes = 0;

    Physics(Budget& budget, Id rows, bool intervals = false, bool full_rates = false,
            const columns::Plan* plan = nullptr, Id max_releases = 0, bool retain_stale = false,
            bool strict = true);
    virtual ~Physics() = default;
    const auto& flights() const { return flights_; }
    const auto& waits() const { return waits_; }
    void capacity(Id resource, const Exact& amount);
    virtual void track(const Reservation&, std::span<const MemoryRequest> = {});
    Admission guard(const Request& request, const Guard& checks);
    void timer(Id signal, Id due);
    void stale(const Notice& notice);
    void estimate();
    bool admit();
    bool instant();
    void advance(std::span<const Notice> notices);
    void flush();

    // Called by sim::run or the physical reactor, always on the same thread.
    virtual bool running() = 0;
    virtual bool stop() { return false; }
    virtual bool submit() { return false; }
    virtual bool boundary() { return false; }
    virtual void before_advance(Id) {}
    virtual void stall() { throw Halt{"PENDING", "unresolved", NO_ID}; }
    virtual void on_timer(Id) {}
    virtual void observe(Event, Id, Observation = {}) {}
    virtual Id resource_order(Resource resource) { return resource.id; }
    // Observers see committed state only, including nonterminal accesses.
    virtual void admitted(const Request&, const Admission&) {}
    virtual void retired(const Allocation&, Id, bool) {}
    virtual void returned(Id) {}
    virtual void settled(std::span<const Id>) {}
    virtual void before_admit(const Request&, bool) {}
    virtual void before_start(Id, const Admission*) {}
    virtual void after_start(Id) {}
    virtual bool bind(Id) { return true; }
    virtual std::span<const Id> group(Id) { return {}; }
    std::span<const Id> members(const Id& row) {
        auto peers = group(row);
        return peers.empty() ? std::span(&row,1) : peers;
    }
    const auto& leases() const { return leases_; }
    virtual Task describe(Id row) = 0;
    virtual void configure(Request&, std::span<const Task>) {}
    virtual const Fetch* fetch(Id) { return nullptr; }
    virtual Guard prefetch(const Request&) { return {}; }
    void apportion_grid(Task& task, const Admission& decision);
    virtual void lookup(Task&, const Admission&) {}
    virtual void released(Id) {}
};

}  // namespace costmodel::sim
