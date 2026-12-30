#pragma once

#include <deque>
#include <numeric>

#include "records/projection_input.hpp"
#include "records/record_values.hpp"

namespace costmodel::sim {

struct Access { bool write; Id storage, version, offset; };
struct Cache {
    Id partition, capacity;
    std::vector<Access> accesses;
};
struct Variant {
    Id index, error;
    std::vector<Step> steps;
};

// One service per profile. Only concretely different alternatives need
// another slot, regardless of how many periods the sequence executes.
struct Profile {
    Value fields, options, inputs, publications;
    bool missing = false, cold = false, once = false;
    Id extra = 0, bind_error = NO_ID, request_error = NO_ID;
    Id host_error = NO_ID, publish_error = NO_ID;
    std::vector<SlotNeed> slots, shared;
    std::optional<Grid> grid;
    std::map<Pair, Variant> variants;
    Ids activity;
};

// The frontier owns only live submissions and lookahead. Cold, completed
// and as-yet unseen launches do not keep a Task or an execution object.
struct Launch {
    Task task{0, 0};
    const Profile* profile = nullptr;
    Id frame, thread, lane, slot, submitted, started, cost;
    Id cursor = NO_ID, serial = 0;
    bool bitmap = false, persistent = false;
    Ids group, host, host_timers, parents, unretain, invalidate;
    Pairs gates;
    std::vector<Port> ports;
    std::optional<Fetch> fetch;
    std::optional<Cache> cache;
    Id qualified = NO_ID, registered = NO_ID, start = NO_ID, tail = NO_ID;
    bool fetch_ready = false, issued = false, bound = false, fallback = false, trial = false;
    bool host_blocked = false, device_blocked = false;
    std::vector<Line> lines;
};

struct Timer { Id signal, delay; Ids trim; };
struct Queue {
    Id thread;
    columns::Slice order;
    Id cursor = 0;
    bool busy = false;
};
struct Attempt {
    Id remaining = 0;
    bool done = false;
    Ids terminals, skipped;
    std::vector<Queue> queues;
    std::vector<Timer> timers;
    Slots positions;
    std::map<Pair, Id> cursors, by_thread;
};

struct Window {
    Id period = 0, stable = 0, timed = 0, cap = 0;
    Exact spread;
    Id end = 0, first = 0, consecutive = 0;
    std::deque<Id> lengths;
    std::string selected;
    bool observe(Id number, Id now, std::string state);
};

std::string normalize(Budget& budget, Value boundary, Id index);

struct Pool {
    Id device, domain, capacity, fixed, pinned, fixed_pinned, limit;
    std::map<Id, PoolPolicy> policies;
};
struct Hardware {
    std::map<Id, Device> devices;
    std::vector<Pool> pools;
    std::map<Id, columns::Costs> costs;
    Slots limits;
    Demands capacities, loads;
    std::vector<Calibration> calibrations;
    std::map<Id, std::vector<Line>> cache;
    Id staging = NO_ID;
    bool strict;
};

struct Less {
    bool operator()(Value a, Value b) const { return records::less(a, b); }
};

struct SymbolLess {
    bool operator()(Value a, Value b) const { return records::compare(a, b, true) < 0; }
};

class Input final : public ProjectionInput {
    Budget& budget_;
    Builder names_;
    std::vector<Value> symbols_;
    std::map<Value, Id, SymbolLess> ids_, external_ids_;
    std::vector<Value> externals_;
    std::map<Pair, Ids> groups_;
    std::set<Pair> joint_;
    std::map<Id, Value> fetches_;
    std::map<Id, Id> messages_;
    std::map<Id, Value> final_;
    std::vector<Value> outputs_;
    columns::Dense order_, inverse_, named_, producer_, positions_;
    columns::Dense instruction_index_, storage_index_;
    std::map<Id, Ids> acquisitions_;
    std::map<Id, std::vector<Ids>> streams_;
    std::map<Pair, Id> lanes_;
    std::map<Pair, Pair> domains_;
    std::map<Id, Ids> hosts_;
    std::map<Id, Id> threads_;
    Id host_slot(Id index) const;
    std::vector<Queue> queues_;
    std::set<Id> initial_;
    std::vector<Id> kinds_;
    bool formula_ = false;
    Id default_signal_, device_, default_, stream_, external_start_, finished_, pause_, started_;
    Value objects_;
    void index_plan();
    void index_outputs();
    void index_storage();
    std::optional<Value> channel_output(Id i, Value key) const;
    Id timer_signal(Id frame, Value name);
    Id find_signal(Id frame, Value signal) const;
    Id named(Id frame, Id ordinal, Value output) const;
    Id intern(Value value);
    Id external(Value value);
    Id ordinal(Value key) const;
    Id storage_id(Id frame, Value key) const;
    Id release(Id row) const;
    MemoryRequest request(Id frame, Id index, bool initial) const;
    void message(Id row, Task& task, Builder* builder = nullptr, Value* transfer = nullptr) const;
    Value instruction(Builder& b, Id i) const;
    Value instance(Builder& b, Id row, Value key) const;
    Value bound(Builder& b, Id id, Value eid, Value attr) const;
    Value output(Builder& b, Id row, Value descriptor) const;

public:
    ExecutionPlan plan;
    Sequence sequence;
    Hardware hardware;
    Window window;
    std::shared_ptr<const columns::Values> imported;
    Value doc;
    std::vector<Profile> profiles;
    std::map<Pair, Id> alternatives;
    std::vector<std::string> tags;
    std::string observation;
    Id wall_seconds = 0, rss_bytes = 0;
    std::function<bool(bool)> budget_exhausted;
    bool fixed, local, window_failure, full_rates, profiling;
    // The original stage accounting and private-depth rule are run options.
    // Detailed IDs can still be requested for the same computation.
    bool stage_totals = false;
    bool static_edges = false, ideal_versions = false;
    Id cancel_signal, memory_key;
    std::map<Resource,Id> resource_order;
    std::unordered_map<Id,Id> by_issuer;
    SignalMemory launch_memory{budget_, "simulation.frontier"};
    std::pmr::unsynchronized_pool_resource launch_pool{SignalMemory::node_pool(), &launch_memory};
    std::pmr::unordered_map<Id, Launch> frontier{&launch_pool};
    std::vector<MemoryRequest> initial;
    std::map<Pair, Id> lane_tails;
    std::map<Id, Id> bridges;
    std::map<Id, std::vector<Ids>>& streams() { return streams_; }

    explicit Input(Budget& budget) : budget_(budget), names_(budget) {}
    void index();
    Id n() const { return plan.rows->size(); }
    Id storage_width() const { return formula_ ? n() : objects_.size(); }
    Id size() const { return meta.size; }
    const columns::BaseRows& base() const { return *plan.rows->base; }
    Id id(Id frame, Id i) const { return frame*n() + (inverse_.size() ? inverse_[i] : i); }
    Id index(Id id) const { return order_.size() ? order_[id%n()] : id%n(); }
    Id frame_of(Id id) const { return id/n(); }
    const Profile& profile(Id row) const;
    Id publication(Id signal) const;
    Id output_port(Id row, Id signal) const {
        return meta.summary ? 0 : (signal-size())/sequence.size()-named_[index(row)];
    }
    Id producer(Id signal) const {
        return !meta.summary && signal >= finished_ && signal < pause_ ? signal - finished_ : publication(signal);
    }
    void retire(Id frame, Dependencies&, const Slots& tails);
    Id completion(Id id) const { return release(id); }
    Id submission(Id signal) const {
        return signal >= default_signal_ && signal-default_signal_ < size()
               ? signal - default_signal_ : NO_ID;
    }
    Id rank(Id row) const { return base().rank[index(row)]; }
    std::map<Id, Id> observation_devices() const;
    Id memory_domain() const { return device_; }
    Id memory_pool() const { return default_; }
    MemoryRequest direct(Id i) const;
    void attempt(Id frame, Attempt&);
    void launch(Id id, Launch&);
    void ports(Id id, Launch& launch);
    void attach(Launch&, Id tail);
    Value symbol(Id id) const override { return symbols_.at(id); }
    Value port(Id id) const override { return names_.at(id); }
    std::span<const Port> registered_ports(Id row) const override { return frontier.at(row).ports; }
    Id cancellation_order(Id row) const override {
        // The compact run uses frame and original row, even when the
        // requested detail level also materializes typed execution IDs.
        return stage_totals ? frame_of(row)*n()+index(row) : NO_ID;
    }
    Value execution(Builder&, Id row) const override;
    Value signal(Builder&, Id id) const override;
    Value storage(Builder&, Id id) const override;
    Id acquire(Id storage) const override;
    Value services(Id i) const override { return doc.get("services").item(i); }
    Value error(Builder&, Id i, Id row) const override;
    RowInfo row(Builder& b, Id id) const override { return read(b,id,RowPart::pending); }
    RowInfo read(Builder&, Id id, RowPart part) const override;
    Value delivery(Builder&, Id port, Id token) const override;
    Value published_terminal(Builder&, Id row, Id signal) const;
    UpdateInfo frame(Builder&, Id frame, bool posts) const override;
};

struct Metrics {
    ClockStats clock;
    ActionProfile actions;
    DependencyStats dependencies;
    RateStats rates;
    Id wide, bits, wide_ns, changes;
};

using Stop = std::function<bool(Value)>;
records::Handle execute(Budget&, Input&, Metrics&, Stop);

}  // namespace costmodel::sim
