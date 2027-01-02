#pragma once

#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <string_view>

#include "planning/structure.hpp"
#include "simulation/engine.hpp"

namespace costmodel {
struct Prediction;
}

namespace costmodel::simulation {

using Big = boost::multiprecision::cpp_int;
using Amounts = std::vector<std::pair<Index, Exact>>;
using Key = std::pair<TimeNs, Index>;

struct Charge {
    Index resource;
    Exact amount;
    std::vector<Index> positions;
};

// Ordered slots then ordered services. Individual demand positions stay distinct.
struct Layout {
    std::vector<Charge> charges;
    size_t slots = 0;
};

struct Local {
    Index phase, work, binding;
    std::shared_ptr<const Layout> layout;
    std::vector<std::pair<Index, Index>> touch;  // (global allocation, uses)
};

struct Group {
    std::vector<Index> members, by_rank;
    Amounts need;
    Index coarse, exact;

    const auto& rank_order() const { return members.size() == 1 ? members : by_rank; }
};

struct GraphIndex {
    Graph source;
    planning::Structure shape;
    std::vector<Local> local;
    std::vector<Index> block, uses, endpoint;
    std::vector<Group> groups;  // indexed by minimum phase, non-roots empty
    std::vector<Amounts> lower;
    Index bindings = 0, demands = 0, max_events = 0;
};

struct Edge {
    Index phase;
    bool hard, wait;
};

struct Stream {
    Index rank, local, label;
    std::vector<Index> fifo;
};

struct Spec {
    Plan source;
    std::shared_ptr<const GraphIndex> index;
    std::vector<Stream> streams;
    std::vector<Index> stream, missing;
    std::vector<std::vector<Edge>> succ;
    Bytes workspace = 0;
};
Bytes workspace_bytes(const Spec&);
std::vector<Index> stream_order(const ExecutablePlan&);

struct Prepared {
    std::shared_ptr<const Spec> spec;
    std::string issue;
    bool reused = false;
};

std::vector<Prepared> prepare(std::span<const Plan> plans, bool cache, Prediction* stats);
std::string invalid(const planning::Invalid& error);

struct End {
    Status status;
    std::optional<TimeNs> step;
    std::vector<Bytes> peaks;
    std::string diagnostic;
};

inline End incomplete(std::string message) {
    return {Status::incomplete, {}, {}, std::move(message)};
}

std::string oom(const TimeNs& time, Index rank, Index group, Bytes live, const Big& add, Bytes capacity);
std::string blocked(const TimeNs& time, Index phase);

// Replay streams expected events through the same interface without storing a second timeline.
class Sink {
    std::vector<TimelineEvent>* output = nullptr;
    Receipt* receipt = nullptr;
    const BatchStorage* batch = nullptr;
    std::span<const TimelineEvent> actual;
    size_t cursor = 0;
    Index bound = 0;
    std::optional<std::pair<Index, std::string_view>> difference;

  public:
    Sink(std::vector<TimelineEvent>& events, Receipt* proof, const BatchStorage* storage = nullptr)
        : output(&events), receipt(proof), batch(storage) {}
    explicit Sink(std::span<const TimelineEvent> events) : actual(events) {}
    void set_bound(Index limit) { bound = limit; }
    void observe_head(Index group);
    void emit(const TimeNs& time, Index rank, Action action, const Exact& amount);
    void check(Status status) const;
};

// Read the highest occupied limb directly. Copying the numerator to measure
// it would allocate memory proportional to the very value being observed.
struct Widths {
    Index numerator = 0, denominator = 0, intermediate = 0, clock_product = 0;

    static Index bits(const Big::backend_type& value) {
        const auto last = value.size() - 1;
        const auto high = value.limbs()[last];
        return Index(last) * std::numeric_limits<decltype(high)>::digits + std::bit_width(high);
    }

    void observe(const Exact& value) {
        numerator = std::max(numerator, bits(value.backend().num()));
        denominator = std::max(denominator, bits(value.backend().denom()));
    }

    // Materialized terms between arithmetic operations, before they cancel
    // out of a deadline or a member's balance.
    Exact term(Exact value) {
        intermediate = std::max({intermediate, bits(value.backend().num()), bits(value.backend().denom())});
        return value;
    }

    bool advances(const TimeNs& next, const TimeNs& now);
    void record(Prediction& report, bool audit) const;
};

struct Counters {
    Index requests = 0, arrivals = 0, slot_checks = 0, tree_visits = 0, audited = 0, rebased = 0;
    Widths widths;
};

End execute(const Plan&, const Prepared&, Sink&, Counters&);
End audit(const Plan&, const Receipt&, Sink&, Counters&);

}  // namespace costmodel::simulation
