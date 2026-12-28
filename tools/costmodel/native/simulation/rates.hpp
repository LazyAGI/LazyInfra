#pragma once

#include <boost/container/small_vector.hpp>
#include <memory>
#include <string>

#include "simulation/clock.hpp"

namespace costmodel::sim {

struct Demand {
    Id resource;
    Exact amount;
};
using Demands = boost::container::small_vector<Demand, 2>;

// point identifies a validated launch basis (including version and service key).
struct Participant {
    Id point = NO_ID;
    int64_t priority = 0;
    Id channels = 1;
    auto operator<=>(const Participant&) const = default;
};

struct Service {
    Demands demands;
    Exact weight = Arithmetic{}.make(1);
    Exact cap = Arithmetic{}.make(1);
    Exact shared_cap = Arithmetic{}.make(1);
    Id owner = NO_ID, domain = NO_ID;
    Participant profile;
    bool estimated = false;  // theory or isolated, only relaxed in non-strict mode
    Id variable_resource = NO_ID;  // e.g. HBM, all other work stays fixed
    Exact lower;
};

// Compile observations once, with rates expressed per original solo body ns.
// Duplicate participant signatures bind in table order to increasing keys.
struct Correction {
    Participant profile;
    Demands demands;
    Exact weight, cap;
};

struct Calibration {
    Id domain, combination;
    Exact begin, end;  // half-open load interval
    std::vector<Correction> members;
    std::string disabled;
};

struct Rate {
    Id key;
    Exact speed;
    Demands demands;
    Exact weight;
    Id combination = NO_ID;
};

struct InFlight;

struct RateResult {
    std::string reason;
    Id location = NO_ID;
    struct Witness {
        Id key, point;
        Demands demands;
        Exact lower;
    };
    std::vector<Witness> work;

    // Demands are borrowed until the next change to this rate set.
    struct View {
        Id key;
        Exact speed;
        const Demands* demands;
        Exact weight;
        InFlight* flight;
        Id combination = NO_ID;
        Id first = 0, end = 0;
        Exact ceiling{};

        Rate snapshot() const { return {key, speed, *demands, weight, combination}; }
    };
    std::vector<View> views;
};

struct RateStats {
    Id attachments = 0, detachments = 0, visited = 0, links = 0;
    Id rounds = 0, priced = 0, batches = 0, peak_members = 0;
};

class Rates {
    using View = RateResult::View;
    struct State;
    std::unique_ptr<State> state_;

public:
    Rates(Budget&, Arithmetic&, bool full = false, bool strict = true);
    ~Rates();
    const RateStats& stats() const;
    void calibration(const Calibration&);  // register before first join
    void load(Id domain, const Exact& level);
    void capacity(Id resource, const Exact& amount);
    void join(Id key, const Service& service, InFlight* flight = nullptr);
    void leave(Id key);
    RateResult rebalance(RateResult scratch = {});
};

}  // namespace costmodel::sim
