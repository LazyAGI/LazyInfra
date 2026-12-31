#pragma once

#include "planning/planner.hpp"
#include "rank/workspace.hpp"

namespace costmodel::search {

using flow::Int;
using flow::Mesh;
using std::string;
using std::string_view;
using std::vector;
using Rows = vector<ParallelCandidate>;

void enumerate(const SearchConstraints&, Prediction&, const std::function<void(Mesh)>& emit);
string mesh_id(const Mesh&);
size_t checked_world(const Mesh&);
vector<Index> assign(const ValidatedInputs&, Index dp);
bool earlier(const ParallelCandidate&, const ParallelCandidate&);

struct Quote {
    const Link* edge;
    TimeNs duration;
};

// One immutable hardware snapshot per search. Only successful pure computations
// may share prices. The busy time of each resource belongs to one candidate.
class Prices {
    rank::Memo<TimeNs> rates;
    rank::Memo<Quote> routes;

  public:
    TimeNs estimate(const HardwareIndex&, const RankRequirements&, const vector<string>&,
                    bool cache, Prediction&);
    void evict() {
        rates.evict();
        routes.evict();
    }
};

struct Adjacency {
    vector<vector<size_t>> out, either, both;
    explicit Adjacency(size_t n) : out(n) {}
    void prepare();
    bool has(size_t from, size_t to) const {
        return std::ranges::binary_search(out[from], to);
    }
};

struct Devices {
    const HardwareIndex& hardware;
    std::once_flag ordered, connected;
    vector<size_t> order;
    Bytes min_bytes = 0;
    Index min_slots = 0;
    std::set<string> common;
    bool labeled = true;
    Adjacency links{0};

    explicit Devices(const HardwareIndex& hardware) : hardware(hardware) {}
    const Device& operator[](size_t d) const { return hardware.model->devices[d]; }
    void prepare(bool with_links);
};

vector<size_t> check_devices(const HardwareIndex&, size_t world, const vector<string>&);
void check_fixed(const HardwareIndex&, const RankRequirements&, std::span<const size_t>);
vector<size_t> domains(const Mesh&, const vector<string>& axes, size_t world);
vector<string> place(Devices&, const Mesh&, const vector<string>& axes, const RankRequirements&,
                     bool cache, Prediction&);

} // namespace costmodel::search
