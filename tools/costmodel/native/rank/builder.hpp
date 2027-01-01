#pragma once

#include "rank/workspace.hpp"

namespace costmodel::rank {

constexpr Index absent = std::numeric_limits<Index>::max();
// A physical bit address is at most eight times a checked 64-bit allocation.
using Bit = boost::multiprecision::uint128_t;
struct Span {
    Bit lo, hi;
};
struct Port {
    vector<Span> domain; // domains are relative to the enclosing storage, in bits
    vector<Span> charges; // distinct from the domain for indirect reads
    Index count = 1;
    bool indirect = false;
};

struct PositionCost {
    Quantity quantity;
    string axis;
    Big estimate, actual, expected;
};

struct Pattern {
    Index price_template = 0;
    std::unique_ptr<PositionCost> position;
    Recipe work;
    vector<Port> reads, writes;
    vector<size_t> dependencies; // indices of the first occurrence of each read port
};

struct Axis {
    Index degree = 1, stride = 1;
    Index position(Index rank) const { return rank / stride % degree; }
};

class Layout {
    const flow::Mesh& mesh;
    std::map<string, Axis> axes;
    vector<vector<Index>> buckets;
    std::map<std::pair<string, Index>, vector<Index>> groups;

  public:
    Index size = 0;
    explicit Layout(const flow::Mesh&);
    Index replica(Index rank) const;
    Index position(const string& name, Index rank) const;
    const vector<Index>& group(const string& name, Index rank);
    const vector<Index>& ranks(Index replica, Index stage) const;
    Index peer(Index rank, Index stage) const;
};

Recipe recipe(const flow::Compute&, Bytes workspace = 0);
vector<Span> full_spans(const LocalValue&, Index shift, bool write);
Int shard_axis(const LocalValue&, const string& group);
flow::Shape shard_widths(const LocalValue&, Int axis);

// A fused slice has a different translation for each feature segment.
// Subviews continue to use their original affine coordinates until access.
struct Slice {
    struct Piece {
        Span range;
        Bit shift;
    };
    vector<Piece> pieces;
    const Slice* parent = nullptr;
    vector<Span> physical(const vector<Span>&) const;
};

struct Value {
    Index block, version, shift = 0, producer = absent;
    bool initial = false;
    const LocalValue* view = nullptr; // The actual alias, including its own microbatch's offset.
    const Slice* slice = nullptr;
};
struct Resident {
    Index weight, gradient = absent;
    bool assigned = false;
};

enum class Use { initial, write, read, pin };
struct Touch {
    Span range;
    Index phase, version;
    Use mode;
};

struct Order {
    Index batch, step, call = 0, part = 0;
    auto operator<=>(const Order&) const = default;
};

// A site refers to the original declaration even for an idle peer.
// Empty members and terminal synchronization have no local microbatch.
struct Site {
    const PartitionedIR* ir;
    const LocalPhase* op;
    Index rank, batch;
    vector<Index> source, target;
};

struct Call {
    Order order;
    vector<Site> sites;
    string communicator;
    Index invocation = 0;
    const LocalPhase& local() const { return *sites.front().op; }
};

struct Builder {
    RequestContext& ctx;
    RankRequirements& q;
    const ParallelCandidate& candidate;
    Layout layout;
    vector<vector<Index>> queue;
    vector<Index> ordinal;
    vector<Index> registration;
    vector<std::unordered_map<string, Resident>> resident;
    vector<std::unordered_map<Index, std::unordered_map<size_t, Index>>> bindings;
    vector<Value> values;
    std::unordered_map<string, Slice> slices;
    std::unordered_map<const LocalPhase*, Index> layouts;
    Index policy_id = 0;
    bool cache_patterns = false;
    std::unordered_map<Index, Index> adjustment_by_leader;
    vector<vector<Touch>> touches;
    vector<Order> order;
    vector<std::pair<Index, Index>> dependencies; // (value, consumer) until all producers exist
    std::unordered_map<Index, vector<Index>> segments;
    std::map<std::pair<std::map<string, Big>, Bytes>, Index> recipes;
    vector<bool> referenced;
    Index resident_count = 0;

    Builder(RequestContext&, RankRequirements&, const ParallelCandidate&);
    const PartitionedIR& partition(Index batch) const;
    Index allocate(Index rank, Bytes bytes, bool persistent, Index version = 0);
    Index create(const PartitionedIR&, Index rank, LocalId, bool persistent = false);
    Index gradient(const PartitionedIR&, Index rank, LocalId);
    void bind_slice(Value&, const LocalValue&, Index rank, const string& group);
    Index bind(Index batch, Index rank, LocalId);
    void define(Index value, Index phase);
    void publish_aliases(const LocalPhase&, Index rank, Index batch, Index phase, Index invocation = 0);
    void retain(Index batch, Index rank, LocalId, Index& publication);
    void register_states();
    void expand_sites();
    void retain_results();
    void resolve_accesses();
    void link_and_check();
    void summarize();

    Index phase(Order, Index rank, Index batch, const LocalPhase*, const string& role, Recipe = {},
                Index price_template = 0);
    Index layout_id(const PartitionedIR&, const LocalPhase&, bool forward_operands);
    void edge(Index from, Index to);
    void occupy(Index phase, Index value, bool write = false);
    void transfer(Index phase, Index value, const Port&, bool write);
    void whole(Index phase, Index value, Bytes bytes, bool write);
    void local(const PartitionedIR&, const LocalPhase&, Order, Index rank, Index batch);
    std::shared_ptr<const Pattern> pattern(const PartitionedIR&, const LocalPhase&, Index rank,
                                          const vector<Index>& offsets);
    void lower(Call&);
    vector<Index> endpoints(Call&, const vector<vector<Index>>&, Index part);
    void send(Index phase, Index destination, Bytes bytes);
    Index writeback(Call&, size_t r, const vector<Index>& ready, Index part, Recipe = {});
    void ring(Call&);
    void point_to_point(Call&);
    void all_to_all(Call&);
};

} // namespace costmodel::rank
