#pragma once

#include <unordered_map>

#include "common/request.hpp"

namespace costmodel {

namespace planning {
struct Structure;
}

using Big = boost::multiprecision::cpp_int;
using SemanticKey = std::string;
using Part = std::shared_ptr<const flow::PartitionedIR>;

struct RankNeed {
    Big W = 0, N = 0, U = 0, B = 0, hbm = 0, slots = 0;
    std::map<std::string, Big> compute;
    bool operator==(const RankNeed&) const = default;
};

struct Message {
    Index source, destination;
    Bytes bytes;
    Index phase;
    bool operator==(const Message&) const = default;
};

struct StageNeed {
    Index rank, instance, recipe;
    Index price_template = 0; // Request-local cache handle, independent of graph identity.
    std::vector<Index> predecessors;
    std::vector<Access> reads, writes;
    std::optional<Index> message;
};

struct Recipe {
    std::map<std::string, Big> compute;
    Bytes workspace = 0;
    Index slots = 0;
    bool operator==(const Recipe&) const = default;
};

// The phase identifies the original invocation, period and rank. Deltas are
// signed even for byte counts, since some members receive less than the estimate.
enum class Quantity { causal_pairs, vocabulary_elements, reduction_bytes, reduction_additions };

struct Adjustment {
    struct Member {
        Index phase = std::numeric_limits<Index>::max();
        Big estimate = 0, delta = 0;
        bool operator==(const Member&) const = default;
    };

    Quantity quantity;
    std::string group;
    std::vector<Member> members;
    Big expected, estimate = 0, delta = 0;

    Adjustment(Quantity quantity, std::string group, size_t size, Big expected)
        : quantity(quantity), group(std::move(group)), members(size), expected(std::move(expected)) {}
    void record(size_t position, Index phase, const Big& baseline, const Big& actual) {
        auto& member = members.at(position);
        CM_CHECK(member.phase == std::numeric_limits<Index>::max(), "duplicate adjustment member");
        member = {phase, baseline, actual - baseline};
        estimate += member.estimate;
        delta += member.delta;
    }
    bool operator==(const Adjustment&) const = default;
};

// Device-independent, immutable after derive. No cache or worker owns a graph instance.
struct RankRequirements {
    SemanticKey key;
    std::vector<Part> partitions;
    std::vector<size_t> by_microbatch;
    std::vector<RankNeed> ranks;
    std::vector<Recipe> recipes;
    std::vector<StageNeed> phases;
    std::vector<Allocation> allocations;
    std::vector<Exchange> exchanges;
    std::vector<Message> messages;
    std::vector<Adjustment> adjustments;
    std::vector<std::string> identities;
    std::vector<std::string> rules;
};

struct Offers {
    std::unordered_map<std::string, Needs> rows;
    std::unordered_map<SemanticKey, std::weak_ptr<const RankRequirements>> bodies;
};

void prepare_rank(RequestContext&);
void bind_rank_inputs(RequestContext&, const flow::ModelSet&, const Workload&,
                      std::shared_ptr<const Workload> owner = {});
SemanticKey demand_key(RequestContext&, const flow::ModelSet&, const Workload&, const ParallelCandidate&);
bool same_requirements(const RankRequirements&, const RankRequirements&);
Needs derive(RequestContext&, const flow::ModelSet&, const Workload&, const ParallelCandidate&,
             Graph previous = {});
void offer(RequestContext&, const ParallelCandidate&, Needs);
Needs matched(RequestContext&, const flow::ModelSet&, const Workload&, const ParallelCandidate&);
Graph materialize(RequestContext&, const RankRequirements&, std::shared_ptr<const Workload>,
                  std::shared_ptr<const HardwareModel>, const ParallelCandidate&);
Graph compile_rank(RequestContext&, const flow::ModelSet&, std::shared_ptr<const Workload>,
                   std::shared_ptr<const HardwareModel>, const ParallelCandidate&, Graph previous = {});
void verify_rank(RequestContext&, const flow::ModelSet&, const Workload&, const ParallelCandidate&,
                 const Graph&, Needs);
planning::Structure verify_rank_structure(RequestContext&, const flow::ModelSet&, const Workload&,
                                          const ParallelCandidate&, const Graph&, Needs);

struct RankCompiler final : DistributedCompiler {
    Graph compile(const flow::ModelSet&, std::shared_ptr<const Workload>,
                  std::shared_ptr<const HardwareModel>, const ParallelCandidate&, Graph = {}) const override;
};

} // namespace costmodel
