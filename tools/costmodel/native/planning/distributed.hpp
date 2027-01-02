#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/types.hpp"

namespace costmodel {

namespace flow {
struct PartitionedIR;
}
struct HardwareModel;
struct Workload;
struct ParallelCandidate;

enum class ResourceKind { sm_slots, compute, hbm, link };

// Device-local resources and shared fabric links have distinct IDs in one table.
struct Resource {
    std::string key;
    ResourceKind kind;
    Exact capacity;  // SM slots or units/ns, according to the matching demand
};

struct Demand {
    ResourceKind kind;
    Exact amount;
};

// Share only equal physical costs. Rank, predecessors and buffers belong to instances.
struct WorkProfile {
    TimeNs launch_ns;
    Bytes workspace_bytes;
    boost::container::small_vector<Demand, 4> demands;
};

struct Rank {
    std::string device;
    Bytes capacity_bytes;
};

struct Allocation {
    Index rank;
    Bytes bytes;
    bool persistent;
};

struct Access {
    Index value;
    Index allocation;
    Index version;
    Bytes offset;
    Bytes bytes;
};

struct Phase {
    Index rank;
    std::string logical_id;  // instance path, microbatch and phase
    Index profile;
    boost::container::small_vector<Index, 4> resources;  // one physical ID per profile demand
    std::vector<Index> predecessors;  // global phase IDs, including cross-rank data edges
    std::vector<Access> reads;
    std::vector<Access> writes;
};

struct Exchange {
    std::string communicator;
    std::string kind;
    std::vector<Index> endpoints;  // one phase per participant in communicator order
};

// All IDs index their respective table in this graph. Schedules never mutate these rows.
struct DistributedIR {
    std::string candidate_id;
    std::string workload_id;
    std::vector<Rank> ranks;
    std::vector<Resource> resources;
    std::vector<WorkProfile> profiles;
    std::vector<Allocation> allocations;
    std::vector<Phase> phases;
    std::vector<Exchange> exchanges;
    std::shared_ptr<const flow::PartitionedIR> static_ir;
    std::vector<std::shared_ptr<const flow::PartitionedIR>> partitions;
    std::vector<size_t> by_microbatch;
    std::shared_ptr<const HardwareModel> hardware;
    std::shared_ptr<const Workload> workload;
    std::shared_ptr<const ParallelCandidate> candidate;
    bool mock = false;
};

using Graph = std::shared_ptr<const DistributedIR>;

}  // namespace costmodel
