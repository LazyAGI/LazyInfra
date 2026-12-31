#pragma once

#include "hardware/model.hpp"
#include "parallel/mesh.hpp"
#include "planning/distributed.hpp"
#include "planning/workload.hpp"

namespace costmodel {

namespace flow { struct ModelIR; }

struct SearchConstraints {
    std::map<std::string, std::vector<Index>> allowed_degrees;
    std::vector<std::string> domain_local_axes;
    Exact state_bytes_per_parameter;
    Bytes reserve_bytes_per_rank;
    bool operator==(const SearchConstraints&) const = default;
};

struct ParallelCandidate {
    std::string candidate_id;
    flow::Mesh mesh;
    std::vector<std::string> device_by_rank;
    std::map<std::string, Index> stage_by_layer;
    std::vector<Index> replica_by_microbatch;
    std::vector<Bytes> estimated_bytes_by_rank;
    std::optional<TimeNs> estimated_step_ns;
    flow::Json policy = flow::Json::object();
    std::string rejection;
    bool operator==(const ParallelCandidate&) const = default;
};

struct Searcher {
    virtual ~Searcher() = default;
    virtual std::vector<ParallelCandidate> screen(const flow::ModelIR& model, const Workload& workload,
            const HardwareModel& hardware, const SearchConstraints& constraints) const = 0;
};

struct ParallelPlanner {
    virtual ~ParallelPlanner() = default;
    virtual std::vector<ParallelCandidate> search(const flow::ModelSet&, std::shared_ptr<const Workload>,
                                                  std::shared_ptr<const HardwareModel>,
                                                  const std::vector<ParallelCandidate>& space) const;
};

}  // namespace costmodel
