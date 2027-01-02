#pragma once

#include "compiler/compiler.hpp"
#include "planning/search.hpp"

namespace costmodel {

struct CandidateRejected : flow::Error {
    using Error::Error;
    std::vector<flow::Stats> attempts;
};

struct DistributedCompiler {
    virtual ~DistributedCompiler() = default;
    static auto partition(flow::Model model, const flow::Mesh& mesh, const flow::Json& policy,
                          bool cache = true) {
        return flow::partition(std::move(model), mesh, policy, cache);
    }
    virtual Graph compile(const flow::ModelSet& graphs, std::shared_ptr<const Workload> workload,
                          std::shared_ptr<const HardwareModel> hardware, const ParallelCandidate& candidate,
                          Graph previous = {}) const;
};

using Compiler = DistributedCompiler;

} // namespace costmodel
