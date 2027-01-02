#pragma once

#include "common/request.hpp"

namespace costmodel {

std::vector<ParallelCandidate> screen_all(RequestContext&, const flow::ModelSet&, const Workload&,
                                          const flow::Json& policy);
std::vector<ParallelCandidate> search_space(RequestContext&, const flow::ModelSet&,
                                           std::shared_ptr<const Workload>, Hardware,
                                           const std::vector<ParallelCandidate>&);

struct SearchPlanner final : Searcher, ParallelPlanner {
    std::vector<ParallelCandidate> screen(const flow::ModelIR&, const Workload&, const HardwareModel&,
                                          const SearchConstraints&) const override;
    std::vector<ParallelCandidate> search(const flow::ModelSet&, std::shared_ptr<const Workload>,
                                          Hardware, const std::vector<ParallelCandidate>&) const override;
};

} // namespace costmodel
