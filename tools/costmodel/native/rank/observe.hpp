#pragma once

#include "ir/model.hpp"

namespace costmodel {
struct RankWorkspace;

namespace rank {

// Applies only while lowering this model for a real, replica-local request.
// Nested planning calls install a new frame. User callbacks suspend the frame.
struct Observe {
    static inline thread_local Observe* active = nullptr;
    Observe* outer = active;
    RankWorkspace& workspace;
    const flow::ModelIR& model;
    std::string position;
    Observe(RankWorkspace&, const flow::ModelIR&, std::string);
    ~Observe() { active = outer; }
    flow::PartitionResult partition(const flow::Node&, const flow::PartitionContext&);
    flow::Phase workload(const flow::Node&, const flow::WorkloadContext&, const flow::Op::Profiler&);
    bool synchronize(const flow::Mesh&, const std::string& group, const std::string& scatter) const;
};

} // namespace rank
} // namespace costmodel
