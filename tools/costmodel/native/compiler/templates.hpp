#pragma once

#include "ir/model.hpp"

namespace costmodel::flow {

struct Plan {
    Int stage = 0;
    PartitionResult local;
    Phase forward;
    std::vector<Phase> backward;
};

class Weights;

class Templates {
    const Mesh& mesh;
    bool cache;
    Stats& stats;
    std::unordered_map<std::string, std::shared_ptr<const Plan>> plans;

public:
    Templates(const Mesh& mesh, bool cache, Stats& stats) : mesh(mesh), cache(cache), stats(stats) {}
    std::shared_ptr<const Plan> bind(const Node&, const Ports<LocalTensorSpec>& inputs, const Weights&);
};

} // namespace costmodel::flow
