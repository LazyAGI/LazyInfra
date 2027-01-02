#pragma once

#include "predict.hpp"

namespace costmodel {

struct BoundModels : flow::ModelSet {
    Graph previous;
    std::vector<flow::Stats> attempts;
    bool callback = false;
};

} // namespace costmodel
