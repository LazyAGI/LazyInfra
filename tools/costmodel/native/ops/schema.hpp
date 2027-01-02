#pragma once

#include "common/spec.hpp"

namespace costmodel::flow {

Json communication_rules(const std::string& role, const std::string& kind, const std::string& group,
                         const Names& stages = {});

struct Schema {
    std::string name;
    Json options = Json::object();
    Names inputs{"X"}, outputs{"Y"}, nondiff;
    std::vector<int> metadata, optional;
    std::string primary = "W", group, parallel_axis, reverse, estimate;
    Names collective_forward, collective_backward;
    bool no_grad = false, requires_rng = false, accepts_partial = false, conditional_aux = false;
    std::optional<Int> remat_axis;
    bool fused_backward = false;
    std::string gather_group;
    std::string version = "1";
    std::string implementation;
    Json bind(const Json& provided, const Names& deferred = {}) const;
    void check() const;
};

} // namespace costmodel::flow
