#pragma once

#include "ir/model.hpp"

namespace costmodel::flow {

bool same_definition(const Definition&, const Definition&);

// One table per build request. Successful callbacks are checked even with reuse
// disabled. The registry is fixed and supplied models must agree on definitions.
class LogicalCalls {
    template <class T> struct First {
        std::shared_ptr<const T> result;
        size_t model;
        std::string path;
    };
    std::unordered_map<std::string, First<LogicalResult>> inferred;
    std::unordered_map<std::string, First<BackwardResult>> gradients;
    Model reference;
    size_t model = 0;

    void check_network(const Model&);

public:
    void infer(const Node&, const Ports<TensorSpec>&);
    void backward(const Node&, const Ports<TensorSpec>&, const std::shared_ptr<const BackwardResult>&);
    void prebuilt(const Model&);
    void built(const Model&);
};

void differentiate_checked(ModelIR&, const GradientTargets&, bool cache, LogicalCalls&);

} // namespace costmodel::flow
