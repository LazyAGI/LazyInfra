#include "ops/basic/families.hpp"

namespace costmodel::flow {

std::shared_ptr<Op> basic_op(const std::string& name) {
    for (auto factory : {contraction_op, elementwise_op, normalization_op, view_op}) {
        if (auto rule = factory(name)) return rule;
    }
    return nullptr;
}

}  // namespace costmodel::flow
