#pragma once

#include "ops/common/shape.hpp"

namespace costmodel::flow {

std::shared_ptr<Op> contraction_op(const std::string&);
std::shared_ptr<Op> elementwise_op(const std::string&);
std::shared_ptr<Op> normalization_op(const std::string&);
std::shared_ptr<Op> view_op(const std::string&);

}  // namespace costmodel::flow
