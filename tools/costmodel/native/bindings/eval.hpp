#pragma once

#include <pybind11/pybind11.h>

namespace costmodel {

class PlanEvaluator;
struct Outcome;

void bind_eval(pybind11::module_&);

namespace binding {
void add_rejection(PlanEvaluator&, const Outcome&);
void add_rejections(PlanEvaluator&, pybind11::handle);
void add_results(PlanEvaluator&, pybind11::handle);
pybind11::object finish(PlanEvaluator&);
} // namespace binding

} // namespace costmodel
