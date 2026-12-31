#pragma once

#include <pybind11/pybind11.h>

#include "planning/schedule.hpp"

namespace costmodel {

pybind11::object schedule_py(const ScheduleStrategy&, pybind11::object);
pybind11::object generate_py(const Scheduler&, pybind11::object, pybind11::object);
pybind11::object apply_py(pybind11::object, pybind11::object);
void bind_sched(pybind11::module_&);

} // namespace costmodel
