#pragma once

#include <pybind11/pybind11.h>

namespace costmodel {
void bind_sim(pybind11::module_& m);
}
