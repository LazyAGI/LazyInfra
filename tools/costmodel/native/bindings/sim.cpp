#include "bindings/sim.hpp"
#include "simulation/engine.hpp"

namespace costmodel {

void bind_sim(pybind11::module_& m) {
    m.def("_sim", &make_simulator, pybind11::call_guard<pybind11::gil_scoped_release>());
}

}  // namespace costmodel
