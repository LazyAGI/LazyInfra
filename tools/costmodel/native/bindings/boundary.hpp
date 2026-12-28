#pragma once

#include <pybind11/pybind11.h>

namespace costmodel {
namespace py = pybind11;

inline py::object contracts() {
    return py::module_::import("costmodel.common.contracts");
}

[[noreturn]] inline void input_error(const char* reason, const char* path,
                                     py::object actual, py::object required) {
    auto error = contracts().attr("InputError");
    auto instance = error(reason, path, actual, required);
    PyErr_SetObject(error.ptr(), instance.ptr());
    throw py::error_already_set();
}

}  // namespace costmodel
