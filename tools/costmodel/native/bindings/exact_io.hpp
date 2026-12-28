#pragma once

#include "bindings/boundary.hpp"
#include "common/exact.hpp"

namespace costmodel {

// Integer transfers in hex avoid the process's decimal digit limit.
inline Integer read_integer(py::handle value) {
    auto hex = py::reinterpret_steal<py::str>(PyNumber_ToBase(value.ptr(), 16));
    if (!hex) throw py::error_already_set();
    return Integer(hex.cast<std::string>());
}

inline Exact read_ratio(Arithmetic& arithmetic, py::handle num, py::handle den) {
    if (PyBool_Check(num.ptr()) || PyBool_Check(den.ptr()))
        throw std::invalid_argument("boolean ratio");
    int num_overflow, den_overflow;
    auto n = PyLong_AsLongLongAndOverflow(num.ptr(), &num_overflow);
    if (PyErr_Occurred()) throw py::error_already_set();
    auto d = PyLong_AsLongLongAndOverflow(den.ptr(), &den_overflow);
    if (PyErr_Occurred()) throw py::error_already_set();
    if (!num_overflow && !den_overflow) return arithmetic.make(n, d);
    return arithmetic.make(read_integer(num), read_integer(den));
}

inline Exact read_exact(Arithmetic& arithmetic, py::handle value) {
    if (PyTuple_Check(value.ptr())) {
        auto pair = py::reinterpret_borrow<py::tuple>(value);
        if (pair.size() != 2) throw py::value_error("expected (numerator, denominator)");
        return read_ratio(arithmetic, pair[0], pair[1]);
    }
    if (PyLong_Check(value.ptr())) return read_ratio(arithmetic, value, py::int_(1));
    auto ratio = py::hasattr(value, "denominator")
        ? py::reinterpret_borrow<py::object>(value)
        : py::module_::import("costmodel.common.units").attr("ratio")(value);
    return read_ratio(arithmetic, ratio.attr("numerator"), ratio.attr("denominator"));
}

inline py::int_ write_integer(const Integer& value) {
    std::string hex = Integer(abs(value)).str(0, std::ios_base::hex);
    if (value < 0) hex.insert(0, "-");
    auto result = py::reinterpret_steal<py::int_>(PyLong_FromString(hex.data(), nullptr, 16));
    if (!result) throw py::error_already_set();
    return result;
}

}  // namespace costmodel
