#pragma once

#include <boost/container/small_vector.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "common/types.hpp"

namespace pybind11::detail {

// Both sides have unbounded numerators and denominators. Never pass through double.
template<> struct type_caster<costmodel::Exact> {
    PYBIND11_TYPE_CASTER(costmodel::Exact, const_name("fractions.Fraction"));

    bool load(handle src, bool) {
        if (!isinstance<int_>(src) && !isinstance(src, module_::import("fractions").attr("Fraction")))
            return false;
        using boost::multiprecision::cpp_int;
        value = costmodel::Exact(cpp_int(str(src.attr("numerator")).cast<std::string>()),
                                 cpp_int(str(src.attr("denominator")).cast<std::string>()));
        return true;
    }

    static handle cast(const costmodel::Exact& value, return_value_policy, handle) {
        const auto fraction = module_::import("fractions").attr("Fraction");
        return fraction(int_(str(numerator(value).str())), int_(str(denominator(value).str()))).release();
    }
};

template<class T> struct type_caster<boost::container::small_vector<T, 4>>
    : list_caster<boost::container::small_vector<T, 4>, T> {};

}  // namespace pybind11::detail

namespace costmodel::binding {
namespace py = pybind11;

// Declare a constructor argument and its read-only property together, in field order.
template<class T, class M, class Arg>
struct Field {
    M T::*member;
    Arg argument;
};

#define CM_FIELD(Type, name) Field{&Type::name, py::arg(#name)}
#define CM_DEFAULT(Type, name, value) Field{&Type::name, py::arg(#name) = value}

template<class T, class M>
void expose(py::classh<T>& cls, const char* name, M T::*member) {
    cls.def_readonly(name, member);
}

// Preserve the immutable sequence fields of the public Python records.
template<class T, class M>
void expose(py::classh<T>& cls, const char* name, std::vector<M> T::*member) {
    cls.def_property_readonly(name, [member](py::object self) {
        const auto& items = self.cast<const T&>().*member;
        return py::tuple(py::cast(items, py::return_value_policy::reference_internal, self));
    });
}

template<class T>
void expose(py::classh<T>& cls, const char* name, std::map<std::string, std::vector<Index>> T::*member) {
    cls.def_property_readonly(name, [member](const T& self) {
        py::dict out;
        for (const auto& [key, items] : self.*member) out[py::str(key)] = py::tuple(py::cast(items));
        return out;
    });
}

template<class T, class... M, class... Arg>
py::classh<T> record(py::module_& m, const char* name, Field<T, M, Arg>... fields) {
    py::classh<T> cls(m, name);
    cls.def(py::init<M...>(), fields.argument...);
    (expose(cls, fields.argument.name, fields.member), ...);
    if constexpr (requires(const T& a) { a == a; })
        cls.def("__eq__", [](const T& a, const T& b) { return a == b; }, py::is_operator());
    return cls;
}

void bind_runtime(py::module_& m);

}  // namespace costmodel::binding
