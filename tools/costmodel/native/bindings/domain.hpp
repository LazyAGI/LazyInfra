#pragma once

#include <boost/container/small_vector.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "common/types.hpp"
#include "bindings/views.hpp"

namespace pybind11::detail {

// Both sides have unbounded numerators and denominators. Never pass through double.
template<> struct type_caster<costmodel::Exact> {
    PYBIND11_TYPE_CASTER(costmodel::Exact, const_name("fractions.Fraction"));

    using Integer = boost::multiprecision::cpp_int;

    static Integer integer(handle number) {
        int overflow = 0;
        auto small = PyLong_AsLongLongAndOverflow(number.ptr(), &overflow);
        if (!overflow) return small;
        auto hex = reinterpret_steal<str>(PyNumber_ToBase(number.ptr(), 16));
        if (!hex) throw error_already_set();
        return Integer(hex.cast<std::string>());
    }

    static int_ integer(const Integer& number) {
        if (number >= std::numeric_limits<int64_t>::min() && number <= std::numeric_limits<int64_t>::max())
            return int_(number.convert_to<int64_t>());
        // Hexadecimal is exact even beyond Python's decimal digit limit.
        auto digits = Integer(abs(number)).str(0, std::ios_base::hex);
        auto result = reinterpret_steal<int_>(PyLong_FromString(digits.data(), nullptr, 16));
        if (!result) throw error_already_set();
        return number < 0 ? int_(-result) : result;
    }

    bool load(handle src, bool) {
        if (isinstance<int_>(src))
            value = integer(src);
        else if (isinstance(src, module_::import("fractions").attr("Fraction")))
            value = costmodel::Exact(integer(src.attr("numerator")), integer(src.attr("denominator")));
        else
            return false;
        return true;
    }

    static handle cast(const costmodel::Exact& value, return_value_policy, handle) {
        const auto fraction = module_::import("fractions").attr("Fraction");
        return fraction(integer(numerator(value)), integer(denominator(value))).release();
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

template<class T, class M>
void expose(py::classh<T>& cls, const char* name, std::vector<M> T::*member) {
    cls.def_property_readonly(name, table(member));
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
