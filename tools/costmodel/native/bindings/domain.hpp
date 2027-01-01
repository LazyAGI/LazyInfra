#pragma once

#include <boost/container/small_vector.hpp>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "common/types.hpp"
#if __has_include("bindings/handles.hpp")
#include "bindings/handles.hpp"
#endif
#include "bindings/publish.hpp"
#include "hardware/model.hpp"
#include "bindings/views.hpp"

namespace costmodel::binding {

// Use the integer value even when a subclass overrides bit_length().
inline Bytes integer_bits(pybind11::handle number) {
    auto integer_type = pybind11::handle(reinterpret_cast<PyObject*>(&PyLong_Type));
    return integer_type.attr("bit_length")(number).cast<Bytes>();
}

template<class T> struct RecordInput {
    T input;
};
} // namespace costmodel::binding

namespace pybind11::detail {

// A call guard starts after argument conversion. Enter before copying the first
// field, and keep the caller's ticket when the conversion was prepaid.
template<class T> struct type_caster<costmodel::binding::RecordInput<T>> {
    using Scope = costmodel::BudgetScope;
    std::optional<Scope> scope;
    PYBIND11_TYPE_CASTER(costmodel::binding::RecordInput<T>, make_caster<T>::name);

    bool load(handle source, bool convert) {
        if (!Scope::current()) scope.emplace();
        make_caster<T> field;
        if (!field.load(source, convert)) return false;
        value.input = cast_op<T>(std::move(field));
        return true;
    }
};

// Both sides have unbounded numerators and denominators. Never pass through double.
template<> struct type_caster<costmodel::Exact> {
    PYBIND11_TYPE_CASTER(costmodel::Exact, const_name("fractions.Fraction"));

    using Integer = boost::multiprecision::cpp_int;

    static Integer integer(handle number) {
        int overflow = 0;
        auto small = PyLong_AsLongLongAndOverflow(number.ptr(), &overflow);
        if (!overflow) return small;

        costmodel::Lease temporary;
        if (auto* scope = costmodel::BudgetScope::current()) {
            // Base 16 needs one ASCII character per four bits, plus sign, prefix and header.
            auto bits = costmodel::binding::integer_bits(number);
            auto bytes = costmodel::host_bytes(1, bits / 4, 256);
            temporary = costmodel::commit(costmodel::split(scope->ticket, bytes), bytes);
        }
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
        if (isinstance<bool_>(src)) return false;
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

// pybind11's integral conversion otherwise accepts Python bool as 0/1.
template <class T>
using Input =
    std::conditional_t<std::is_same_v<T, Index> || std::is_same_v<T, std::vector<Index>>, py::object, T>;

template <class T> T field_value(Input<T> value) {
    if constexpr (std::is_same_v<T, Index>) {
        if (!PyLong_Check(value.ptr()) || PyBool_Check(value.ptr())) throw py::type_error("expected integer");
        return value.template cast<Index>();
    } else if constexpr (std::is_same_v<T, std::vector<Index>>) {
        T result;
        if (PyList_CheckExact(value.ptr()) || PyTuple_CheckExact(value.ptr()))
            result.reserve(Py_SIZE(value.ptr()));
        for (auto v : value) result.push_back(field_value<Index>(py::reinterpret_borrow<py::object>(v)));
        return result;
    } else
        return value;
}

template<class T, class First, class... Rest> auto record_init() {
    return py::init([](RecordInput<Input<First>> first, Input<Rest>... args) {
        T value{field_value<First>(std::move(first.input)), field_value<Rest>(std::move(args))...};
        return construct(std::move(value));
    });
}

template<class T, class... M, class... Arg>
py::classh<T> record(py::module_& m, const char* name, Field<T, M, Arg>... fields) {
#if __has_include("bindings/handles.hpp")
    auto cls = record_class<T>(m, name);
#else
    py::classh<T> cls(m, name);
#endif
    cls.def(record_init<T, M...>(), fields.argument...);
    (expose(cls, fields.argument.name, fields.member), ...);
    if constexpr (requires(const T& a) { a == a; })
        cls.def("__eq__", [](const T& a, const T& b) { return a == b; }, py::is_operator());
    return cls;
}

Ticket reserve_input(Bytes bytes, py::object cache = py::none());
py::object hold_input(Bytes bytes, py::object cache);
void bind_runtime(py::module_& m);

}  // namespace costmodel::binding
