#pragma once

#include <boost/container/small_vector.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "common/types.hpp"
#include "bindings/publish.hpp"
#include "hardware/model.hpp"
#include "bindings/views.hpp"

namespace costmodel::binding {
template<class T> struct HardwareInput {
    T input;
};
} // namespace costmodel::binding

namespace pybind11::detail {

// A call guard would start after pybind11 copied the devices and links.
// The first argument caster lives from conversion through holder registration.
template<class T> struct type_caster<costmodel::binding::HardwareInput<T>> {
    using Scope = costmodel::BudgetScope;
    Scope scope{Scope::current() ? Scope::current()->account : nullptr, {}, costmodel::active_ledger()};
    PYBIND11_TYPE_CASTER(costmodel::binding::HardwareInput<T>, make_caster<T>::name);

    bool load(handle source, bool convert) {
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
            // Invoke int's own descriptor even for subclasses. Base 16 needs
            // one ASCII character per four bits, plus sign, prefix and header.
            auto integer_type = handle(reinterpret_cast<PyObject*>(&PyLong_Type));
            auto bits = integer_type.attr("bit_length")(number).cast<costmodel::Bytes>();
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
        for (auto v : value) result.push_back(field_value<Index>(py::reinterpret_borrow<py::object>(v)));
        return result;
    } else
        return value;
}

template<class T, class First, class... Rest> auto hardware_init() {
    return py::init([](HardwareInput<First> first, Input<Rest>... args) {
        T value{std::move(first.input), field_value<Rest>(std::move(args))...};
        return construct(std::move(value));
    });
}

template<class T, class... M, class... Arg>
py::classh<T> record(py::module_& m, const char* name, Field<T, M, Arg>... fields) {
    py::classh<T> cls(m, name);
    if constexpr (std::is_same_v<T, HardwareModel> || std::is_same_v<T, Measurement>)
        cls.def(hardware_init<T, M...>(), fields.argument...);
    else
        cls.def(py::init([](Input<M>... args) {
                    return construct(T{field_value<M>(std::move(args))...});
                }), fields.argument...);
    (expose(cls, fields.argument.name, fields.member), ...);
    if constexpr (requires(const T& a) { a == a; })
        cls.def("__eq__", [](const T& a, const T& b) { return a == b; }, py::is_operator());
    return cls;
}

void bind_runtime(py::module_& m);

}  // namespace costmodel::binding
