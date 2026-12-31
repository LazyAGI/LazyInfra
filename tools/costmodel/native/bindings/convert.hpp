#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "common/spec.hpp"

namespace py = pybind11;

namespace costmodel::flow {

Json parse(py::handle value);
py::object python(const Json& value, py::handle freeze = {});

template <class Tag> struct Id;
class Registry;
void bind_ops(py::module_&, const std::shared_ptr<Registry>&);
void bind_types(py::module_&);

} // namespace costmodel::flow

namespace pybind11::detail {
template <class Tag> struct type_caster<costmodel::flow::Id<Tag>> {
    using ID = costmodel::flow::Id<Tag>;
    PYBIND11_TYPE_CASTER(ID, const_name("int | None"));
    static handle cast(ID id, return_value_policy, handle) {
        return id ? int_(id.index).release() : none().release();
    }
};

template <> struct type_caster<costmodel::flow::Json> {
    PYBIND11_TYPE_CASTER(costmodel::flow::Json, const_name("object"));
    bool load(handle src, bool) {
        value = costmodel::flow::parse(src);
        return true;
    }
    static handle cast(const costmodel::flow::Json& v, return_value_policy, handle) {
        return costmodel::flow::python(v).release();
    }
};

template <class T> struct type_caster<costmodel::flow::Ports<T>> {
    PYBIND11_TYPE_CASTER(costmodel::flow::Ports<T>, const_name("dict"));
    bool load(handle src, bool) {
        if (!isinstance<dict>(src)) return false;
        for (auto item : reinterpret_borrow<dict>(src)) {
            auto name = py::cast<std::string>(item.first);
            if (value.contains(name)) throw py::value_error("duplicate port " + name);
            value[name] = py::cast<T>(item.second);
        }
        return true;
    }
    static handle cast(const costmodel::flow::Ports<T>& ports, return_value_policy, handle) {
        dict out;
        for (auto& [k, t] : ports) out[py::str(k)] = py::cast(t, return_value_policy::copy);
        return out.release();
    }
};
} // namespace pybind11::detail
