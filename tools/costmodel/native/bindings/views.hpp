#pragma once

#include <functional>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace costmodel::binding {
namespace py = pybind11;

// Only use this view for tables whose rows and size stay fixed after publication.
struct Sequence {
    size_t size;
    std::function<py::object(size_t)> get;
    std::function<size_t(const std::string&)> find;
};

template <class T>
Sequence view(py::object owner, const std::vector<T>& rows,
              std::function<size_t(const std::string&)> find = {}) {
    return {rows.size(),
            [owner, &rows](size_t i) {
                return py::cast(rows.at(i), py::return_value_policy::reference_internal, owner);
            },
            std::move(find)};
}

template <class T, class M> auto table(std::vector<M> T::* member) {
    return [member](py::object owner) { return view(owner, owner.cast<const T&>().*member); };
}

void bind_views(py::module_&);
py::object freeze(py::object);

template <class T, class M> auto snapshot(M T::* member) {
    return [member](const T& obj) { return freeze(py::cast(obj.*member, py::return_value_policy::copy)); };
}

// STL conversion produces a copy. Expose it as read-only, including nested containers.
// Assignment replaces the complete field after successful conversion.
#define CM_REPLACE(Type, name)                                                                               \
    def_property(#name, ::costmodel::binding::snapshot(&Type::name),                                         \
                 [](Type& self, decltype(Type::name) value) { self.name = std::move(value); })

} // namespace costmodel::binding
