#pragma once

#include <pybind11/pybind11.h>

#include "common/budget.hpp"

namespace costmodel::binding {
namespace py = pybind11;

inline Lease storage(Bytes bytes) {
    auto* scope = BudgetScope::current();
    return commit(scope ? split(scope->ticket, bytes) : reserve(bytes), bytes);
}

constexpr Bytes capsule_size = sizeof(PyObject) + 4 * sizeof(void*);

inline py::capsule keep_storage(Lease held) {
    auto lease = std::make_unique<Lease>(std::move(held));
    py::capsule token(lease.get(), [](void* ptr) { delete static_cast<Lease*>(ptr); });
    lease.release();
    return token;
}

inline py::capsule keep_storage(Bytes bytes) {
    return keep_storage(storage(host_bytes(1, bytes, capsule_size)));
}

// A plain tuple cannot carry a lease or a weak reference. Allocate the tuple
// subclass directly, avoiding a second full-sized tuple during construction.
inline py::tuple snapshot_batch(size_t count) {
    auto cls = py::module_::import("costmodel._storage").attr("Batch");
    if (!PyType_Check(cls.ptr()) || !PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(cls.ptr()), &PyTuple_Type))
        throw py::type_error("expected a tuple subclass");
    // Include the object header, GC metadata and the instance dictionary.
    auto lease = keep_storage(host_bytes(count, sizeof(PyObject*), 384));
    auto* raw = PyType_GenericAlloc(reinterpret_cast<PyTypeObject*>(cls.ptr()), count);
    if (!raw) throw py::error_already_set();
    auto batch = py::reinterpret_steal<py::tuple>(raw);
    batch.attr("_storage") = std::move(lease);
    return batch;
}

} // namespace costmodel::binding
