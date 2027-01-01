#pragma once

#include <pybind11/pybind11.h>

#include "bindings/publish.hpp"
#include "planning/schedule.hpp"

namespace costmodel {

Lease schedule_storage(Bytes bytes);
void retain_storage(pybind11::handle owner, Lease storage);
pybind11::list schedule_list(size_t count);

// Scheduling handles keep their original control block.
template <class T> pybind11::object schedule_handle(const std::shared_ptr<T>& handle) {
    namespace py = pybind11;
    auto* outer = BudgetScope::current();
    if (!outer || !handle) return py::cast(handle);
    auto* info = py::detail::get_type_info(typeid(T));
    if (!info) return binding::publish_handle(handle, *outer);
    auto* ptr = const_cast<std::remove_cv_t<T>*>(handle.get());
    auto owner = py::reinterpret_steal<py::object>(py::detail::find_registered_python_instance(ptr, info));
    if (owner) return owner;
    auto storage = schedule_storage(sizeof(py::detail::instance));
    owner = binding::publish_handle(handle, *outer);
    retain_storage(owner, std::move(storage));
    return owner;
}

pybind11::object schedule_py(const ScheduleStrategy&, pybind11::object);
pybind11::object generate_py(const Scheduler&, pybind11::object, pybind11::object);
pybind11::object apply_py(pybind11::object, pybind11::object);
void bind_sched(pybind11::module_&);

} // namespace costmodel
