#pragma once

#include <pybind11/pybind11.h>

#include "common/budget.hpp"
#include "planning/schedule.hpp"

namespace costmodel {

// Scheduling handles must keep their original control block. As in
// prepare_publish, pay for pybind's registration before handing off ownership.
template <class T> pybind11::object schedule_handle(const std::shared_ptr<T>& handle) {
    auto* outer = BudgetScope::current();
    if (!outer) return pybind11::cast(handle);
    auto ticket = split(outer->ticket, 512);
    pybind11::detail::with_instance_map(handle.get(), [](auto& instances) {
        if (instances.size() >= instances.bucket_count()) instances.reserve(2 * instances.size() + 1);
    });
    BudgetScope scope(outer->account, std::move(ticket), outer->ledger);
    return pybind11::cast(handle);
}

pybind11::object schedule_py(const ScheduleStrategy&, pybind11::object);
pybind11::object generate_py(const Scheduler&, pybind11::object, pybind11::object);
pybind11::object apply_py(pybind11::object, pybind11::object);
void bind_sched(pybind11::module_&);

} // namespace costmodel
