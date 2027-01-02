#pragma once

#include <pybind11/pybind11.h>
#include <vector>

#include "common/budget.hpp"

namespace costmodel::binding {

// The shared-pointer caster in handles.hpp does this itself for exported
// handles. Standalone modules without that caster prepay at publication.
template<class T> inline constexpr bool caster_registers_handle = false;

inline void keep_reference(pybind11::handle owner, pybind11::handle patient) {
    namespace detail = pybind11::detail;
    // add_patient flags the instance before allocating its map entry. A
    // quota failure must leave both the flag and the reference count intact.
    std::vector<PyObject*> refs{patient.ptr()};
    detail::with_internals([&](detail::internals& state) {
        auto [it, inserted] = state.patients.try_emplace(owner.ptr(), std::move(refs));
        if (!inserted) it->second.push_back(patient.ptr());
        reinterpret_cast<detail::instance*>(owner.ptr())->has_patients = true;
        patient.inc_ref();
    });
}

inline Ticket reserve_registration(BudgetScope& outer, const void* address) {
    // Pay for one registry node including rounding and accounting metadata.
    auto ticket = split(outer.ticket, 512);
    pybind11::detail::with_instance_map(address, [](auto& instances) {
        if (instances.size() >= instances.bucket_count()) instances.reserve(2 * instances.size() + 1);
    });
    return ticket;
}

template<class T>
pybind11::object publish_handle(const std::shared_ptr<T>& value, BudgetScope& outer) {
    if constexpr (caster_registers_handle<T>) return pybind11::cast(value);
    BudgetScope scope(outer.account, reserve_registration(outer, value.get()), outer.ledger);
    return pybind11::cast(value);
}

// A value cast lets pybind11 take ownership before it allocates the holder.
// Exhausting the quota in that window can destroy the same value twice.
template<class T> std::shared_ptr<T> prepare_publish(T&& value, BudgetScope& outer) {
    namespace py = pybind11;
    struct Box {
        T value;
        Lease wrapper;
    };
    constexpr Bytes footprint = sizeof(py::detail::instance) + 2 * sizeof(void*);
    auto wrapper = commit(split(outer.ticket, footprint), footprint);
    auto box = std::make_shared<Box>(std::move(value), std::move(wrapper));
    return {box, &box->value};
}

// A constructor's instance is registered after the factory returns. Hand it
// a complete holder and leave enough credit for the final registration.
template<class T> std::shared_ptr<T> construct(T value) {
    auto* scope = BudgetScope::current();
    if (!scope) return std::make_shared<T>(std::move(value));
    auto holder = prepare_publish(std::move(value), *scope);
    auto ticket = reserve_registration(*scope, holder.get());
    if (scope->ticket.bytes() < ticket.bytes()) scope->ticket = std::move(ticket);
    return holder;
}

template<class T> pybind11::object publish(T value) {
    std::optional<BudgetScope> entry;
    auto* outer = BudgetScope::current();
    if (!outer) outer = &entry.emplace();
    return publish_handle(prepare_publish(std::move(value), *outer), *outer);
}

template<class T> pybind11::list publish_rows(std::vector<T> rows) {
    pybind11::list result(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) result[i] = publish(std::move(rows[i]));
    return result;
}

} // namespace costmodel::binding
