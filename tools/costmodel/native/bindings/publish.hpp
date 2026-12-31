#pragma once

#include <pybind11/pybind11.h>

#include "common/budget.hpp"

namespace costmodel::binding {

// A value cast lets pybind11 take ownership before it allocates the holder.
// Exhausting the quota in that window can destroy the same value twice.
// Prepay registration and hand off an already owned value instead.
template<class T> std::pair<std::shared_ptr<T>, Ticket> prepare_publish(T&& value) {
    namespace py = pybind11;
    struct Box {
        T value;
        Lease wrapper;
    };
    auto* outer = BudgetScope::current();
    auto take = [&](Bytes bytes) { return outer ? split(outer->ticket, bytes) : reserve(bytes); };
    constexpr Bytes footprint = sizeof(py::detail::instance) + 2 * sizeof(void*);
    auto box = std::make_shared<Box>(std::move(value), commit(take(footprint), footprint));
    std::shared_ptr<T> result(box, &box->value);

    // One registration node including allocator rounding and accounting metadata.
    auto ticket = take(512);
    // Grow the instance table while ownership is still entirely on this stack.
    py::detail::with_instance_map(result.get(), [](auto& instances) {
        if (instances.size() >= instances.bucket_count()) instances.reserve(2 * instances.size() + 1);
    });
    return {std::move(result), std::move(ticket)};
}

// A constructor's instance is registered after the factory returns. Hand it
// a complete holder and leave enough credit for the final registration.
template<class T> std::shared_ptr<T> construct(T value) {
    auto* scope = BudgetScope::current();
    if (!scope) return std::make_shared<T>(std::move(value));
    auto [holder, ticket] = prepare_publish(std::move(value));
    if (scope->ticket.bytes() < ticket.bytes()) scope->ticket = std::move(ticket);
    return holder;
}

template<class T> pybind11::object publish(T value) {
    auto [result, ticket] = prepare_publish(std::move(value));
    auto* outer = BudgetScope::current();
    BudgetScope scope(outer ? outer->account : nullptr, std::move(ticket), active_ledger());
    return pybind11::cast(result);
}

} // namespace costmodel::binding
