#pragma once

#include "bindings/domain.hpp"
#include "common/budget.hpp"
#include "simulation/simulator.hpp"

namespace costmodel::binding {

namespace {

std::shared_ptr<Account> active_account() {
    auto* current = BudgetScope::current();
    return current ? current->account : nullptr;
}

Bytes copy_cost(const Exact& value) {
    auto limbs = [](const auto& integer) -> Bytes {
        if (integer.size() <= integer.internal_limb_count) return 0;
        return host_bytes(integer.capacity(), 4 * sizeof(*integer.limbs()), 128);
    };
    return host_bytes(1, limbs(value.backend().num()), limbs(value.backend().denom()));
}

Bytes copy_cost(const TimelineEvent& event) {
    Bytes bytes = host_bytes(1, copy_cost(event.at_ns), copy_cost(event.amount));
    return event.kind.size() <= 15 ? bytes : host_bytes(2, event.kind.size() + 1, bytes + 128);
}

Bytes copy_cost(const SimulationResult& result) {
    Bytes bytes = host_bytes(result.timeline.size(), sizeof(TimelineEvent), 512);
    bytes = host_bytes(result.peak_bytes.size(), sizeof(Bytes), bytes);
    bytes = host_bytes(2, result.diagnostic.size() + 1, bytes);
    if (result.step_ns) bytes = host_bytes(1, copy_cost(*result.step_ns), bytes);
    for (auto& event : result.timeline) bytes = host_bytes(1, copy_cost(event), bytes);
    return bytes;
}

Bytes text_space(py::handle text) {
    if (!PyUnicode_Check(text.ptr())) throw py::type_error("expected a string");
    return host_bytes(12, PyUnicode_GET_LENGTH(text.ptr()), 256);
}

Bytes exact_space(py::handle number) {
    auto integer = [](py::handle n) {
        if (!PyLong_Check(n.ptr()) || PyBool_Check(n.ptr())) throw py::type_error("expected exact integer");
        auto bits = n.attr("bit_length")().cast<Bytes>();
        return host_bytes(4, bits, 256);
    };
    if (PyLong_Check(number.ptr())) return integer(number);
    if (!py::isinstance(number, py::module_::import("fractions").attr("Fraction")))
        throw py::type_error("expected integer or Fraction");
    return host_bytes(1, integer(number.attr("numerator")), integer(number.attr("denominator")));
}

// Retain the original Python references, including views into an existing timeline.
// No untrusted __len__ is used to allocate a target vector.
std::vector<py::object> pin(py::handle items, size_t maximum = SIZE_MAX) {
    std::vector<py::object> refs;
    for (py::handle item : items) {
        CM_CHECK(refs.size() < maximum, "too many simulation results");
        refs.push_back(py::reinterpret_borrow<py::object>(item));
    }
    return refs;
}

std::vector<SimulationResult> convert_batch(py::handle values, size_t expected) {
    auto refs = pin(values, expected);
    CM_CHECK_EQ(refs.size(), expected, "expected one simulation result per plan");
    Bytes bytes = host_bytes(expected, sizeof(SimulationResult), 128);
    for (auto& ref : refs) bytes = host_bytes(1, copy_cost(ref.cast<const SimulationResult&>()), bytes);
    BudgetScope scope(active_account(), reserve(bytes), active_ledger());
    std::vector<SimulationResult> rows;
    rows.reserve(expected);
    for (auto& ref : refs) rows.push_back(ref.cast<const SimulationResult&>());
    return rows;
}

std::shared_ptr<TimelineEvent> make_event(py::object at, py::object rank, py::object phase, py::object kind,
                                          py::object resource, py::object allocation, py::object amount) {
    BudgetScope outer(active_account(), {}, active_ledger());
    auto bytes = host_bytes(1, exact_space(at), exact_space(amount));
    bytes = host_bytes(1, text_space(kind), bytes);
    BudgetScope scope(outer.account, reserve(bytes), outer.ledger);
    return std::make_shared<TimelineEvent>(at.cast<Exact>(), field_value<Index>(rank),
                                           field_value<Index>(phase), kind.cast<std::string>(),
                                           resource.cast<std::optional<Index>>(),
                                           allocation.cast<std::optional<Index>>(), amount.cast<Exact>());
}

std::shared_ptr<SimulationResult> make_result(py::object plan, py::object status, py::object step,
                                               py::object peaks, py::object timeline, py::object diagnostic,
                                               py::object mock) {
    BudgetScope outer(active_account(), {}, active_ledger());
    auto indices = pin(peaks);
    auto refs = pin(timeline);
    Bytes bytes = host_bytes(refs.size(), sizeof(TimelineEvent), text_space(diagnostic) + 512);
    bytes = host_bytes(indices.size(), sizeof(Bytes), bytes);
    if (!step.is_none()) bytes = host_bytes(1, exact_space(step), bytes);
    for (auto& ref : refs) bytes = host_bytes(1, copy_cost(ref.cast<const TimelineEvent&>()), bytes);
    BudgetScope scope(outer.account, reserve(bytes), outer.ledger);
    auto result = std::make_shared<SimulationResult>();
    result->plan = plan.cast<Plan>();
    result->status = status.cast<Status>();
    result->step_ns = step.cast<std::optional<TimeNs>>();
    result->diagnostic = diagnostic.cast<std::string>();
    result->mock = mock.cast<bool>();
    result->peak_bytes.reserve(indices.size());
    for (auto& item : indices) result->peak_bytes.push_back(field_value<Index>(item));
    result->timeline.reserve(refs.size());
    for (auto& item : refs) result->timeline.push_back(item.cast<const TimelineEvent&>());
    return result;
}

} // namespace

} // namespace costmodel::binding
