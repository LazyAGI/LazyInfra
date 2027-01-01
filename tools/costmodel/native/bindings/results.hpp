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
        return host_allocation_bound(host_bytes(integer.capacity(), 4 * sizeof(*integer.limbs())));
    };
    return host_bytes(1, limbs(value.backend().num()), limbs(value.backend().denom()));
}

Bytes string_storage(Bytes length) {
    if (length <= std::string{}.capacity()) return 0;
    return host_allocation_bound(host_bytes(2, length, sizeof(std::string) + 2));
}

Bytes result_arrays(size_t events, size_t peaks) {
    auto timeline = host_allocation_bound(host_bytes(events, sizeof(TimelineEvent)));
    auto peak_bytes = host_allocation_bound(host_bytes(peaks, sizeof(Bytes)));
    return host_bytes(1, timeline, peak_bytes);
}

Bytes copy_cost(const TimelineEvent& event) {
    Bytes bytes = host_bytes(1, copy_cost(event.at_ns), copy_cost(event.amount));
    return host_bytes(1, string_storage(event.kind.size()), bytes);
}

Bytes copy_cost(const SimulationResult& result) {
    Bytes bytes = result_arrays(result.timeline.size(), result.peak_bytes.size());
    bytes = host_bytes(1, string_storage(result.diagnostic.size()), bytes);
    if (result.step_ns) bytes = host_bytes(1, copy_cost(*result.step_ns), bytes);
    for (auto& event : result.timeline) bytes = host_bytes(1, copy_cost(event), bytes);
    return bytes;
}

Bytes text_space(py::handle text) {
    if (!PyUnicode_Check(text.ptr())) throw py::type_error("expected a string");
    auto utf8 = host_bytes(4, PyUnicode_GET_LENGTH(text.ptr()));
    return host_bytes(1, string_storage(utf8), host_bytes(1, utf8, 256));
}

Bytes exact_space(py::handle number) {
    auto integer = [](py::handle n) {
        if (!PyLong_Check(n.ptr()) || PyBool_Check(n.ptr())) throw py::type_error("expected exact integer");
        return host_bytes(4, integer_bits(n), 256);
    };
    if (PyLong_Check(number.ptr())) return integer(number);
    if (!py::isinstance(number, py::module_::import("fractions").attr("Fraction")))
        throw py::type_error("expected integer or Fraction");
    return host_bytes(1, integer(number.attr("numerator")), integer(number.attr("denominator")));
}

template<class T> T result_field(py::handle value, const char* name) {
    try {
        return value.cast<T>();
    } catch (const py::cast_error&) {
        throw py::type_error(std::string("invalid type for ") + name);
    }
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
    std::optional<BudgetScope> entry;
    if (!BudgetScope::current()) entry.emplace();
    auto refs = pin(values, expected);
    CM_CHECK_EQ(refs.size(), expected, "expected one simulation result per plan");
    Bytes bytes = host_allocation_bound(host_bytes(expected, sizeof(SimulationResult)));
    for (auto& ref : refs)
        bytes = host_bytes(1, copy_cost(result_field<const SimulationResult&>(ref, "run_batch result")), bytes);
    BudgetScope scope(active_account(), reserve(bytes), active_ledger());
    std::vector<SimulationResult> rows;
    rows.reserve(expected);
    for (auto& ref : refs) rows.push_back(result_field<const SimulationResult&>(ref, "run_batch result"));
    return rows;
}

std::shared_ptr<TimelineEvent> make_event(py::object at, py::object rank, py::object phase, py::object kind,
                                          py::object resource, py::object allocation, py::object amount) {
    BudgetScope outer(active_account(), {}, active_ledger());
    auto bytes = host_bytes(1, exact_space(at), exact_space(amount));
    bytes = host_bytes(1, text_space(kind), bytes);
    BudgetScope scope(outer.account, reserve(bytes), outer.ledger);
    return std::make_shared<TimelineEvent>(
        at.cast<Exact>(), field_value<Index>(rank), field_value<Index>(phase), kind.cast<std::string>(),
        result_field<std::optional<Index>>(resource, "resource"),
        result_field<std::optional<Index>>(allocation, "allocation"), amount.cast<Exact>());
}

std::shared_ptr<SimulationResult> make_result(py::object plan, py::object status, py::object step,
                                               py::object peaks, py::object timeline, py::object diagnostic,
                                               py::object mock) {
    BudgetScope outer(active_account(), {}, active_ledger());
    auto indices = pin(peaks);
    auto refs = pin(timeline);
    Bytes bytes = host_bytes(1, result_arrays(refs.size(), indices.size()), 512);
    bytes = host_bytes(1, text_space(diagnostic), bytes);
    if (!step.is_none()) bytes = host_bytes(1, exact_space(step), bytes);
    for (auto& ref : refs)
        bytes = host_bytes(1, copy_cost(result_field<const TimelineEvent&>(ref, "timeline")), bytes);
    BudgetScope scope(outer.account, reserve(bytes), outer.ledger);
    auto result = std::make_shared<SimulationResult>();
    result->plan = result_field<Plan>(plan, "plan");
    result->status = result_field<Status>(status, "status");
    result->step_ns = step.cast<std::optional<TimeNs>>();
    result->diagnostic = diagnostic.cast<std::string>();
    result->mock = result_field<bool>(mock, "mock");
    result->peak_bytes.reserve(indices.size());
    for (auto& item : indices) result->peak_bytes.push_back(field_value<Index>(item));
    result->timeline.reserve(refs.size());
    for (auto& item : refs) result->timeline.push_back(result_field<const TimelineEvent&>(item, "timeline"));
    return result;
}

} // namespace

} // namespace costmodel::binding
