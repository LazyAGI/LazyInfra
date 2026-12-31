#include "bindings/sched.hpp"

#include <pybind11/stl.h>

#include "bindings/publish.hpp"
#include "common/identity.hpp"
#include "planning/scheduling.hpp"

namespace costmodel {
namespace py = pybind11;
namespace {

using planning::BindingCall;

// Account for the dispatcher itself, including the first conversions on
// foreign Python threads before a tracked slot identifies its request.
PyObject* with_budget(PyObject* function, PyObject* args, PyObject* kwargs) {
    try {
        auto parent = BudgetScope::current();
        BudgetScope scope(parent ? parent->account : nullptr, {}, active_ledger());
        return PyObject_Call(function, args, kwargs);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

void wrap(py::handle owner, PyMethodDef& method, bool member) {
    auto inner = owner.attr(method.ml_name);
    auto outer = py::reinterpret_steal<py::object>(PyCFunction_NewEx(&method, inner.ptr(), nullptr));
    if (!outer) throw py::error_already_set();
    if (member) outer = py::reinterpret_steal<py::object>(PyInstanceMethod_New(outer.ptr()));
    if (!outer) throw py::error_already_set();
    owner.attr(method.ml_name) = outer;
}

Graph graph_arg(const py::object& object) {
    if (!py::isinstance<DistributedIR>(object)) throw py::type_error("expected DistributedIR");
    return object.cast<Graph>();
}

py::object publish_result(const Plan& plan) {
    return schedule_handle(plan);
}

py::object publish_result(Scheduled row) {
    return binding::publish(std::move(row));
}

template <class Invoke>
py::object subtable_py(const py::object& graph, const py::object& strategies, Invoke invoke) {
    BindingCall entry;
    if (!py::detail::object_is_convertible_to_std_vector(strategies))
        throw py::type_error("expected a sequence of strategies");
    Scheduler::Strategies selected;
    bool invalid = false;
    for (auto item : strategies) {
        if (item.is_none()) {
            selected.push_back(nullptr);
        } else if (!py::isinstance<ScheduleStrategy>(item)) {
            invalid = true;
        } else {
            auto rule = item.cast<std::shared_ptr<const ScheduleStrategy>>();
            entry.attach(rule.get());
            selected.push_back(std::move(rule));
        }
    }
    entry.check_sources();
    if (invalid) throw py::type_error("expected ScheduleStrategy");
    auto input = graph_arg(graph);
    entry.check_table(input, selected);
    auto rows = [&] {
        py::gil_scoped_release unlock;
        return invoke(input, selected, entry);
    }();
    py::list result(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) result[i] = publish_result(std::move(rows[i]));
    entry.accept();
    return result;
}

} // namespace

py::object schedule_py(const ScheduleStrategy& rule, py::object graph) {
    BindingCall entry(false);
    entry.attach(&rule);
    entry.check_sources();
    auto input = graph_arg(graph);
    Plan plan;
    try {
        py::gil_scoped_release unlock;
        plan = rule.schedule(input);
    } catch (const StrategyRejected&) {
        entry.accept();
        throw;
    }
    CM_CHECK(owned(plan) && original(plan->graph, input), "strategy returned an invalid plan");
    auto result = publish_result(plan);
    entry.accept();
    return result;
}

py::object generate_py(const Scheduler& scheduler, py::object graph, py::object strategies) {
    return subtable_py(graph, strategies,
        [&](const Graph& input, const Scheduler::Strategies& rules, BindingCall&) {
            return scheduler.Scheduler::generate_plans(input, rules);
        });
}

py::object apply_py(py::object graph, py::object strategies) {
    return subtable_py(graph, strategies,
        [](const Graph& input, const Scheduler::Strategies& rules, BindingCall& entry) {
            try {
                return Scheduler::apply(input, rules);
            } catch (const StrategyRejected&) {
                entry.accept();
                throw;
            }
        });
}

void bind_sched(py::module_& m) {
    static auto dispatch = reinterpret_cast<PyCFunction>(with_budget);
    static PyMethodDef schedule{"schedule", dispatch, METH_VARARGS | METH_KEYWORDS, nullptr};
    static PyMethodDef generate{"generate_plans", dispatch, METH_VARARGS | METH_KEYWORDS, nullptr};
    static PyMethodDef apply{"_schedule", dispatch, METH_VARARGS | METH_KEYWORDS, nullptr};
    wrap(m.attr("ScheduleStrategy"), schedule, true);
    wrap(m.attr("Scheduler"), generate, true);
    wrap(m, apply, false);
    m.def("_sched", [](bool split) { return schedule_handle(make_strategy(split)); }, py::arg("split") = true);
}

} // namespace costmodel
