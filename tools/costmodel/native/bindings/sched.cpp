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
template<bool slot>
PyObject* with_budget(PyObject* context, PyObject* args, PyObject* kwargs) {
    try {
        auto parent = BudgetScope::current();
        BudgetScope scope(parent ? parent->account : nullptr, {}, active_ledger());
        // Signature errors happen before pybind11 can enter schedule_py.
        // Keep the outer call active through argument dispatch and translation.
        BindingCall entry(!slot);
        if constexpr (slot) {
            py::handle self = PyTuple_GET_SIZE(args) ? PyTuple_GET_ITEM(args, 0) : nullptr;
            if (!self && kwargs) self = PyDict_GetItemString(kwargs, "self");
            if (self && py::isinstance<ScheduleStrategy>(self))
                entry.attach(self.cast<const ScheduleStrategy*>());
        }
        auto* result = PyObject_Call(PyTuple_GET_ITEM(context, 0), args, kwargs);
        // The inner guards distinguish a strategy refusal from a conversion
        // that happened to raise the same exception.
        if (result || PyErr_ExceptionMatches(PyTuple_GET_ITEM(context, 1))) entry.accept();
        return result;
    } catch (const HostLimit& error) {
        PyErr_SetString(PyExc_MemoryError, error.what());
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (py::error_already_set& error) {
        error.restore();
    } catch (const py::cast_error& error) {
        PyErr_SetString(PyExc_TypeError, error.what());
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
    }
    return nullptr;
}

void wrap(py::handle owner, PyMethodDef& method, bool member, py::handle rejection) {
    auto context = py::make_tuple(owner.attr(method.ml_name), rejection);
    auto outer = py::reinterpret_steal<py::object>(PyCFunction_NewEx(&method, context.ptr(), nullptr));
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
    auto result = schedule_list(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) result[i] = publish_result(std::move(rows[i]));
    entry.accept();
    return result;
}

} // namespace

Lease schedule_storage(Bytes bytes) {
    auto* scope = BudgetScope::current();
    if (!scope) return {};
    // Owner, weak reference, release callback and capsule. GC headers have
    // two pointer-sized words each, except for the untracked capsule.
    bytes = host_bytes(1, bytes, sizeof(PyWeakReference) + PyCFunction_Type.tp_basicsize +
                                  PyCapsule_Type.tp_basicsize + 6 * sizeof(void*));
    return commit(split(scope->ticket, bytes), bytes);
}

void retain_storage(py::handle owner, Lease storage) {
    if (!storage.bytes()) return;
    // No Python reference back to the owner. Cleanup must also work when
    // the ledger is full, so the weakref callback only drops a reference.
    struct Charge {
        Lease storage;
        py::object reference;
    };
    static PyMethodDef release{"_release", [](PyObject* capsule, PyObject* ref) -> PyObject* {
        auto* charge = static_cast<Charge*>(PyCapsule_GetPointer(capsule, nullptr));
        if (!charge) return nullptr;
        if (charge->reference.ptr() == ref) charge->reference = {};
        Py_RETURN_NONE;
    }, METH_O, nullptr};
    auto held = std::make_unique<Charge>(std::move(storage));
    py::capsule capsule(held.get(), [](void* p) { delete static_cast<Charge*>(p); });
    auto* charge = held.release();
    auto callback = py::reinterpret_steal<py::object>(PyCFunction_New(&release, capsule.ptr()));
    if (!callback) throw py::error_already_set();
    charge->reference = py::weakref(owner, callback);
}

py::list schedule_list(size_t count) {
    if (count > PY_SSIZE_T_MAX) throw HostLimit();
    py::type cls = py::module_::import("costmodel.native").attr("_ScheduleList");
    // CPython rounds list(iterable) capacity up to an even number of slots.
    auto header = reinterpret_cast<PyTypeObject*>(cls.ptr())->tp_basicsize;
    auto bytes = host_bytes(count + count % 2, sizeof(PyObject*), header);
    auto storage = schedule_storage(bytes);
    auto repeat = py::module_::import("itertools").attr("repeat");
    auto result = cls(repeat(py::none(), count));
    retain_storage(result, std::move(storage));
    return py::reinterpret_borrow<py::list>(result);
}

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
    // A plain list cannot hold a weak reference to its allocation charge.
    py::dict attrs;
    attrs["__slots__"] = py::make_tuple("__weakref__");
    attrs["__module__"] = m.attr("__name__");
    auto type = py::module_::import("builtins").attr("type");
    m.attr("_ScheduleList") = type("_ScheduleList", py::make_tuple(py::type::of(py::list())), attrs);
    static auto dispatch = reinterpret_cast<PyCFunction>(with_budget<false>);
    static PyMethodDef schedule{"schedule", reinterpret_cast<PyCFunction>(with_budget<true>),
                                METH_VARARGS | METH_KEYWORDS, nullptr};
    static PyMethodDef generate{"generate_plans", dispatch, METH_VARARGS | METH_KEYWORDS, nullptr};
    static PyMethodDef apply{"_schedule", dispatch, METH_VARARGS | METH_KEYWORDS, nullptr};
    auto rejection = m.attr("StrategyRejected");
    wrap(m.attr("ScheduleStrategy"), schedule, true, rejection);
    wrap(m.attr("Scheduler"), generate, true, rejection);
    wrap(m, apply, false, rejection);
    m.def("_sched", [](bool split) {
        planning::EntryBudget budget;
        return schedule_handle(make_strategy(split));
    }, py::arg("split") = true);
}

} // namespace costmodel
