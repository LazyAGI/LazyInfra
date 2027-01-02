#pragma once

#include <optional>
#include <pybind11/pybind11.h>
#include <vector>

#include "bindings/models.hpp"
#include "bindings/publish.hpp"

namespace costmodel {
struct RankCompiler;
struct SearchPlanner;

namespace binding {

// Restrict the shared-pointer adapter to handles exported by this extension.
// This includes aliases returned by record properties and Python callbacks.
template<class T, class... Types>
constexpr bool handle_of = (std::is_same_v<std::remove_cv_t<T>, Types> || ...);

template<class T>
concept BoundHandle = handle_of<T,
    BoundModels, DistributedIR, ExecutablePlan, HardwareModel, Workload, ParallelCandidate,
    ScheduleStrategy, Simulator, RankCompiler, SearchPlanner, SimulationResult,
    flow::ModelIR, flow::PartitionedIR, flow::GradientTargets,
    flow::Op, flow::Schema, flow::InferContext, flow::BackwardContext, flow::PartitionContext,
    flow::WorkloadContext, flow::Phase, flow::Transfer, flow::Mesh, flow::TensorSpec,
    flow::LocalTensorSpec>;

template<BoundHandle T> inline constexpr bool caster_registers_handle<T> = true;

// A Python HardwareModel subclass can point back to the request, report or a
// graph. Make pybind11's keep-alive references visible to cyclic GC without
// giving immutable records an instance dictionary.
inline void visit_owners(PyHeapTypeObject* type) {
    namespace detail = pybind11::detail;
    type->ht_type.tp_flags |= Py_TPFLAGS_HAVE_GC;
    type->ht_type.tp_traverse = [](PyObject* self, visitproc visit, void* arg) {
        Py_VISIT(Py_TYPE(self));
        if (!reinterpret_cast<detail::instance*>(self)->has_patients) return 0;
        return detail::with_internals([&](detail::internals& state) {
            auto it = state.patients.find(self);
            if (it != state.patients.end())
                for (auto* ref : it->second) Py_VISIT(ref);
            return 0;
        });
    };
    type->ht_type.tp_clear = [](PyObject* self) {
        if (reinterpret_cast<detail::instance*>(self)->has_patients) detail::clear_patients(self);
        return 0;
    };
}

template<class T> auto record_class(pybind11::module_& m, const char* name) {
    if constexpr (handle_of<T, PredictRequest, Prediction, DistributedIR>)
        return pybind11::classh<T>(m, name, pybind11::custom_type_setup(visit_owners));
    else
        return pybind11::classh<T>(m, name);
}

} // namespace binding
} // namespace costmodel

namespace pybind11::detail {

// pybind11 3.x stores the pointee in an owning Python instance before it
// registers the instance and installs the shared holder. If registration
// throws, cleanup can delete the raw pointer while its original owner lives.
// Cover the node and grow the registry before that handoff.
template<costmodel::binding::BoundHandle T>
class type_caster<std::shared_ptr<T>> : public copyable_holder_caster<T, std::shared_ptr<T>> {
    using Base = copyable_holder_caster<T, std::shared_ptr<T>>;

  public:
    using Base::Base;
    using Base::cast;

    static handle cast(const std::shared_ptr<T>& value, return_value_policy policy, handle parent) {
        constexpr bool is_graph = costmodel::binding::handle_of<T, costmodel::DistributedIR>;
        auto* outer = costmodel::BudgetScope::current();
        if (!value || (!outer && !is_graph)) return Base::cast(value, policy, parent);
        // An existing wrapper needs no new node. Pin it while the original
        // caster checks the policy and parent. Polymorphic casts can register
        // a different subobject, so leave that lookup to pybind11.
        if constexpr (!std::is_polymorphic_v<T>) {
            if (auto* info = get_type_info(typeid(T))) {
                auto* ptr = const_cast<std::remove_cv_t<T>*>(value.get());
                auto owner = reinterpret_steal<object>(find_registered_python_instance(ptr, info));
                if (owner) return Base::cast(value, policy, parent);
            }
        }

        std::optional<costmodel::BudgetScope> registration;
        if (outer) {
            auto ticket = costmodel::binding::reserve_registration(*outer, value.get());
            registration.emplace(outer->account, std::move(ticket), outer->ledger);
        }
        if constexpr (is_graph) {
            if (value->hardware) {
                // A shared graph owns itself. Pin its hardware directly, so
                // keeping plan.graph cannot form a cycle through the plan.
                if (policy == return_value_policy::reference_internal)
                    policy = return_value_policy::automatic;
                auto graph = reinterpret_steal<object>(Base::cast(value, policy, parent));
                if (graph) costmodel::binding::keep_reference(graph, pybind11::cast(value->hardware));
                return graph.release();
            }
        }
        return Base::cast(value, policy, parent);
    }
};

} // namespace pybind11::detail
