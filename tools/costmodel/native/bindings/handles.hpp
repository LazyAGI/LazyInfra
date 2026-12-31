#pragma once

#include <pybind11/pybind11.h>

#include "bindings/models.hpp"
#include "common/budget.hpp"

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

} // namespace binding
} // namespace costmodel

namespace pybind11::detail {

// pybind11 3.x stores the pointee in an owning Python instance before it
// registers the instance and installs the shared holder. If registration
// throws, cleanup can delete the raw pointer while its original owner lives.
// Cover the node and grow the registry before that handoff. A prepaid ticket
// from publish() or schedule_handle() transfers directly to this scope.
template<costmodel::binding::BoundHandle T>
class type_caster<std::shared_ptr<T>> : public copyable_holder_caster<T, std::shared_ptr<T>> {
    using Base = copyable_holder_caster<T, std::shared_ptr<T>>;

  public:
    using Base::Base;
    using Base::cast;

    static handle cast(const std::shared_ptr<T>& value, return_value_policy policy, handle parent) {
        auto* outer = costmodel::BudgetScope::current();
        if (!outer || !value) return Base::cast(value, policy, parent);
        constexpr costmodel::Bytes node = 512;
        const bool full = with_instance_map(value.get(), [](auto& instances) {
            return instances.size() >= instances.bucket_count();
        });
        if (!full && outer->ticket.bytes() >= node) return Base::cast(value, policy, parent);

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

        auto ticket = costmodel::split(outer->ticket, node);
        if (full) {
            with_instance_map(value.get(), [](auto& instances) {
                instances.reserve(2 * instances.size() + 1);
            });
        }
        costmodel::BudgetScope registration(outer->account, std::move(ticket), outer->ledger);
        return Base::cast(value, policy, parent);
    }
};

} // namespace pybind11::detail
