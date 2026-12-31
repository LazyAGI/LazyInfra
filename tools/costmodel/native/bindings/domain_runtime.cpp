#include "bindings/domain.hpp"
#include "compiler/compiler.hpp"
#include "simulation/simulator.hpp"
#include "bindings/results.hpp"
#include "planning/search.hpp"

#include <pybind11/typing.h>

namespace costmodel::binding {
namespace {

struct PythonStrategy : ScheduleStrategy, py::trampoline_self_life_support {
    Plan schedule(Graph graph) const override {
        py::gil_scoped_acquire lock;
        try {
            PYBIND11_OVERRIDE_PURE(Plan, ScheduleStrategy, schedule, graph);
        } catch (py::error_already_set& e) {
            if (e.matches(py::module_::import("costmodel.native").attr("StrategyRejected")))
                throw StrategyRejected(py::str(e.value()).cast<std::string>());
            throw;
        }
    }
};

Lease sequence_storage(size_t count, Bytes header) {
    auto* scope = BudgetScope::current();
    if (!scope) return {};
    auto bytes = host_bytes(count, sizeof(PyObject*), header + 2 * sizeof(void*));
    return commit(split(scope->ticket, bytes), bytes);
}

struct PythonSimulator : Simulator, py::trampoline_self_life_support {
    std::vector<SimulationResult> run_batch(std::span<const Plan> plans) const override {
        py::gil_scoped_acquire lock;
        auto storage = sequence_storage(plans.size(), sizeof(PyTupleObject));
        py::tuple batch(plans.size());
        for (size_t i = 0; i < plans.size(); ++i) batch[i] = py::cast(plans[i]);
        auto fn = py::get_override(this, "run_batch");
        if (!fn) throw py::type_error("Simulator.run_batch requires an implementation");
        return convert_batch(fn(batch), plans.size());
    }
};

void bind_graph(py::module_& m) {
    py::enum_<ResourceKind>(m, "ResourceKind")
        .value("SM_SLOTS", ResourceKind::sm_slots)
        .value("COMPUTE", ResourceKind::compute)
        .value("HBM", ResourceKind::hbm)
        .value("LINK", ResourceKind::link);
    record(m, "Resource", CM_FIELD(Resource, key), CM_FIELD(Resource, kind), CM_FIELD(Resource, capacity));
    record(m, "Demand", CM_FIELD(Demand, kind), CM_FIELD(Demand, amount));
    record(m, "RankWorkProfile", CM_FIELD(WorkProfile, launch_ns), CM_FIELD(WorkProfile, workspace_bytes),
           CM_FIELD(WorkProfile, demands));
    record(m, "Rank", CM_FIELD(Rank, device), CM_FIELD(Rank, capacity_bytes));
    record(m, "Allocation", CM_FIELD(Allocation, rank), CM_FIELD(Allocation, bytes),
           CM_FIELD(Allocation, persistent));
    record(m, "RankAccess", CM_FIELD(Access, value), CM_FIELD(Access, allocation), CM_FIELD(Access, version),
           CM_FIELD(Access, offset), CM_FIELD(Access, bytes));
    record(m, "RankPhase", CM_FIELD(Phase, rank), CM_FIELD(Phase, logical_id), CM_FIELD(Phase, profile),
           CM_FIELD(Phase, resources), CM_DEFAULT(Phase, predecessors, py::tuple()),
           CM_DEFAULT(Phase, reads, py::tuple()), CM_DEFAULT(Phase, writes, py::tuple()));
    record(m, "Exchange", CM_FIELD(Exchange, communicator), CM_FIELD(Exchange, kind), CM_FIELD(Exchange, endpoints));
    record(m, "DistributedIR", CM_FIELD(DistributedIR, candidate_id), CM_FIELD(DistributedIR, workload_id),
           CM_DEFAULT(DistributedIR, ranks, py::tuple()), CM_DEFAULT(DistributedIR, resources, py::tuple()),
           CM_DEFAULT(DistributedIR, profiles, py::tuple()),
           CM_DEFAULT(DistributedIR, allocations, py::tuple()),
           CM_DEFAULT(DistributedIR, phases, py::tuple()), CM_DEFAULT(DistributedIR, exchanges, py::tuple()),
           CM_DEFAULT(DistributedIR, static_ir, py::none()))
        .def_readonly("mock", &DistributedIR::mock)
        .def_readonly("hardware", &DistributedIR::hardware)
        .def_readonly("workload", &DistributedIR::workload)
        .def_readonly("candidate", &DistributedIR::candidate)
        .def_property_readonly("partitions", table(&DistributedIR::partitions))
        .def_property_readonly("by_microbatch", table(&DistributedIR::by_microbatch))
        .def_property_readonly("rank_count", [](const DistributedIR& ir) { return ir.ranks.size(); })
        .def_property_readonly("phase_count", [](const DistributedIR& ir) { return ir.phases.size(); });
    record(m, "Submission", CM_FIELD(Submission, phase), CM_FIELD(Submission, stream),
           CM_DEFAULT(Submission, waits, py::tuple()));
    record(m, "ExecutablePlan", Field{&ExecutablePlan::graph, py::arg("graph").none(false)},
           CM_FIELD(ExecutablePlan, plan_id), CM_FIELD(ExecutablePlan, strategy),
           CM_DEFAULT(ExecutablePlan, submissions, py::tuple()), CM_DEFAULT(ExecutablePlan, mock, false));
    py::classh<ScheduleStrategy, PythonStrategy>(m, "ScheduleStrategy")
        .def(py::init<>())
        .def("schedule", &ScheduleStrategy::schedule, py::arg("graph").none(false),
             py::call_guard<py::gil_scoped_release>());
    m.def("_schedule", &Scheduler::apply, py::arg("graph").none(false), py::arg("strategies"),
          py::call_guard<py::gil_scoped_release>());
}

#define CM_STATE(Type, field)                                                                                \
    def_property(#field, snapshot(&Type::field), [](Type& self, decltype(Type::field) rows) {                \
        if constexpr (std::is_same_v<Type, RunState>)                                                        \
            CM_CHECK_EQ(rows.size(), self.field.size(), "wrong row count for " #field);                      \
        self.field = std::move(rows);                                                                        \
    }).def("set_" #field, [](Type& self, size_t index, decltype(Type::field)::value_type item) {             \
        self.field.at(index) = std::move(item);                                                              \
    })

void bind_state(py::module_& m) {
    using Indices = std::vector<Index>;
    py::classh<RankState>(m, "RankState")
        .def(py::init<Indices, Indices, std::vector<Exact>, Indices, Bytes, Bytes>(),
             py::arg("stream_cursors") = py::tuple(), py::arg("missing_predecessors") = py::tuple(),
             py::arg("remaining_work") = py::tuple(), py::arg("remaining_uses") = py::tuple(),
             py::arg("live_bytes") = 0, py::arg("peak_bytes") = 0)
        .CM_STATE(RankState, stream_cursors)
        .CM_STATE(RankState, missing_predecessors)
        .CM_STATE(RankState, remaining_work)
        .CM_STATE(RankState, remaining_uses)
        .def_readwrite("live_bytes", &RankState::live_bytes)
        .def_readwrite("peak_bytes", &RankState::peak_bytes);

    auto run = py::classh<RunState>(m, "RunState");
    run.def(py::init([](Plan plan, TimeNs now, std::optional<std::vector<RankState>> ranks) {
            const auto& graph = *plan->graph;
            RunState state{std::move(plan), std::move(now)};
            if (ranks) state.ranks = std::move(*ranks);
            else state.ranks.resize(graph.ranks.size());
            CM_CHECK_EQ(state.ranks.size(), graph.ranks.size(), "expected one state per rank");
            state.ready_endpoints.resize(graph.exchanges.size());
            state.active_phases.resize(graph.resources.size());
            return state;
        }), py::arg("plan").none(false), py::arg("now_ns") = 0, py::arg("ranks") = py::none())
        .def_readonly("plan", &RunState::plan)
        .def_readwrite("now_ns", &RunState::now_ns)
        .CM_STATE(RunState, ready_endpoints)
        .CM_STATE(RunState, active_phases);
    expose(run, "ranks", &RunState::ranks);
}

}  // namespace

void bind_runtime(py::module_& m) {
    bind_graph(m);
    bind_state(m);
    py::enum_<Status>(m, "Status")
        .value("FEASIBLE", Status::feasible)
        .value("OUT_OF_MEMORY", Status::out_of_memory)
        .value("BLOCKED", Status::blocked)
        .value("INCOMPLETE", Status::incomplete);
    py::classh<TimelineEvent>(m, "TimelineEvent")
        .def(py::init(&make_event), py::arg("at_ns"), py::arg("rank"), py::arg("phase"), py::arg("kind"),
             py::arg("resource") = py::none(), py::arg("allocation") = py::none(), py::arg("amount") = 0)
        .def_readonly("at_ns", &TimelineEvent::at_ns)
        .def_readonly("rank", &TimelineEvent::rank)
        .def_readonly("phase", &TimelineEvent::phase)
        .def_readonly("kind", &TimelineEvent::kind)
        .def_readonly("resource", &TimelineEvent::resource)
        .def_readonly("allocation", &TimelineEvent::allocation)
        .def_readonly("amount", &TimelineEvent::amount);
    py::classh<SimulationResult>(m, "SimulationResult")
        .def(py::init(&make_result),
             py::arg("plan").none(false), py::arg("status"), py::arg("step_ns") = py::none(),
             py::arg("peak_bytes") = py::tuple(), py::arg("timeline") = py::tuple(),
             py::arg("diagnostic") = "", py::arg("mock") = false)
        .def_readonly("mock", &SimulationResult::mock)
        .def_readonly("plan", &SimulationResult::plan)
        .def_readonly("status", &SimulationResult::status)
        .def_readonly("step_ns", &SimulationResult::step_ns)
        .def_property_readonly("peak_bytes", table(&SimulationResult::peak_bytes))
        .def_property_readonly("timeline", table(&SimulationResult::timeline))
        .def_readonly("diagnostic", &SimulationResult::diagnostic)
        .def_property_readonly("event_count", [](const SimulationResult& r) { return r.timeline.size(); })
        .def(
            "event",
            [](const SimulationResult& r, Index i) -> const TimelineEvent& { return r.timeline.at(i); },
            py::arg("index"), py::return_value_policy::reference_internal);
    py::classh<Simulator, PythonSimulator>(m, "Simulator")
        .def(py::init<>())
        .def("run_batch", [](const Simulator& simulator, const std::vector<Plan>& plans) {
            std::vector<SimulationResult> rows;
            {
                py::gil_scoped_release release;
                rows = simulator.run_batch(plans);
            }
            auto storage = sequence_storage(rows.size(), sizeof(PyListObject));
            py::typing::List<SimulationResult> results(rows.size());
            for (size_t i = 0; i < rows.size(); ++i) {
                if (BudgetScope::current()) results[i] = publish(std::move(rows[i]));
                else results[i] = py::cast(std::move(rows[i]));
            }
            return results;
        }, py::arg("plans"));
}

}  // namespace costmodel::binding
