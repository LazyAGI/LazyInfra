#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "simulation/simulator.hpp"

namespace py = pybind11;

namespace costmodel {

// Decimal integers keep the whole numerator and denominator across the Python boundary.
py::object fraction(const Exact& value) {
    const auto make_fraction = py::module_::import("fractions").attr("Fraction");
    return make_fraction(py::int_(py::str(numerator(value).str())),
                         py::int_(py::str(denominator(value).str())));
}

PYBIND11_MODULE(native, module) {
    py::class_<DistributedIR, std::shared_ptr<DistributedIR>>(module, "DistributedIR")
        .def_readonly("candidate_id", &DistributedIR::candidate_id)
        .def_readonly("workload_id", &DistributedIR::workload_id)
        .def_property_readonly("rank_count", [](const DistributedIR& ir) { return ir.ranks.size(); })
        .def_property_readonly("phase_count", [](const DistributedIR& ir) { return ir.phases.size(); });

    py::class_<ExecutablePlan, std::shared_ptr<ExecutablePlan>>(module, "ExecutablePlan")
        .def_readonly("graph", &ExecutablePlan::graph)
        .def_readonly("plan_id", &ExecutablePlan::plan_id)
        .def_readonly("strategy", &ExecutablePlan::strategy);

    py::class_<ScheduleStrategy>(module, "ScheduleStrategy")
        .def("schedule", &ScheduleStrategy::schedule, py::arg("graph"),
             py::call_guard<py::gil_scoped_release>());

    py::enum_<Status>(module, "Status")
        .value("FEASIBLE", Status::feasible)
        .value("OUT_OF_MEMORY", Status::out_of_memory)
        .value("BLOCKED", Status::blocked)
        .value("INCOMPLETE", Status::incomplete);

    py::class_<TimelineEvent>(module, "TimelineEvent")
        .def_property_readonly("at_ns", [](const TimelineEvent& e) { return fraction(e.at_ns); })
        .def_readonly("rank", &TimelineEvent::rank)
        .def_readonly("phase", &TimelineEvent::phase)
        .def_readonly("kind", &TimelineEvent::kind)
        .def_readonly("resource", &TimelineEvent::resource)
        .def_readonly("allocation", &TimelineEvent::allocation)
        .def_property_readonly("amount", [](const TimelineEvent& e) { return fraction(e.amount); });

    py::class_<SimulationResult>(module, "SimulationResult")
        .def_readonly("plan", &SimulationResult::plan)
        .def_readonly("status", &SimulationResult::status)
        .def_property_readonly("step_ns", [](const SimulationResult& result) -> py::object {
            if (!result.step_ns) return py::none();
            return fraction(*result.step_ns);
        })
        .def_readonly("peak_bytes", &SimulationResult::peak_bytes)
        .def_readonly("diagnostic", &SimulationResult::diagnostic)
        .def_property_readonly("event_count", [](const SimulationResult& r) {
            return r.timeline.size();
        })
        .def("event", [](const SimulationResult& result, Index index) -> const TimelineEvent& {
            return result.timeline.at(index);
        }, py::arg("index"), py::return_value_policy::reference_internal);

    py::class_<Simulator>(module, "Simulator")
        .def("run_batch", [](const Simulator& simulator, const std::vector<Plan>& plans) {
            return simulator.run_batch(plans);
        }, py::arg("plans"), py::call_guard<py::gil_scoped_release>());
}

}  // namespace costmodel
