#include "bindings/domain.hpp"
#include "bindings/convert.hpp"
#include "planning/search.hpp"
#include "simulation/evaluation.hpp"

namespace costmodel {

void bind_domain(pybind11::module_& m) {
    using namespace binding;
    record(m, "Device", CM_FIELD(Device, device_id), CM_FIELD(Device, nvlink_domain),
           CM_FIELD(Device, available_bytes), CM_FIELD(Device, sm_count),
           CM_FIELD(Device, ops_per_ns), CM_FIELD(Device, hbm_bytes_per_ns));
    record(m, "Link", CM_FIELD(Link, source), CM_FIELD(Link, destination),
           CM_FIELD(Link, resource_id), CM_FIELD(Link, bytes_per_ns), CM_FIELD(Link, latency_ns));
    record(m, "HardwareModel", CM_FIELD(HardwareModel, devices), CM_FIELD(HardwareModel, links),
           CM_DEFAULT(HardwareModel, mock, false));
    record(m, "Measurement", CM_FIELD(Measurement, resource_id), CM_FIELD(Measurement, operation),
           CM_FIELD(Measurement, units), CM_FIELD(Measurement, elapsed_ns));
    m.def("token_capacity", &token_capacity);
    record(m, "Microbatch", CM_FIELD(Microbatch, sequence_lengths), CM_FIELD(Microbatch, effective_tokens),
           CM_DEFAULT(Microbatch, inputs, py::dict()), CM_DEFAULT(Microbatch, symbols, py::dict()),
           CM_DEFAULT(Microbatch, format, "Padded"))
        .def(py::init([](py::object lengths, flow::Json inputs, flow::Json symbols, std::string format) {
            auto sizes = field_value<std::vector<Index>>(lengths);
            const auto tokens = token_count(sizes);
            return Microbatch{std::move(sizes), tokens, std::move(inputs), std::move(symbols), std::move(format)};
        }), py::arg("sequence_lengths"), py::kw_only(), py::arg("inputs") = py::dict(),
            py::arg("symbols") = py::dict(), py::arg("format") = "Padded");
    py::classh<flow::LogicalInput>(m, "LogicalInput")
        .def_readonly("inputs", &flow::LogicalInput::inputs)
        .def_readonly("symbols", &flow::LogicalInput::symbols);
    record(m, "Workload", CM_FIELD(Workload, workload_id), CM_FIELD(Workload, microbatches))
        .def("logical_inputs", &Workload::logical_inputs)
        .def_property_readonly("tokens_per_step", &Workload::tokens_per_step);
    record(m, "SearchConstraints", CM_FIELD(SearchConstraints, allowed_degrees),
           CM_FIELD(SearchConstraints, domain_local_axes), CM_FIELD(SearchConstraints, state_bytes_per_parameter),
           CM_FIELD(SearchConstraints, reserve_bytes_per_rank));
    record(m, "ParallelCandidate", CM_FIELD(ParallelCandidate, candidate_id),
           CM_FIELD(ParallelCandidate, mesh), CM_DEFAULT(ParallelCandidate, device_by_rank, py::tuple()),
           CM_DEFAULT(ParallelCandidate, stage_by_layer, py::dict()),
           CM_DEFAULT(ParallelCandidate, replica_by_microbatch, py::tuple()),
           CM_DEFAULT(ParallelCandidate, estimated_bytes_by_rank, py::tuple()),
           CM_DEFAULT(ParallelCandidate, estimated_step_ns, py::none()),
           CM_DEFAULT(ParallelCandidate, policy, py::dict()), CM_DEFAULT(ParallelCandidate, rejection, ""));

    bind_runtime(m);
    record(m, "Evaluation", CM_FIELD(Evaluation, result), CM_FIELD(Evaluation, tokens_per_second));
    record(m, "Ranking", CM_FIELD(Ranking, feasible), CM_FIELD(Ranking, best_by_candidate),
           CM_FIELD(Ranking, rejected));
    record(m, "Prediction", CM_FIELD(Prediction, ranking), CM_FIELD(Prediction, elapsed_ns),
           CM_FIELD(Prediction, stage_ns), CM_FIELD(Prediction, cache_hits),
           CM_FIELD(Prediction, cache_misses), CM_DEFAULT(Prediction, mock, false),
           CM_DEFAULT(Prediction, cache, true), CM_DEFAULT(Prediction, models, py::tuple()),
           CM_DEFAULT(Prediction, by_microbatch, py::tuple()), CM_DEFAULT(Prediction, graphs, py::tuple()),
           CM_DEFAULT(Prediction, outcomes, py::tuple()), CM_DEFAULT(Prediction, batch_sizes, py::tuple()),
           CM_DEFAULT(Prediction, calls, py::dict()));
}

}  // namespace costmodel
