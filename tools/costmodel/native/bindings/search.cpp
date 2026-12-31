#include "bindings/search.hpp"
#include "bindings/convert.hpp"
#include "bindings/models.hpp"
#include "bindings/publish.hpp"
#include "planning/planner.hpp"

namespace costmodel {
namespace {

py::list decisions(auto compute) {
    std::vector<ParallelCandidate> rows;
    {
        py::gil_scoped_release release;
        rows = compute();
    }
    py::list result(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) result[i] = binding::publish(std::move(rows[i]));
    return result;
}

} // namespace

void bind_search(py::module_& m) {
    using namespace py::literals;
    py::classh<SearchPlanner, ParallelPlanner>(m, "_SearchPlanner", py::multiple_inheritance())
        .def("screen",
             [](const SearchPlanner& planner, const flow::ModelIR& model, const Workload& workload,
                const HardwareModel& hardware, const SearchConstraints& constraints) {
                 BudgetScope conversion({}, {}, active_ledger());
                 return decisions([&] { return planner.screen(model, workload, hardware, constraints); });
             },
             "model"_a, "workload"_a, "hardware"_a, "constraints"_a)
        .def("search",
             [](const SearchPlanner& planner, const BoundModels& models, std::shared_ptr<const Workload> w,
                Hardware h, py::object space) {
                 CM_CHECK(!models.callback, "model callback snapshot cannot escape its request");
                 BudgetScope conversion({}, {}, active_ledger());
                 auto rows = space.cast<std::vector<ParallelCandidate>>();
                 return decisions([&] { return planner.search(models, std::move(w), std::move(h), rows); });
             },
             "graphs"_a, "workload"_a.none(false), "hardware"_a.none(false), "space"_a);
    m.def("_search", [] { return std::make_shared<SearchPlanner>(); });
}

} // namespace costmodel
