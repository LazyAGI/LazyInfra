#include "bindings/eval.hpp"

#include <pybind11/stl.h>

#include "bindings/publish.hpp"
#include "simulation/scoring.hpp"

namespace costmodel {
namespace py = pybind11;
namespace {

// Enter the budget before pybind11 copies the sequence, then hold the converted
// handles while computation runs without the GIL.
template<class Row> std::vector<Row> rows(py::handle sequence) {
    try {
        return py::cast<std::vector<Row>>(sequence);
    } catch (const py::cast_error& e) {
        throw py::type_error(e.what());
    }
}

py::object rank(const ExactEvaluator& evaluator, const Workload& workload, py::sequence results) {
    scoring::LocalBudget budget;
    auto batch = rows<Result>(results);
    Ranking ranking;
    {
        py::gil_scoped_release release;
        ranking = evaluator.rank(workload, batch);
    }
    return binding::publish(std::move(ranking));
}

} // namespace

namespace binding {

// Python dispatched any override before reaching super(). Calling a virtual
// method here would re-enter the override when it delegates through a helper.
void add_rejection(PlanEvaluator& evaluator, const Outcome& record) {
    scoring::LocalBudget budget;
    py::gil_scoped_release release;
    evaluator.PlanEvaluator::add_rejection(record);
}

void add_rejections(PlanEvaluator& evaluator, py::handle records) {
    scoring::LocalBudget budget;
    auto batch = rows<Outcome>(records);
    py::gil_scoped_release release;
    evaluator.add_rejections(std::move(batch));
}

void add_results(PlanEvaluator& evaluator, py::handle records) {
    scoring::LocalBudget budget;
    auto batch = rows<Outcome>(records);
    py::gil_scoped_release release;
    evaluator.PlanEvaluator::add_results(std::move(batch));
}

py::object finish(PlanEvaluator& evaluator) {
    scoring::LocalBudget budget;
    Prediction report;
    {
        py::gil_scoped_release release;
        report = evaluator.PlanEvaluator::finish();
    }
    return publish(std::move(report));
}

} // namespace binding

void bind_eval(py::module_& m) {
    py::class_<ExactEvaluator>(m, "_ExactEvaluator")
        .def(py::init<>())
        .def("rank", &rank, py::arg("workload"), py::arg("results"));
    m.attr("_eval") = m.attr("_ExactEvaluator");
}

} // namespace costmodel
