#include "bindings/sched.hpp"
#include <pybind11/functional.h>

#include "bindings/delegate.hpp"

#include "bindings/convert.hpp"
#include "bindings/publish.hpp"
#if __has_include("bindings/eval.hpp")
#include "bindings/eval.hpp"
#endif
#include "bindings/domain.hpp"
#include "bindings/models.hpp"

namespace costmodel {
void bind_assembly_impl(py::module_&, std::shared_ptr<flow::Registry>);
namespace {

struct PythonPlanner : ParallelPlanner, py::trampoline_self_life_support {
    std::vector<ParallelCandidate> search(const flow::ModelSet& graphs,
                                          std::shared_ptr<const Workload> w,
                                          std::shared_ptr<const HardwareModel> h,
                                          const std::vector<ParallelCandidate>& space) const override {
        py::gil_scoped_acquire lock;
        if (auto fn = py::get_override(this, "search")) {
            binding::Frame frame(this, graphs, w, h, &space, nullptr);
            return frame.checked([&] {
                auto result = fn(frame.models, w, h, binding::publish_rows(space));
                frame.check();
                return result.cast<binding::Candidates>();
            });
        }
        py::gil_scoped_release release;
        return binding::search(*this, graphs, std::move(w), std::move(h), space);
    }
};

struct PythonCompiler : DistributedCompiler, py::trampoline_self_life_support {
    Graph compile(const flow::ModelSet& graphs, std::shared_ptr<const Workload> w,
                  std::shared_ptr<const HardwareModel> h, const ParallelCandidate& candidate,
                  Graph previous) const override {
        py::gil_scoped_acquire lock;
        if (auto fn = py::get_override(this, "compile")) {
            binding::Frame frame(this, graphs, w, h, nullptr, &candidate, std::move(previous));
            return frame.checked([&] {
                try {
                    auto result = fn(frame.models, w, h, binding::publish(candidate));
                    frame.check();
                    return result.cast<Graph>();
                } catch (py::error_already_set& e) {
                    frame.check();
                    if (!e.matches(py::module_::import("costmodel.native").attr("CandidateRejected"))) throw;
                    CandidateRejected rejection(py::str(e.value()).cast<std::string>());
                    rejection.attempts = std::move(frame.models->attempts);
                    throw rejection;
                }
            });
        }
        py::gil_scoped_release release;
        return binding::compile(*this, graphs, std::move(w), std::move(h), candidate, std::move(previous));
    }
};

struct PythonScheduler : Scheduler, py::trampoline_self_life_support {
    std::vector<Scheduled> generate_plans(Graph graph, const Strategies& selected) const override {
        py::gil_scoped_acquire lock;
        if (auto fn = py::get_override(this, "generate_plans")) {
            auto rules = schedule_list(selected.size());
            for (size_t i = 0; i < selected.size(); ++i) rules[i] = schedule_handle(selected[i]);
            return fn(schedule_handle(graph), rules).cast<std::vector<Scheduled>>();
        }
        py::gil_scoped_release release;
        return Scheduler::generate_plans(std::move(graph), selected);
    }
};

struct PythonEvaluator : PlanEvaluator, py::trampoline_self_life_support {
    void add_rejection(Outcome record) override {
        py::gil_scoped_acquire lock;
        if (auto fn = py::get_override(this, "add_rejection")) {
            fn(binding::publish(std::move(record)));
            return;
        }
        py::gil_scoped_release release;
        PlanEvaluator::add_rejection(std::move(record));
    }
    void add_results(std::vector<Outcome> records) override {
        py::gil_scoped_acquire lock;
        if (auto fn = py::get_override(this, "add_results")) {
            fn(binding::publish_rows(std::move(records)));
            return;
        }
        py::gil_scoped_release release;
        PlanEvaluator::add_results(std::move(records));
    }
    Prediction finish() override { PYBIND11_OVERRIDE(Prediction, PlanEvaluator, finish); }
};

} // namespace

void bind_predict(py::module_& m, std::shared_ptr<flow::Registry> registry) {
    using namespace binding;
    using namespace py::literals;
    using Release = py::call_guard<py::gil_scoped_release>;
    py::register_exception<CandidateRejected>(m, "CandidateRejected", PyExc_ValueError);
    py::exception<StrategyRejected>(m, "StrategyRejected", PyExc_ValueError);
    py::register_local_exception_translator([](std::exception_ptr failure) {
        try {
            if (failure) std::rethrow_exception(failure);
        } catch (const StrategyRejected& error) {
            auto type = py::module_::import("costmodel.native").attr("StrategyRejected");
            auto text = error.message();
            py::set_error(type, py::str(text.data(), text.size()));
        }
    });
    record(m, "PredictRequest", CM_FIELD(PredictRequest, program), CM_FIELD(PredictRequest, arguments),
           CM_FIELD(PredictRequest, goals), CM_FIELD(PredictRequest, models),
           CM_FIELD(PredictRequest, workload), CM_FIELD(PredictRequest, hardware),
           CM_FIELD(PredictRequest, search_space), CM_FIELD(PredictRequest, strategies),
           CM_DEFAULT(PredictRequest, batch_size, 4), CM_DEFAULT(PredictRequest, cache, true),
           CM_DEFAULT(PredictRequest, prepared, py::none()));
    record(m, "Outcome", CM_FIELD(Outcome, order), CM_FIELD(Outcome, candidate_id), CM_FIELD(Outcome, stage),
           CM_FIELD(Outcome, reason), CM_DEFAULT(Outcome, strategy_index, py::none()),
           CM_DEFAULT(Outcome, result, py::none()));
    py::classh<BoundModels>(m, "ModelSet")
        .def_property_readonly("models", table<BoundModels, flow::Model>(&BoundModels::models))
        .def_property_readonly("by_microbatch", table<BoundModels, size_t>(&BoundModels::by_microbatch))
        .def_readonly("cache", &BoundModels::cache);
    m.def(
        "build_many",
        [registry](const PredictRequest& r) {
            CM_CHECK(r.workload, "missing workload");
            return BoundModels{flow::ModelIRBuilder(*registry).build_many(
                r.program, r.workload->logical_inputs(), r.goals, r.arguments, r.models, r.cache)};
        },
        Release());
    bind_assembly_impl(m, registry);
    py::classh<ParallelPlanner, PythonPlanner>(m, "ParallelPlanner")
        .def(py::init_alias<>())
        .def("search", &delegate_search, "graphs"_a, "workload"_a, "hardware"_a, "space"_a);
    py::classh<DistributedCompiler, PythonCompiler>(m, "DistributedCompiler")
        .def(py::init_alias<>())
        .def_static("partition", &DistributedCompiler::partition, "model"_a, "mesh"_a,
                    "policy"_a = py::dict(), "cache"_a = true, Release())
        .def("compile", &delegate_compile);
    record(m, "Scheduled", CM_FIELD(Scheduled, plan), CM_FIELD(Scheduled, rejection));
    py::classh<Scheduler, PythonScheduler>(m, "Scheduler")
        .def(py::init<>())
        .def("generate_plans", &generate_py, "graph"_a.none(true), "strategies"_a);
    py::classh<MockStrategy, ScheduleStrategy>(m, "MockStrategy").def(py::init<std::string>());
    py::classh<MockSimulator, Simulator>(m, "MockSimulator").def(py::init<>());
    py::classh<PlanEvaluator, PythonEvaluator>(m, "PlanEvaluator")
        .def(py::init([] { return construct(PlanEvaluator{}); },
                      [] { return construct(PythonEvaluator{}); }))
#if __has_include("bindings/eval.hpp")
        .def("add_rejection", &binding::add_rejection)
        .def("add_rejections", &binding::add_rejections)
        .def("add_results", &binding::add_results)
        .def("finish", &binding::finish);
#else
        .def("add_rejection", &PlanEvaluator::add_rejection)
        .def("add_rejections", &PlanEvaluator::add_rejections)
        .def("add_results", &PlanEvaluator::add_results)
        .def("finish", &PlanEvaluator::finish);
#endif
    py::classh<CostModel>(m, "CostModel")
        .def_static(
            "mock",
            [registry](std::shared_ptr<const ParallelPlanner> planner,
                       std::shared_ptr<const DistributedCompiler> compiler,
                       std::shared_ptr<const Scheduler> scheduler, std::shared_ptr<const Simulator> simulator,
                       CostModel::EvaluatorFactory make_evaluator) {
                auto driver = CostModel::mock(registry);
                if (planner) driver.planner = std::move(planner);
                if (compiler) driver.compiler = std::move(compiler);
                if (scheduler) driver.scheduler = std::move(scheduler);
                if (simulator) driver.simulator = std::move(simulator);
                if (make_evaluator) driver.make_evaluator = std::move(make_evaluator);
                return driver;
            },
            "planner"_a = py::none(), "compiler"_a = py::none(), "scheduler"_a = py::none(),
            "simulator"_a = py::none(), "make_evaluator"_a = py::none())
        .def("predict", [](const CostModel& driver, const PredictRequest& request) {
            Prediction result;
            {
                py::gil_scoped_release release;
                result = driver.predict(request);
            }
            return construct(std::move(result));
        });
}

} // namespace costmodel
