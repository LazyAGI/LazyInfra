#include <pybind11/functional.h>

#include "bindings/convert.hpp"
#include "bindings/domain.hpp"
#include "bindings/models.hpp"
#include "bindings/publish.hpp"
#include "common/inputs.hpp"
#include "common/workers.hpp"
#include "driver.hpp"

namespace costmodel {
void bind_output(py::module_&);
void bind_watch(py::module_&);
namespace {

struct InputResolver {
    std::optional<PortFacts> program;
    std::unordered_map<std::string, PortFacts> prebuilt;

    auto check(flow::Json specs, flow::Json symbols, std::optional<std::pair<Index, Index>> lengths) const {
        BatchFacts facts{};
        if (lengths) std::tie(facts.count, facts.maximum) = *lengths;
        auto* known = program ? &*program : nullptr;
        if (!known) {
            auto it = prebuilt.find(flow::input_key(specs, symbols));
            CM_CHECK(it != prebuilt.end(), "missing ModelIR or definition for microbatch");
            known = &it->second;
        }
        return check_ports({std::move(specs), std::move(symbols)}, *known, lengths ? &facts : nullptr);
    }
};

// The ordinary ModelIR.arguments property creates Python containers immediately.
// Inspect the selected model in place before allowing that conversion.
py::object model_arguments(const flow::ModelIR& model, py::object budget) {
    const auto limits = budget.attr("value_limits");
    auto depth_limit = limits.attr("depth").cast<Index>();
    auto visit_limit = limits.attr("visits").cast<Index>();
    std::vector<std::pair<const flow::Json*, Index>> todo{{&model.arguments, 1}};
    Bytes bytes = 0;
    while (!todo.empty()) {
        auto [value, depth] = todo.back();
        todo.pop_back();
        CM_CHECK(depth <= depth_limit && visit_limit, "model argument limit exceeded");
        --visit_limit;
        bytes = host_bytes(1, 512, bytes);
        if (value->is_string())
            bytes = host_bytes(4, value->get_ref<const std::string&>().size(), bytes);
        if (!value->is_structured()) continue;
        for (const auto& [key, item] : value->items()) {
            if (value->is_object()) {
                CM_CHECK(visit_limit, "model argument limit exceeded");
                --visit_limit;
                bytes = host_bytes(4, key.size(), host_bytes(1, 512, bytes));
            }
            todo.emplace_back(&item, depth + 1);
        }
    }
    budget.attr("retain")(bytes);
    return flow::python(model.arguments);
}

template <class T> T backend(const py::dict& backends, const char* key) {
    if (!backends.contains(key) || backends[key].is_none()) return {};
    try {
        return backends[key].cast<T>();
    } catch (const py::cast_error&) {
        throw py::type_error(std::string("invalid prediction backend ") + key);
    }
}

} // namespace

void bind_assembly_impl(py::module_& m, std::shared_ptr<flow::Registry> registry) {
    using Release = py::call_guard<py::gil_scoped_release>;
    using namespace prediction;
    bind_output(m);
    bind_watch(m);
    m.def("_model_arguments", &model_arguments);
    m.def("_convert_reserved", [](Bytes upper, py::function convert) {
        auto* current = BudgetScope::current();
        BudgetScope scope(current ? current->account : nullptr, reserve(upper), active_ledger());
        return convert();
    });
    py::classh<InputResolver>(m, "_InputResolver").def("check", &InputResolver::check, Release());
    m.def("_input_resolver", [registry](const flow::Json& program, const std::vector<flow::Model>& models) {
        InputResolver result;
        if (!program.is_null()) result.program = port_facts(program, *registry);
        else {
            for (const auto& model : models) {
                CM_CHECK(owned(model), "invalid prebuilt model");
                result.prebuilt.emplace(flow::input_key(model->input_specs, model->symbols), port_facts(*model));
            }
        }
        py::gil_scoped_acquire lock;
        return binding::publish(std::move(result));
    }, Release());
    m.def("_build_many_real", [registry](const PredictRequest& request) {
        BudgetScope scope;
        scope.bind_account(scope.ledger.open());
        RequestBoundary boundary;
        RequestContext ctx;
        ctx.account = scope.account;
        prepare_models(request, *registry, ctx);
        py::gil_scoped_acquire lock;
        return binding::publish(BoundModels{std::move(ctx.models)});
    }, Release());
    m.def("_submit_real", [](py::object workload, py::object plans, py::object simulator) {
        BudgetScope scope;
        scope.bind_account(scope.ledger.open());
        RequestContext ctx;
        ctx.account = scope.account;
        ctx.workers = worker_limit();
        auto input = workload.cast<std::shared_ptr<const Workload>>();
        auto batch = plans.cast<std::vector<Plan>>();
        auto backend = simulator.cast<std::shared_ptr<const Simulator>>();
        Prediction result;
        {
            py::gil_scoped_release release;
            result = submit_plans(std::move(input), std::move(batch), std::move(backend), ctx);
        }
        return binding::publish(std::move(result));
    }, py::arg("workload"), py::arg("plans"), py::arg("simulator") = py::none());
    m.def("_request_boundary", [](py::function call) {
        BudgetScope scope;
        scope.bind_account(scope.ledger.open());
        RequestBoundary boundary;
        return call();
    });
    m.def("_predict_real", [registry](py::object source, py::object config, py::dict options,
                                      py::dict backends, py::object constraints) {
        BudgetScope budget;
        budget.bind_account(budget.ledger.open());
        RequestBoundary boundary;
        RequestContext ctx;
        ctx.account = budget.account;
        ctx.workers = worker_limit();
        ctx.constraints = constraints.cast<std::optional<SearchConstraints>>();
        Backends b{registry,
                   backend<std::shared_ptr<const ParallelPlanner>>(backends, "planner"),
                   backend<std::shared_ptr<const DistributedCompiler>>(backends, "compiler"),
                   backend<std::shared_ptr<const Scheduler>>(backends, "scheduler"),
                   backend<std::shared_ptr<const Simulator>>(backends, "simulator"),
                   backend<CostModel::EvaluatorFactory>(backends, "make_evaluator")};
        CM_CHECK(!ctx.constraints || !b.planner, "constraints conflict with a custom planner");
        CM_CHECK(!dynamic_cast<const MockSimulator*>(b.simulator.get()), "mock simulator in real prediction");
        auto assembly = py::module_::import("costmodel.api").attr("_assemble")(source, config, options,
                                                                             constraints);
        auto& request = assembly.attr("request").cast<const PredictRequest&>();
        ctx.policy = assembly.attr("policy").cast<flow::Json>();
        ctx.report.stage_ns = assembly.attr("stage_ns").cast<std::map<std::string, Index>>();
        ctx.report.calls = assembly.attr("calls").cast<std::map<std::string, Index>>();
        ctx.report.cache_hits = assembly.attr("hits").cast<std::map<std::string, Index>>();
        ctx.report.cache_misses = assembly.attr("misses").cast<std::map<std::string, Index>>();
        Prediction result;
        {
            py::gil_scoped_release release;
            result = drive(request, b, ctx);
        }
        return binding::publish(std::move(result));
    });
}

} // namespace costmodel
