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
    flow::Json program;
    std::optional<PortFacts> ports;
    std::unordered_map<std::string, std::pair<size_t, PortFacts>> prebuilt;
    std::shared_ptr<const Workload> validated;
    ValidatedInputs inputs;
    std::map<std::string, Index> reads;

    auto capacity(size_t index, const flow::LogicalInput& input, const BatchFacts* lengths,
                  const std::string* key = nullptr) const {
        std::optional<size_t> model;
        try {
            if (ports) return check_ports(input, *ports, lengths);
            if (!key) check_specs(input);
            auto it = key ? prebuilt.find(*key) : prebuilt.find(flow::input_key(input.inputs, input.symbols));
            CM_CHECK(it != prebuilt.end(), "missing ModelIR or definition for microbatch");
            model = it->second.first;
            return check_ports(input, it->second.second, lengths);
        } catch (const flow::Error& e) {
            if (model) CM_THROW(flow::Error, "microbatch ", index, " model ", *model, " ", e.what());
            CM_THROW(flow::Error, "microbatch ", index, " ", e.what());
        }
    }

    auto check(binding::RecordInput<flow::Json> specs, flow::Json symbols,
               std::optional<std::pair<Index, Index>> lengths, size_t index, bool packed) const {
        BatchFacts facts{};
        facts.packed = packed;
        if (lengths) std::tie(facts.count, facts.maximum) = *lengths;
        return capacity(index, {std::move(specs.input), std::move(symbols)}, lengths ? &facts : nullptr);
    }

    py::object complete(binding::RecordInput<py::object> source, const flow::Json& defaults,
                        const flow::Json& symbols) {
        auto owner = source.input.cast<std::shared_ptr<const Workload>>();
        CM_CHECK(owned(owner) && !owner->microbatches.empty(), "missing microbatches");
        auto missing = [&](const Microbatch& batch) {
            if (batch.inputs.empty()) return true;
            for (const auto& [key, value] : symbols.items())
                if (!batch.symbols.contains(key)) return true;
            return false;
        };
        // Keep complete workloads in place. A partial one needs a single
        // native copy, paid before allocation, without boxed Python lengths.
        std::map<std::string, Index> counts;
        if (std::ranges::any_of(owner->microbatches, missing)) {
            Bytes bytes = 0;
            for (const auto& batch : owner->microbatches)
                bytes = host_bytes(batch.sequence_lengths.size(), sizeof(Index), bytes);
            BudgetScope copy(BudgetScope::current()->account, binding::reserve_input(bytes), active_ledger());
            Workload result = *owner;
            LengthReads copying(counts, "assemble");
            for (auto& batch : result.microbatches) {
                LengthReads::add("copy", batch.sequence_lengths.size());
                if (batch.inputs.empty()) batch.inputs = defaults;
                for (const auto& [key, value] : symbols.items())
                    if (!batch.symbols.contains(key)) batch.symbols[key] = value;
            }
            source.input = binding::publish(std::move(result));
            owner = source.input.cast<std::shared_ptr<const Workload>>();
        }
        // Run the build's one length pass early, before calibration. Keep
        // the facts and their immutable owner together until drive takes them.
        ValidatedInputs facts;
        LengthReads building(counts, "build");
        for (const auto& batch : owner->microbatches) {
            validate_batch(facts, batch);
            const auto& lengths = facts.batches.back();
            capacity(facts.batches.size() - 1, facts.logical.back(), &lengths, &lengths.key);
        }
        validated = std::move(owner);
        inputs = std::move(facts);
        reads = std::move(counts);
        return std::move(source.input);
    }

    py::object bind(binding::RecordInput<flow::Json> arguments, flow::GradientTargets goals,
                    std::vector<flow::Model> models, std::shared_ptr<const Workload> workload,
                    Hardware hardware, std::vector<ParallelCandidate> space, Scheduler::Strategies strategies,
                    Index batch_size, bool cache, flow::Model prepared) {
        CM_CHECK(!ports || !program.is_null(), "program already bound");
        auto bound = binding::publish(PredictRequest{
            std::move(program), std::move(arguments.input), std::move(goals), std::move(models),
            std::move(workload), hardware, std::move(space), std::move(strategies),
            batch_size, cache, std::move(prepared)});
        binding::keep_reference(bound, py::cast(hardware));
        return bound;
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
    m.def("_native_candidate", [](binding::RecordInput<py::object> item, const flow::Json& defaults,
                                  py::object budget) {
        const auto& candidate = item.input.cast<const ParallelCandidate&>();
        if (!candidate.policy.is_object()) throw py::type_error("candidate policy must be a mapping");
        // Ordinary IDs fit the per-row reservation. Prepay long strings
        // before encoding them as Python Unicode for the shared ID set.
        if (candidate.candidate_id.size() > 128)
            budget.attr("retain")(host_bytes(candidate.candidate_id.size(), 4));
        py::str id(candidate.candidate_id);
        if (!defaults.empty()) {
            auto merged = candidate;
            for (const auto& [key, value] : defaults.items())
                if (!merged.policy.contains(key)) merged.policy[key] = value;
            item.input = binding::publish(std::move(merged));
        }
        return py::make_tuple(std::move(id), item.input);
    });
    m.def("_convert_reserved", [](Bytes upper, py::function convert) {
        auto* current = BudgetScope::current();
        BudgetScope scope(current ? current->account : nullptr, binding::reserve_input(upper), active_ledger());
        return convert();
    });
    py::classh<InputResolver>(m, "_InputResolver")
        .def("check", &InputResolver::check, py::arg("specs"), py::arg("symbols"), py::arg("lengths"),
             py::arg("index") = 0, py::arg("packed") = false, Release())
        .def("complete", &InputResolver::complete)
        .def_readonly("reads", &InputResolver::reads)
        .def("bind", &InputResolver::bind);
    m.def("_input_resolver", [registry](binding::RecordInput<flow::Json> program,
                                       const std::vector<flow::Model>& models) {
        InputResolver result;
        if (!program.input.is_null()) {
            result.ports = port_facts(program.input, *registry);
            result.program = std::move(program.input);
        } else {
            for (size_t i = 0; i < models.size(); ++i) {
                const auto& model = models[i];
                CM_CHECK(owned(model), "invalid prebuilt model");
                auto key = flow::input_key(model->input_specs, model->symbols);
                result.prebuilt.try_emplace(std::move(key), i, port_facts(*model));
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
        py::object bound = assembly.attr("request");
        const auto& request = bound.cast<const PredictRequest&>();
        auto& resolver = assembly.attr("resolver").cast<InputResolver&>();
        if (original(resolver.validated, request.workload)) {
            ctx.validated_workload = std::move(resolver.validated);
            ctx.inputs = std::move(resolver.inputs);
        }
        ctx.policy = assembly.attr("policy").cast<flow::Json>();
        ctx.report.stage_ns = assembly.attr("stage_ns").cast<std::map<std::string, Index>>();
        ctx.report.calls = assembly.attr("calls").cast<std::map<std::string, Index>>();
        ctx.report.cache_hits = assembly.attr("hits").cast<std::map<std::string, Index>>();
        ctx.report.cache_misses = assembly.attr("misses").cast<std::map<std::string, Index>>();
        assembly = py::none(); // Release Python snapshots and their leases before running backends.
        Prediction result;
        {
            py::gil_scoped_release release;
            result = drive(request, b, ctx);
        }
        auto published = binding::publish(std::move(result));
        binding::keep_reference(published, py::cast(request.hardware));
        return published;
    });
}

} // namespace costmodel
