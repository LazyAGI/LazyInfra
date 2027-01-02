#include "bindings/publish.hpp"
#include "bindings/convert.hpp"
#include "compiler/compiler.hpp"
#include "bindings/views.hpp"

#if __has_include("bindings/rank.hpp")
#include "bindings/rank.hpp"
#endif
#if __has_include("bindings/sim.hpp")
#include "bindings/sim.hpp"
#endif
#if __has_include("bindings/sched.hpp")
#include "bindings/sched.hpp"
#endif
#if __has_include("bindings/search.hpp")
#include "bindings/search.hpp"
#endif
#if __has_include("bindings/eval.hpp")
#include "bindings/eval.hpp"
#endif
#if __has_include("bindings/cal.hpp")
#include "bindings/cal.hpp"
#endif

#include <charconv>

namespace costmodel {
void bind_domain(py::module_&);
void bind_predict(py::module_&, std::shared_ptr<flow::Registry>);
}

namespace costmodel::flow {

template <class IR> std::string dump(const IR& graph) {
    py::gil_scoped_release release;
    if constexpr (std::is_same_v<IR, PartitionedIR>)
        return graph.dump();
    else
        return graph.portable().dump();
}

using binding::table;
using binding::view;
void bind_rows(py::module_&);

py::object frozen(auto build) {
    Json result;
    {
        py::gil_scoped_release release;
        result = build();
    }
    return python(result, py::module_::import("frozendict").attr("frozendict"));
}

py::object section(const PartitionedIR& ir, const std::string& key) {
    Json data;
    try {
        py::gil_scoped_release release;
        data = ir.section(key);
    } catch (const std::out_of_range&) {
        throw py::key_error(key);
    }
    auto result = python(data);
    if (key == "values") {
        for (auto pair : result.cast<py::dict>())
            for (auto field : {"shape", "local", "strides", "padded", "segments"})
                if (pair.second.contains(field)) pair.second[field] = py::tuple(pair.second[field]);
    }
    return result;
}

template <char prefix> size_t numbered(const std::string& name) {
    if (name.size() < 2 || name.front() != prefix || (name.size() > 2 && name[1] == '0'))
        throw std::out_of_range(name);
    size_t index;
    auto end = name.data() + name.size();
    auto [ptr, err] = std::from_chars(name.data() + 1, end, index);
    if (err != std::errc{} || ptr != end) throw std::out_of_range(name);
    return index;
}

PYBIND11_MODULE(native, m) {
    using namespace py::literals;
    auto error = py::register_exception<Error>(m, "CostModelError", PyExc_ValueError);
    py::register_exception<ShapeError>(m, "ShapeError", error.ptr());
    py::register_exception<Json::exception>(m, "FormatError", PyExc_ValueError);
    auto registry = std::make_shared<Registry>();
    bind_types(m);
    bind_ops(m, registry);

    binding::bind_views(m);
    bind_rows(m);

    py::classh<GradientTargets>(m, "GradientTargets")
        .def(py::init([](std::optional<Names> targets, Names inputs, Names freeze, Names stop) {
                 return binding::construct(GradientTargets{std::move(targets), std::move(inputs),
                                                           std::move(freeze), std::move(stop)});
             }), "targets"_a = py::none(), "inputs"_a = Names{}, "freeze"_a = Names{}, "stop"_a = Names{})
        .def_readonly("targets", &GradientTargets::targets)
        .def_readonly("inputs", &GradientTargets::inputs)
        .def_readonly("freeze", &GradientTargets::freeze)
        .def_readonly("stop", &GradientTargets::stop)
        .def_static("from_training", [](const Json& training) {
            return binding::construct(GradientTargets::from_training(training));
        })
        .def("portable", &GradientTargets::portable)
        .def("__eq__", &GradientTargets::operator==, py::is_operator());

    py::class_<ModelIR, std::shared_ptr<ModelIR>>(m, "ModelIR")
        .def(
            "portable", [](const ModelIR& g) { return g.portable(); },
            py::call_guard<py::gil_scoped_release>())
        .def("with_goals", &ModelIR::with_goals, "goals"_a, "cache"_a = true,
             py::call_guard<py::gil_scoped_release>())
        .def_readonly("entry", &ModelIR::entry)
        .def_readonly("arguments", &ModelIR::arguments)
        .def_readonly("symbols", &ModelIR::symbols)
        .def_readonly("input_specs", &ModelIR::input_specs)
        .def_readonly("inputs", &ModelIR::inputs)
        .def_readonly("outputs", &ModelIR::outputs)
        .def_property_readonly("nodes", table(&ModelIR::nodes))
        .def_property_readonly("values",
                               [](py::object self) {
                                   auto& g = self.cast<const ModelIR&>();
                                   return view(self, g.tensors,
                                               [&g](const auto& name) { return g.ids.at(name).index; });
                               })
        .def_property_readonly("parameters",
                               [](py::object self) {
                                   auto& g = self.cast<const ModelIR&>();
                                   return binding::Sequence{
                                       g.owners.size(),
                                       [self, &g](size_t i) {
                                           return py::cast(g.parameters.at(g.owners.at(i)),
                                                           py::return_value_policy::reference_internal, self);
                                       },
                                       numbered<'p'>};
                               })
        .def("_dump", &dump<ModelIR>)
        .def_property_readonly("stats", [](const ModelIR& g) { return g.stats.report(); })
        .def_readonly("goals", &ModelIR::goals)
        .def_readonly("seeds", &ModelIR::seeds)
        .def_property_readonly("node_count", [](const ModelIR& g) { return g.nodes.size(); })
        .def(
            "node", [](const ModelIR& g, size_t i) -> const Node& { return g.nodes.at(i); },
            py::return_value_policy::reference_internal)
        .def("spec", &ModelIR::spec, py::return_value_policy::reference_internal)
        .def_property_readonly("forward",
                               [](const ModelIR& g) { return frozen([&] { return g.portable(false); }); })
        .def_property_readonly("backward",
                               [](const ModelIR& g) { return frozen([&] { return g.adjoints(); }); });

    py::class_<PartitionedIR, std::shared_ptr<PartitionedIR>>(m, "PartitionedIR")
        .def("portable", &PartitionedIR::portable, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("nodes", table(&PartitionedIR::nodes))
        .def_property_readonly("parameters", table(&PartitionedIR::parameters))
        .def_property_readonly(
            "storage",
            [](py::object self) { return view(self, self.cast<const PartitionedIR&>().storage, numbered<'s'>); })
        .def_property_readonly("phases",
                               [](py::object self) {
                                   auto& g = self.cast<const PartitionedIR&>();
                                   return view(self, g.phases,
                                               [&g](const auto& name) { return g.phase_index(name); });
                               })
        .def_property_readonly("values",
                               [](py::object self) {
                                   auto& g = self.cast<const PartitionedIR&>();
                                   return view(self, g.values,
                                               [&g](const auto& name) { return g.value_index(name); });
                               })
        .def("_dump", &dump<PartitionedIR>)
        .def_readonly("model", &PartitionedIR::model)
        .def_readonly("mesh", &PartitionedIR::mesh)
        .def_property_readonly("phase_count", [](const PartitionedIR& g) { return g.phases.size(); })
        .def(
            "phase", [](const PartitionedIR& g, size_t i) -> const LocalPhase& { return g.phases.at(i); },
            py::return_value_policy::reference_internal)
        .def_property_readonly("stats", [](const PartitionedIR& ir) { return ir.stats.report(); })
        .def_property_readonly("summary",
                               [](const PartitionedIR& ir) -> const Json& {
                                   py::gil_scoped_release release;
                                   return ir.summary();
                               })
        .def("__getitem__", &section)
        .def("__eq__", &PartitionedIR::operator==, py::is_operator(), py::call_guard<py::gil_scoped_release>());
    m.def(
        "build",
        [registry](Json program, Json inputs, const GradientTargets& goals, Json symbols, Json arguments,
                   bool cache) {
            return ModelIRBuilder(*registry).build(std::move(program), std::move(inputs), goals,
                                                   std::move(symbols), std::move(arguments), cache);
        },
        py::call_guard<py::gil_scoped_release>());
    m.def(
        "load",
        [registry](Json data, std::optional<GradientTargets> goals, bool cache) {
            return ModelIRBuilder(*registry).load(std::move(data), goals, cache);
        },
        "data"_a, "goals"_a = py::none(), "cache"_a = true, py::call_guard<py::gil_scoped_release>());
    m.def("partition", &partition, "model"_a, "mesh"_a, "training"_a, "cache"_a = true,
          py::call_guard<py::gil_scoped_release>());
    m.def("partition_batch", &partition_batch, "model"_a, "meshes"_a, "training"_a = py::dict(),
          "cache"_a = true, py::call_guard<py::gil_scoped_release>());
    m.attr("StaticIR") = m.attr("PartitionedIR");
    m.attr("distribute") = m.attr("partition");
    m.attr("distribute_batch") = m.attr("partition_batch");
    costmodel::bind_domain(m);
    costmodel::bind_predict(m, registry);
#if __has_include("bindings/rank.hpp")
    costmodel::bind_rank(m);
#endif
#if __has_include("bindings/sim.hpp")
    costmodel::bind_sim(m);
#endif
#if __has_include("bindings/sched.hpp")
    costmodel::bind_sched(m);
#endif
#if __has_include("bindings/search.hpp")
    costmodel::bind_search(m);
#endif
#if __has_include("bindings/eval.hpp")
    costmodel::bind_eval(m);
#endif
#if __has_include("bindings/cal.hpp")
    costmodel::bind_cal(m);
#endif
}

} // namespace costmodel::flow
