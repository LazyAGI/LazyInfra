#include "bindings/convert.hpp"
#include "compiler/compiler.hpp"

namespace costmodel {
void bind_domain(py::module_&);
}

namespace costmodel::flow {

template <class IR> std::string dump(const IR& graph) {
    py::gil_scoped_release release;
    if constexpr (std::is_same_v<IR, StaticIR>)
        return graph.dump();
    else
        return graph.portable().dump();
}

template <class IR> py::object portable(const IR& graph) {
    return py::module_::import("json").attr("loads")(py::bytes(dump(graph)));
}

PYBIND11_MODULE(native, m) {
    using namespace py::literals;
    auto error = py::register_exception<Error>(m, "CostModelError", PyExc_ValueError);
    py::register_exception<ShapeError>(m, "ShapeError", error.ptr());
    py::register_exception<Json::exception>(m, "FormatError", PyExc_ValueError);
    auto registry = std::make_shared<Registry>();
    bind_types(m);
    bind_ops(m, registry);

    py::class_<Node>(m, "Node")
        .def_readonly("id", &Node::id)
        .def_readonly("op", &Node::op)
        .def_readonly("path", &Node::path)
        .def_readonly("line", &Node::line)
        .def_readonly("inputs", &Node::inputs)
        .def_readonly("outputs", &Node::outputs)
        .def_readonly("params", &Node::params)
        .def_readonly("aux", &Node::aux)
        .def_readonly("need", &Node::need)
        .def_readonly("dy", &Node::dy)
        .def_readonly("forward_reads", &Node::forward_reads)
        .def_property_readonly("forward", [](const Node& n) { return n.forward; })
        .def_property_readonly("backward", [](const Node& n) { return *n.backward; });
    py::class_<LocalPhase>(m, "LocalPhase")
        .def_property_readonly("id", &LocalPhase::id)
        .def_readonly("compute", &LocalPhase::compute)
        .def_readonly("stage", &LocalPhase::stage)
        .def_readonly("read_bytes", &LocalPhase::read_bytes)
        .def_readonly("write_bytes", &LocalPhase::write_bytes)
        .def_readonly("send_bytes", &LocalPhase::send_bytes)
        .def_readonly("communication", &LocalPhase::comm);

    py::class_<GradientTargets>(m, "GradientTargets")
        .def(py::init<std::optional<Names>, Names, Names, Names>(), "targets"_a = py::none(),
             "inputs"_a = Names{}, "freeze"_a = Names{}, "stop"_a = Names{})
        .def_readonly("targets", &GradientTargets::targets)
        .def_readonly("inputs", &GradientTargets::inputs)
        .def_readonly("freeze", &GradientTargets::freeze)
        .def_readonly("stop", &GradientTargets::stop)
        .def_static("from_training", &GradientTargets::from_training)
        .def("portable", &GradientTargets::portable)
        .def("__eq__",
             [](const GradientTargets& a, const GradientTargets& b) { return a.portable() == b.portable(); });

    py::class_<ModelIR, std::shared_ptr<ModelIR>>(m, "ModelIR")
        .def("portable", &portable<ModelIR>)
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
                               [](const ModelIR& g) {
                                   auto result = portable(g);
                                   result.attr("pop")("autograd");
                                   return py::module_::import("frozendict").attr("deepfreeze")(result);
                               })
        .def_property_readonly("backward", [](const ModelIR& g) {
            auto result = portable(g);
            return py::module_::import("frozendict").attr("deepfreeze")(result["autograd"]["nodes"]);
        });

    py::class_<StaticIR, std::shared_ptr<StaticIR>>(m, "StaticIR")
        .def("portable", &portable<StaticIR>)
        .def("_dump", &dump<StaticIR>)
        .def_readonly("model", &StaticIR::model)
        .def_readonly("mesh", &StaticIR::mesh)
        .def_property_readonly("phase_count", [](const StaticIR& g) { return g.phases.size(); })
        .def(
            "phase", [](const StaticIR& g, size_t i) -> const LocalPhase& { return g.phases.at(i); },
            py::return_value_policy::reference_internal)
        .def_property_readonly("stats", [](const StaticIR& ir) { return ir.stats.report(); })
        .def_property_readonly("summary", &StaticIR::summary)
        .def("__getitem__",
             [](const StaticIR& ir, const std::string& key) -> py::object {
                 if (key == "summary") return python(ir.summary());
                 auto values = portable(ir).cast<py::dict>()[py::str(key)].cast<py::object>();
                 if (key == "values")
                     for (auto pair : values.cast<py::dict>()) {
                         for (auto field : {"shape", "local", "strides", "padded", "segments"})
                             if (pair.second.contains(field))
                                 pair.second[field] = py::tuple(pair.second[field]);
                     }
                 return values;
             })
        .def("__eq__", [](const StaticIR& a, const StaticIR& b) { return a.portable() == b.portable(); });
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
    m.def("distribute", &distribute, "model"_a, "mesh"_a, "training"_a, "cache"_a = true,
          py::call_guard<py::gil_scoped_release>());
    m.def(
        "distribute_batch",
        [](Model graph, const std::vector<Mesh>& meshes, const Json& training, bool cache) {
            std::vector<std::shared_ptr<const StaticIR>> results;
            results.reserve(meshes.size());
            for (const auto& mesh : meshes) results.push_back(distribute(graph, mesh, training, cache));
            return results;
        },
        "model"_a, "meshes"_a, "training"_a = py::dict(), "cache"_a = true,
        py::call_guard<py::gil_scoped_release>());
    costmodel::bind_domain(m);
}

} // namespace costmodel::flow
