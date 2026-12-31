#include <array>

#include "bindings/convert.hpp"
#include "bindings/views.hpp"
#include "compiler/compiler.hpp"

namespace costmodel::flow {
using binding::snapshot;
using binding::table;

// Logical declarations are immutable, unlike the Phase a Python rule returns.
struct Declaration {
    py::object owner;
    const Phase& phase;
};

void bind_rows(py::module_& m) {
    py::class_<Declaration>(m, "Declaration")
        .def_property_readonly("name", [](const Declaration& d) { return d.phase.name; })
        .def_property_readonly("reads",
                               [](const Declaration& d) { return binding::view(d.owner, d.phase.reads); })
        .def_property_readonly("writes",
                               [](const Declaration& d) { return binding::view(d.owner, d.phase.writes); })
        .def_property_readonly("compute",
                               [](const Declaration& d) { return snapshot(&Phase::compute)(d.phase); })
        .def_property_readonly("workspace", [](const Declaration& d) { return d.phase.workspace; })
        .def_property_readonly("comm", [](const Declaration& d) { return d.phase.comm; })
        .def_property_readonly("estimate", [](const Declaration& d) { return d.phase.estimate; })
        .def_property_readonly("aliases",
                               [](const Declaration& d) { return snapshot(&Phase::aliases)(d.phase); });
    py::class_<Node>(m, "Node")
        .def_readonly("id", &Node::id)
        .def_readonly("op", &Node::op)
        .def_readonly("layer", &Node::layer)
        .def_readonly("path", &Node::path)
        .def_readonly("line", &Node::line)
        .def_property_readonly("args", snapshot(&Node::args))
        .def_property_readonly("inputs", snapshot(&Node::inputs))
        .def_property_readonly("outputs", snapshot(&Node::outputs))
        .def_property_readonly("params", snapshot(&Node::params))
        .def_property_readonly("aux", snapshot(&Node::aux))
        .def_property_readonly("need", snapshot(&Node::need))
        .def_property_readonly("dy", snapshot(&Node::dy))
        .def_property_readonly("forward_reads", snapshot(&Node::forward_reads))
        .def_property_readonly(
            "forward", [](py::object self) { return Declaration{self, self.cast<const Node&>().forward}; })
        .def_property_readonly("backward", [](py::object self) {
            auto& phases = *self.cast<const Node&>().backward;
            py::tuple result(phases.size());
            for (size_t i = 0; i < phases.size(); ++i) result[i] = Declaration{self, phases[i]};
            return result;
        });
    py::class_<Value>(m, "Value")
        .def_readonly("spec", &Value::spec)
        .def_readonly("producer", &Value::producer)
        .def_readonly("batch", &Value::batch)
        .def_readonly("sequence_parallel", &Value::sequence_parallel);
    py::class_<Parameter>(m, "Parameter")
        .def_readonly("spec", &Parameter::spec)
        .def_readonly("owner", &Parameter::owner)
        .def_readonly("slot", &Parameter::slot)
        .def_readonly("share", &Parameter::share)
        .def_readonly("version", &Parameter::version)
        .def_readonly("remat_axis", &Parameter::remat_axis);

    py::class_<LocalNode>(m, "LocalNode")
        .def_readonly("stage", &LocalNode::stage)
        .def_property_readonly("ports", snapshot(&LocalNode::ports))
        .def_property_readonly("phases", snapshot(&LocalNode::phases));
    py::class_<LocalStorage>(m, "LocalStorage")
        .def_readonly("owner", &LocalStorage::owner)
        .def_readonly("capacity", &LocalStorage::capacity)
        .def_readonly("stage", &LocalStorage::stage)
        .def_readonly("version", &LocalStorage::version);
    py::class_<LocalUse>(m, "LocalUse")
        .def_readonly("phase", &LocalUse::phase)
        .def_readonly("port", &LocalUse::port)
        .def_readonly("node", &LocalUse::node)
        .def_property_readonly("kind", [](const LocalUse& use) {
            return use.kind == UseKind::Spec ? "spec" : use.kind == UseKind::Alias ? "alias" : "read";
        });
    py::class_<LocalValue>(m, "LocalValue")
        .def_readonly("name", &LocalValue::name)
        .def_readonly("spec", &LocalValue::spec)
        .def_readonly("elements", &LocalValue::elements)
        .def_readonly("bytes", &LocalValue::bytes)
        .def_readonly("offset", &LocalValue::offset)
        .def_readonly("storage", &LocalValue::storage)
        .def_property_readonly("origin",
                               [](const LocalValue& v) {
                                   constexpr std::array origins{"pending", "input", "parameter", "seed",
                                                                "phase"};
                                   return origins.at(static_cast<size_t>(v.origin));
                               })
        .def_readonly("producer", &LocalValue::producer)
        .def_readonly("alias_of", &LocalValue::alias_of)
        .def_readonly("parameter", &LocalValue::parameter)
        .def_readonly("gradient_of", &LocalValue::gradient_of)
        .def_readonly("gradient", &LocalValue::gradient)
        .def_readonly("replay_of", &LocalValue::replay_of)
        .def_readonly("replay", &LocalValue::replay)
        .def_property_readonly("local", snapshot(&LocalValue::local))
        .def_property_readonly("strides", snapshot(&LocalValue::strides))
        .def_property_readonly("uses", table(&LocalValue::uses));
    py::class_<LocalAccess>(m, "LocalAccess")
        .def_readonly("port", &LocalAccess::port)
        .def_readonly("ref", &LocalAccess::ref)
        .def_readonly("count", &LocalAccess::count)
        .def_readonly("region", &LocalAccess::region)
        .def_readonly("elements", &LocalAccess::elements)
        .def_readonly("bytes", &LocalAccess::bytes)
        .def_readonly("padding_bytes", &LocalAccess::padding_bytes);
    py::class_<LocalPhase>(m, "LocalPhase")
        .def_readonly("owner", &LocalPhase::owner)
        .def_readonly("name", &LocalPhase::name)
        .def_readonly("node", &LocalPhase::node)
        .def_readonly("stage", &LocalPhase::stage)
        .def_readonly("workspace", &LocalPhase::workspace)
        .def_readonly("estimate", &LocalPhase::estimate)
        .def_readonly("read_bytes", &LocalPhase::read_bytes)
        .def_readonly("write_bytes", &LocalPhase::write_bytes)
        .def_readonly("send_bytes", &LocalPhase::send_bytes)
        .def_readonly("comm_scratch_bytes", &LocalPhase::comm_scratch_bytes)
        .def_property_readonly("id", &LocalPhase::id)
        .def_property_readonly("period", [](const LocalPhase& p) { return period_name(p.period); })
        .def_property_readonly("reads", table(&LocalPhase::reads))
        .def_property_readonly("writes", table(&LocalPhase::writes))
        .def_property_readonly("dependencies", snapshot(&LocalPhase::dependencies))
        .def_property_readonly("aliases", snapshot(&LocalPhase::aliases))
        .def_property_readonly("compute", snapshot(&LocalPhase::compute))
        .def_property_readonly("barrier", &LocalPhase::barrier)
        .def_readonly("communication", &LocalPhase::comm);
    py::class_<Restoration>(m, "Restoration")
        .def_readonly("ref", &Restoration::ref)
        .def_readonly("scope", &Restoration::scope)
        .def_readonly("epoch", &Restoration::epoch);
    py::class_<LocalParameter>(m, "LocalParameter")
        .def_readonly("resident", &LocalParameter::resident)
        .def_readonly("compute", &LocalParameter::compute)
        .def_readonly("group", &LocalParameter::group)
        .def_readonly("axis", &LocalParameter::axis)
        .def_readonly("operand", &LocalParameter::operand)
        .def_readonly("degree", &LocalParameter::degree)
        .def_readonly("payload_bytes", &LocalParameter::payload_bytes)
        .def_readonly("optimizer_elements", &LocalParameter::optimizer_elements)
        .def_readonly("needs_gradient", &LocalParameter::needs_gradient)
        .def_readonly("trainable", &LocalParameter::trainable)
        .def_readonly("retain", &LocalParameter::retain)
        .def_property_readonly("restorations", table(&LocalParameter::restorations))
        .def_property_readonly("copies", snapshot(&LocalParameter::copies));
}

} // namespace costmodel::flow
