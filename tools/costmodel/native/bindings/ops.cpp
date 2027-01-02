#include "bindings/convert.hpp"
#include "ops/registry.hpp"

#include <sstream>

namespace costmodel::flow {
namespace {

// Native calls take references to stack frames. A Python override may retain its
// context after returning. One owning snapshot backs the entire chain of views.
struct Snapshot {
    std::shared_ptr<const Schema> schema;
    Json args;
    Ports<TensorSpec> inputs;
    InferContext infer{*schema, args, inputs, schema};

    std::shared_ptr<const LogicalResult> result;
    Names need, dy;
    std::optional<BackwardContext> backward;
    std::optional<Mesh> mesh;
    Ports<LocalTensorSpec> locals;
    std::optional<PartitionContext> placement;
    PartitionResult partition;

    explicit Snapshot(const InferContext &c)
        : schema(c.definition ? c.definition : std::make_shared<Schema>(c.schema)), args(c.args),
          inputs(c.inputs) {}
    explicit Snapshot(const BackwardContext &c) : Snapshot(c.op) {
        result = c.result ? c.result : std::make_shared<LogicalResult>(c.logical);
        need = c.need;
        dy = c.dy;
        backward.emplace(infer, *result, need, dy, result);
    }
    explicit Snapshot(const PartitionContext &c) : Snapshot(c.op) {
        mesh = c.mesh;
        locals = c.inputs;
        placement.emplace(*backward, *mesh, locals);
    }
};

struct PhaseSnapshot {
    std::shared_ptr<Snapshot> common;
    Phase phase;
    WorkloadContext context{*common->placement, common->partition, phase};
};

// at_node needs a diagnostic, while callers outside a node must still get the
// original Python error. Format under the GIL before entering noexcept what().
// Growing pybind11's lazy message can free a tracked string inside libc++.
struct CallbackError : py::error_already_set {
    std::string message;

    static std::string utf8(py::handle text) {
        auto bytes = py::reinterpret_steal<py::bytes>(
            PyUnicode_AsEncodedString(text.ptr(), "utf-8", "backslashreplace"));
        if (!bytes) throw py::error_already_set();
        return bytes.cast<std::string>();
    }

    explicit CallbackError(const py::error_already_set& error, bool include_cause = true)
        : py::error_already_set(error) {
        std::ostringstream out;
        std::string cause;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << PyExceptionClass_Name(type().ptr());
        auto notes = py::getattr(value(), "__notes__", py::none());
#if PY_VERSION_HEX >= 0x030C0000
        if (!notes.is_none()) out << "[WITH __notes__]";
#endif
        out << ": ";
        try {
            auto text = utf8(py::str(value()));
            if (text.empty() && !PyList_Check(notes.ptr())) out << "<EMPTY MESSAGE>";
            else out << text;
        } catch (const py::error_already_set& secondary) {
            out << "<MESSAGE UNAVAILABLE DUE TO ANOTHER EXCEPTION>";
            if (include_cause) cause = CallbackError(secondary, false).message;
        }
        try {
            if (PyList_Check(notes.ptr())) {
                out << "\n__notes__ (len=" << py::len(notes) << "):";
                for (auto note : notes) out << '\n' << utf8(note);
            }
        } catch (const py::error_already_set&) {
            out << "<NOTES UNAVAILABLE>";
        }
        try {
            if (trace()) {
                auto tb = trace();
                while (!tb.attr("tb_next").is_none()) tb = tb.attr("tb_next");
                out << "\n\nAt:\n";
                for (py::object frame = tb.attr("tb_frame"); !frame.is_none(); frame = frame.attr("f_back")) {
                    auto code = frame.attr("f_code");
                    out << "  " << utf8(code.attr("co_filename"))
                        << '(' << frame.attr("f_lineno").cast<int>() << "): "
                        << utf8(code.attr("co_name")) << '\n';
                }
            }
        } catch (const py::error_already_set&) {
            out << "<TRACEBACK UNAVAILABLE>";
        }
        if (!cause.empty()) out << "\nMESSAGE UNAVAILABLE DUE TO EXCEPTION: " << cause;
        message = out.str();
    }

    const char* what() const noexcept override { return message.c_str(); }
};

struct PythonOp : Op, py::trampoline_self_life_support {
    Definition base;
    unsigned overrides = 0;
    explicit PythonOp(Definition base) : base(std::move(base)) {}
    const Op &native_rule() const override { return *base.rule; }

    template <class Result, class Context>
    Result invoke(const char *name, std::shared_ptr<Context> context) const {
        py::gil_scoped_acquire lock;
        auto self = py::cast(static_cast<const Op *>(this), py::return_value_policy::reference);
        try {
            return self.attr(name)(std::move(context)).template cast<Result>();
        } catch (const py::error_already_set& e) {
            // Only an indivisible partition rejects a candidate. ShapeError
            // and other callback failures must still stop the request.
            if constexpr (std::is_same_v<Result, PartitionResult> || std::is_same_v<Result, WorkProfile>) {
                if (e.matches(py::module_::import("costmodel.native").attr("PartitionError")))
                    throw PartitionError(py::str(e.value()).cast<std::string>());
            }
            throw CallbackError(e);
        }
    }

    LogicalResult infer(const InferContext &c) const override {
        if (!(overrides & Infer)) return base.rule->infer(c);
        auto s = std::make_shared<Snapshot>(c);
        return invoke<LogicalResult>("infer", std::shared_ptr<InferContext>(s, &s->infer));
    }
    BackwardResult backward(const BackwardContext &c) const override {
        if (!(overrides & Backward)) return base.rule->backward(c);
        auto s = std::make_shared<Snapshot>(c);
        return invoke<BackwardResult>("backward", std::shared_ptr<BackwardContext>(s, &*s->backward));
    }
    PartitionResult partition(const PartitionContext &c) const override {
        if (!(overrides & Partition)) return base.rule->partition(c);
        auto s = std::make_shared<Snapshot>(c);
        return invoke<PartitionResult>("partition", std::shared_ptr<PartitionContext>(s, &*s->placement));
    }
    WorkProfile workload(const WorkloadContext &c) const override {
        if (!(overrides & Workload)) return base.rule->workload(c);
        return bind_workload(c.op, c.local)(c.phase);
    }
    Profiler bind_workload(const PartitionContext &c, const PartitionResult &partition) const override {
        auto common = std::make_shared<Snapshot>(c);
        common->partition = partition;
        return [this, common](const Phase &phase) {
            auto s = std::make_shared<PhaseSnapshot>(common, phase);
            return invoke<WorkProfile>("workload", std::shared_ptr<WorkloadContext>(s, &s->context));
        };
    }
};

void contexts(py::module_ &m) {
    constexpr auto child = py::return_value_policy::reference_internal;
    py::class_<InferContext, std::shared_ptr<InferContext>>(m, "InferContext")
        .def_property_readonly("schema", [](const InferContext &c) { return c.definition; })
        .def_property_readonly("args", [](const InferContext &c) { return c.args; })
        .def_property_readonly("inputs", [](const InferContext &c) { return c.inputs; })
        .def_property_readonly("x", &InferContext::x, child);
    py::class_<BackwardContext, std::shared_ptr<BackwardContext>>(m, "BackwardContext")
        .def_property_readonly(
            "op", [](const BackwardContext &c) -> const auto & { return c.op; }, child)
        .def_property_readonly("logical", [](const BackwardContext &c) { return c.logical; })
        .def_property_readonly("need", [](const BackwardContext &c) { return c.need; })
        .def_property_readonly("dy", [](const BackwardContext &c) { return c.dy; });
    py::class_<PartitionContext, std::shared_ptr<PartitionContext>>(m, "PartitionContext")
        .def_property_readonly(
            "op", [](const PartitionContext &c) -> const auto & { return c.op; }, child)
        .def_property_readonly(
            "mesh", [](const PartitionContext &c) -> const Mesh & { return c.mesh; }, child)
        .def_property_readonly("inputs", [](const PartitionContext &c) { return c.inputs; })
        .def_property_readonly("x", &PartitionContext::x, child);
    py::class_<WorkloadContext, std::shared_ptr<WorkloadContext>>(m, "WorkloadContext")
        .def_property_readonly(
            "op", [](const WorkloadContext &c) -> const auto & { return c.op; }, child)
        .def_property_readonly("local", [](const WorkloadContext &c) { return c.local; })
        .def_property_readonly("phase", [](const WorkloadContext &c) { return c.phase; });
}
} // namespace

void bind_ops(py::module_ &m, const std::shared_ptr<Registry> &registry) {
    using namespace py::literals;
    py::register_exception<PartitionError>(m, "PartitionError", m.attr("ShapeError").ptr());
    py::class_<Schema, std::shared_ptr<Schema>>(m, "Schema")
        .def(py::init<std::string, Json, Names, Names, Names, std::vector<int>, std::vector<int>>(), "name"_a,
             "options"_a = py::dict(), "inputs"_a = Names{"X"}, "outputs"_a = Names{"Y"},
             "nondiff"_a = Names{}, "metadata"_a = py::tuple(), "optional"_a = py::tuple())
        .def_readonly("name", &Schema::name)
        .def_readonly("options", &Schema::options)
        .def_readonly("inputs", &Schema::inputs)
        .def_readonly("outputs", &Schema::outputs)
        .def_readonly("optional", &Schema::optional)
        .def_readonly("version", &Schema::version)
        .def("bind", &Schema::bind, "provided"_a, "deferred"_a = Names{});
    py::class_<Component>(m, "Component")
        .def(py::init<std::string, Json>(), "capability"_a, "parameters"_a = py::dict())
        .def_readonly("capability", &Component::capability)
        .def_readonly("parameters", &Component::parameters);
    contexts(m);
    py::class_<Op, PythonOp, py::smart_holder>(m, "Op")
        .def(py::init([registry](const std::string &name) {
                 Definition def;
                 if (name.empty())
                     def.rule = std::make_shared<Op>();
                 else
                     def = registry->lookup(name);
                 CM_CHECK(!def.callbacks, "derive directly from the Python class for ", name);
                 return std::make_unique<PythonOp>(std::move(def));
             }),
             "base"_a = "")
        .def("infer", [](const Op &x, const InferContext &c) { return x.native_rule().infer(c); })
        .def("backward", [](const Op &x, const BackwardContext &c) { return x.native_rule().backward(c); })
        .def("partition", [](const Op &x, const PartitionContext &c) { return x.native_rule().partition(c); })
        .def("workload", [](const Op &x, const WorkloadContext &c) { return x.native_rule().workload(c); });
    m.def(
        "register_op",
        [registry](const std::string &name, std::shared_ptr<Op> rule, std::optional<Schema> schema,
                   std::string version, Composition components) {
            auto &adapter = dynamic_cast<PythonOp &>(*rule);
            auto self = py::cast(rule);
            auto cls = py::type::of(self);
            auto attrs = py::getattr(self, "__dict__", py::dict()).cast<py::dict>();
            auto root = py::type::of<Op>();
            CM_CHECK(cls.attr("__init__").ptr() == py::getattr(cls, "_op_init", root.attr("__init__")).ptr(),
                     name, ": Op initialization belongs to the framework, declare components on the class");
            if (components.empty() && py::hasattr(cls, "components"))
                components = cls.attr("components").cast<Composition>();
            unsigned mask = 0;
            for (auto [method, bit] : {std::pair{"infer", Infer},
                                       {"backward", Backward},
                                       {"partition", Partition},
                                       {"workload", Workload}}) {
                CM_CHECK(!attrs.contains(method), name, ": define ", method, " on the class");
                auto implementation = cls.attr(method);
                if (implementation.is(root.attr(method))) continue;
                CM_CHECK(PyCallable_Check(implementation.ptr()), name, ": expected callable ", method);
                mask |= bit;
            }
            if (!schema && adapter.base.schema) schema = *adapter.base.schema;
            if (!schema) schema = Schema{.name = name};
            if (adapter.base.schema) schema->implementation = adapter.base.schema->implementation;
            schema->name = name;
            schema->version = std::move(version);
            CM_CHECK(!adapter.overrides || adapter.overrides == mask, "changed methods on registered Op");
            const auto previous = adapter.overrides;
            if (!previous) adapter.overrides = mask;
            try {
                registry->add(std::move(*schema), mask ? rule : adapter.base.rule, mask,
                              std::move(components));
            } catch (...) {
                if (!previous) adapter.overrides = 0;
                throw;
            }
        },
        "name"_a, "rule"_a.none(false), "schema"_a = py::none(), "version"_a = "1",
        "components"_a = Composition{});
    m.def("schema", [registry](const std::string &name) { return registry->lookup(name).schema; });
    m.def("components", [registry](const std::string &name) {
        auto c = registry->lookup(name).components;
        return c ? *c : Composition{};
    });
    m.def("operators", [registry]() { return registry->names(); });
    m.def("communication_rules", &communication_rules);
}

} // namespace costmodel::flow
