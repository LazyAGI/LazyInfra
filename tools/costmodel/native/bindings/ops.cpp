#include "bindings/convert.hpp"
#include "ops/registry.hpp"

namespace costmodel::flow {
namespace {

// Native calls take references to stack frames. A Python override may retain its
// context after returning. One owning snapshot backs the entire chain of views.
struct Snapshot {
    Schema schema;
    Json args;
    Ports<TensorSpec> inputs;
    LogicalResult result;
    Names need, dy;
    std::optional<Mesh> mesh;
    Ports<LocalTensorSpec> locals;
    PartitionResult partition;
    Phase phase;
    InferContext infer{schema, args, inputs};
    BackwardContext backward{infer, result, need, dy};
    std::optional<PartitionContext> placement;
    std::optional<WorkloadContext> work;

    explicit Snapshot(const InferContext &c) : schema(c.schema), args(c.args), inputs(c.inputs) {}
    explicit Snapshot(const BackwardContext &c) : Snapshot(c.op) {
        result = c.logical;
        need = c.need;
        dy = c.dy;
    }
    explicit Snapshot(const PartitionContext &c) : Snapshot(c.op) {
        mesh = c.mesh;
        locals = c.inputs;
        placement.emplace(backward, *mesh, locals);
    }
    explicit Snapshot(const WorkloadContext &c) : Snapshot(c.op) {
        partition = c.local;
        phase = c.phase;
        work.emplace(*placement, partition, phase);
    }
};

struct PythonOp : Op, py::trampoline_self_life_support {
    Definition base;
    unsigned overrides = 0;
    explicit PythonOp(Definition base) : base(std::move(base)) {}

    template <class Result, class Context, class Member>
    Result invoke(const char *name, const Context &c, Member member) const {
        py::gil_scoped_acquire lock;
        auto owner = std::make_shared<Snapshot>(c);
        auto &value = (*owner).*member;
        Context *ptr;
        if constexpr (std::is_same_v<std::decay_t<decltype(value)>, Context>)
            ptr = &value;
        else
            ptr = &value.value();
        auto self = py::cast(static_cast<const Op *>(this), py::return_value_policy::reference);
        return self.attr(name)(std::shared_ptr<Context>(owner, ptr)).template cast<Result>();
    }

    LogicalResult infer(const InferContext &c) const override {
        if (!(overrides & Infer)) return base.rule->infer(c);
        return invoke<LogicalResult>("infer", c, &Snapshot::infer);
    }
    BackwardResult backward(const BackwardContext &c) const override {
        if (!(overrides & Backward)) return base.rule->backward(c);
        return invoke<BackwardResult>("backward", c, &Snapshot::backward);
    }
    PartitionResult partition(const PartitionContext &c) const override {
        if (!(overrides & Partition)) return base.rule->partition(c);
        return invoke<PartitionResult>("partition", c, &Snapshot::placement);
    }
    WorkProfile workload(const WorkloadContext &c) const override {
        if (!(overrides & Workload)) return base.rule->workload(c);
        return invoke<WorkProfile>("workload", c, &Snapshot::work);
    }
};

const Op &base(const Op &rule) {
    if (auto *adapter = dynamic_cast<const PythonOp *>(&rule)) return *adapter->base.rule;
    return rule;
}

void contexts(py::module_ &m) {
    constexpr auto child = py::return_value_policy::reference_internal;
    py::class_<InferContext, std::shared_ptr<InferContext>>(m, "InferContext")
        .def_property_readonly("schema", [](const InferContext &c) { return c.schema; })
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
        .def_property_readonly("mesh", [](const PartitionContext &c) { return c.mesh; })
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
    py::class_<Schema>(m, "Schema")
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
        .def("infer", [](const Op &x, const InferContext &c) { return base(x).infer(c); })
        .def("backward", [](const Op &x, const BackwardContext &c) { return base(x).backward(c); })
        .def("partition", [](const Op &x, const PartitionContext &c) { return base(x).partition(c); })
        .def("workload", [](const Op &x, const WorkloadContext &c) { return base(x).workload(c); });
    m.def(
        "register_op",
        [registry](const std::string &name, std::shared_ptr<Op> rule, std::optional<Schema> schema,
                   std::string version, Composition components) {
            auto &adapter = dynamic_cast<PythonOp &>(*rule);
            auto cls = py::type::of(py::cast(rule));
            auto root = py::type::of<Op>();
            unsigned mask = 0;
            for (auto [method, bit] : {std::pair{"infer", Infer},
                                       {"backward", Backward},
                                       {"partition", Partition},
                                       {"workload", Workload}})
                if (!cls.attr(method).is(root.attr(method))) mask |= bit;
            if (!schema && adapter.base.schema) schema = *adapter.base.schema;
            if (!schema) schema = Schema{.name = name};
            if (adapter.base.schema) schema->implementation = adapter.base.schema->implementation;
            schema->name = name;
            schema->version = std::move(version);
            CM_CHECK(!adapter.overrides || adapter.overrides == mask, "changed methods on registered Op");
            if (!adapter.overrides) adapter.overrides = mask;
            registry->add(std::move(*schema), mask ? std::move(rule) : adapter.base.rule, mask,
                          std::move(components));
        },
        "name"_a, "rule"_a.none(false), "schema"_a = py::none(), "version"_a = "1",
        "components"_a = Composition{});
    m.def("schema", [registry](const std::string &name) { return *registry->lookup(name).schema; });
    m.def("components", [registry](const std::string &name) {
        auto c = registry->lookup(name).components;
        return c ? *c : Composition{};
    });
    m.def("operators", [registry]() { return registry->names(); });
    m.def("communication_rules", &communication_rules);
}

} // namespace costmodel::flow
