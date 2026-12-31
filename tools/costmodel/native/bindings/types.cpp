#include "bindings/convert.hpp"
#include "ops/op.hpp"

namespace costmodel::flow {

void bind_types(py::module_& m) {
    using namespace py::literals;
    py::class_<Mesh>(m, "Mesh")
        .def(py::init([](py::kwargs args) { return Mesh(parse(args)); }))
        .def_static("option_names", &Mesh::option_names)
        .def("portable", &Mesh::portable)
        .def("groups", &Mesh::groups)
        .def("etp_members", &Mesh::etp_members)
        .def("expert_replicas", &Mesh::expert_replicas)
        .def_property_readonly("sequence", &Mesh::sequence)
        .def_property_readonly("inner", &Mesh::inner)
        .def_property_readonly("data_axes", &Mesh::data_axes)
        .def_property_readonly("weight_group",
                               [](const Mesh& x) -> py::object {
                                   return x.weight_group().empty() ? py::none() : py::cast(x.weight_group());
                               })
        .def("__getattr__",
             [](const Mesh& x, const std::string& k) {
                 auto fields = x.portable();
                 if (!fields.contains(k)) throw py::attribute_error(k);
                 return fields.at(k);
             })
        .def("__eq__", [](const Mesh& a, const Mesh& b) { return a == b; });

    py::class_<TensorSpec>(m, "TensorSpec")
        .def(py::init([](Shape dims, std::string dtype, Shape segments) {
                 TensorSpec t{dims, dtype, segments};
                 t.check();
                 return t;
             }),
             "shape"_a, "dtype"_a = "bf16", "segments"_a = Shape{})
        .def_readonly("shape", &TensorSpec::shape)
        .def_readonly("dtype", &TensorSpec::dtype)
        .def_readonly("segments", &TensorSpec::segments)
        .def("width", py::overload_cast<Int, std::string>(&TensorSpec::width, py::const_), "n"_a,
             "dtype"_a = "")
        .def("with_shape", &TensorSpec::with_shape, "shape"_a, "dtype"_a = "");
    py::class_<LocalTensorSpec>(m, "LocalTensorSpec")
        .def(py::init<TensorSpec, Layout, Int, Shape>(), "logical"_a, "layout"_a = Layout{}, "stage"_a = 0,
             "padded"_a = Shape{})
        .def_readonly("logical", &LocalTensorSpec::logical)
        .def_readonly("layout", &LocalTensorSpec::layout)
        .def_readonly("stage", &LocalTensorSpec::stage)
        .def_readonly("padded", &LocalTensorSpec::padded)
        .def("at", &LocalTensorSpec::at)
        .def("place", &LocalTensorSpec::place)
        .def("local", &LocalTensorSpec::local)
        .def("size", &LocalTensorSpec::size);

    py::class_<Access>(m, "Access")
        .def(py::init<std::string, Int, std::optional<Int>, std::string>(), "ref"_a, "count"_a = 1,
             "elements"_a = py::none(), "region"_a = "full")
        .def_readonly("ref", &Access::ref)
        .def_readonly("count", &Access::count)
        .def_readonly("elements", &Access::elements)
        .def_readonly("region", &Access::region);
    py::implicitly_convertible<py::str, Access>();
    py::class_<View>(m, "View")
        .def(py::init<std::string, Int, Shape>(), "source"_a, "offset"_a = 0, "strides"_a = Shape{})
        .def_readonly("source", &View::source)
        .def_readonly("offset", &View::offset)
        .def_readonly("strides", &View::strides);
    py::class_<Transfer>(m, "Transfer")
        .def(py::init<std::string, std::string, Int, Int>(), "kind"_a, "group"_a, "bytes"_a, "count"_a = 1)
        .def_readonly("kind", &Transfer::kind)
        .def_readonly("group", &Transfer::group)
        .def_readonly("bytes", &Transfer::bytes)
        .def_readonly("count", &Transfer::count);
    py::class_<Phase>(m, "Phase")
        .def(py::init<std::string, std::vector<Access>, std::vector<Access>>(), "name"_a,
             "reads"_a = py::tuple(), "writes"_a = py::tuple())
        .def_readonly("name", &Phase::name)
        .def_readwrite("reads", &Phase::reads)
        .def_readwrite("writes", &Phase::writes)
        .def_readwrite("compute", &Phase::compute)
        .def_readwrite("aliases", &Phase::aliases)
        .def_readwrite("workspace", &Phase::workspace)
        .def_readwrite("estimate", &Phase::estimate)
        .def_readwrite("comm", &Phase::comm);
    py::class_<LogicalResult>(m, "LogicalResult")
        .def(py::init<Ports<TensorSpec>, Ports<TensorSpec>, Ports<TensorSpec>, Ports<Names>>(), "outputs"_a,
             "params"_a = py::dict(), "aux"_a = py::dict(), "routes"_a = py::dict())
        .def_readwrite("outputs", &LogicalResult::outputs)
        .def_readwrite("params", &LogicalResult::params)
        .def_readwrite("aux", &LogicalResult::aux)
        .def_readwrite("routes", &LogicalResult::routes)
        .def_readwrite("forward", &LogicalResult::forward);
    py::class_<PartitionResult>(m, "PartitionResult")
        .def(py::init<>())
        .def_readwrite("outputs", &PartitionResult::outputs)
        .def_readwrite("params", &PartitionResult::params)
        .def_readwrite("aux", &PartitionResult::aux)
        .def_readwrite("grad_layout", &PartitionResult::grad_layout)
        .def_readwrite("grad_groups", &PartitionResult::grad_groups)
        .def_readwrite("communication", &PartitionResult::communication);
}

} // namespace costmodel::flow
