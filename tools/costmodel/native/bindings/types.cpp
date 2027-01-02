#include "bindings/convert.hpp"
#include "bindings/domain.hpp"
#include "bindings/stack.hpp"
#include "ir/model.hpp"
#include "bindings/views.hpp"

namespace costmodel::flow {

void bind_types(py::module_& m) {
    m.def("_stack_available", &binding::stack_available);
    // Distinguish predicted capacity refusals from allocation failures only
    // at the extraction boundary. Other callers keep the default translator.
    py::exception<HostLimit> limit(m, "_HostLimit", PyExc_MemoryError);
    m.def("_hold_extraction", [limit](Bytes bytes, py::object cache) {
        try {
            return binding::hold_input(bytes, std::move(cache));
        } catch (const HostLimit& error) {
            py::set_error(limit, error.what());
            throw py::error_already_set();
        }
    });
    using namespace py::literals;
    // ParallelCandidate.mesh publishes an aliasing shared_ptr. Its holder
    // must accept that alias even on pybind11 3.0.0.
    py::classh<Mesh>(m, "Mesh")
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
        .def_readonly("tp", &Mesh::tp)
        .def_readonly("dp", &Mesh::dp)
        .def_readonly("zero", &Mesh::zero)
        .def_readonly("fsdp", &Mesh::fsdp)
        .def_readonly("ep", &Mesh::ep)
        .def_readonly("etp", &Mesh::etp)
        .def_readonly("cp", &Mesh::cp)
        .def_readonly("pp", &Mesh::pp)
        .def_readonly("gtp", &Mesh::gtp)
        .def_readonly("gtp_alignment", &Mesh::gtp_alignment)
        .def_readonly("sp", &Mesh::sp)
        .def_property_readonly("gtp_remat", &Mesh::gtp_remat)
        .def_property_readonly("replica", &Mesh::replica)
        .def("__eq__", [](const Mesh& a, const Mesh& b) { return a == b; }, py::is_operator());

    py::class_<TensorSpec>(m, "TensorSpec")
        .def(py::init([](const Json& dims, std::string dtype, const Json& segments) {
                 TensorSpec t{read_shape(dims), dtype, read_shape(segments)};
                 t.check();
                 return t;
             }),
             "shape"_a, "dtype"_a = "bf16", "segments"_a = Shape{})
        .def_property_readonly("shape", binding::table(&TensorSpec::shape))
        .def_readonly("dtype", &TensorSpec::dtype)
        .def_property_readonly("segments", binding::table(&TensorSpec::segments))
        .def(
            "width",
            [](const TensorSpec& t, const Json& width, std::string type) {
                CM_CHECK(width.is_number_integer(), "expected integer width");
                return t.width(width.get<Int>(), type);
            },
            "n"_a, "dtype"_a = "")
        .def(
            "with_shape",
            [](const TensorSpec& t, const Json& shape, std::string type) {
                return t.with_shape(read_shape(shape), type);
            },
            "shape"_a, "dtype"_a = "");
    py::class_<LocalTensorSpec>(m, "LocalTensorSpec")
        .def(py::init<TensorSpec, Layout, Int, Shape>(), "logical"_a, "layout"_a = Layout{}, "stage"_a = 0,
             "padded"_a = Shape{})
        .def_readonly("logical", &LocalTensorSpec::logical)
        .def_property_readonly("layout", binding::snapshot(&LocalTensorSpec::layout))
        .def_readonly("stage", &LocalTensorSpec::stage)
        .def_readonly("sequence_dim", &LocalTensorSpec::sequence_dim)
        .def_property_readonly("padded", binding::table(&LocalTensorSpec::padded))
        .def_property_readonly("row_segments", binding::table(&LocalTensorSpec::row_segments))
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
        .def_property_readonly("strides", binding::table(&View::strides));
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
        .CM_REPLACE(Phase, reads)
        .CM_REPLACE(Phase, writes)
        .CM_REPLACE(Phase, compute)
        .CM_REPLACE(Phase, aliases)
        .def("add_compute",
             [](Phase& p, const std::string& key, Int amount) {
                 auto it = p.compute.find(key);
                 auto previous = it == p.compute.end() ? 0 : it->second;
                 p.compute[key] = checked_add(previous, amount);
             })
        .def_readwrite("workspace", &Phase::workspace)
        .def_readwrite("estimate", &Phase::estimate)
        .def_readwrite("comm", &Phase::comm);
    py::class_<LogicalResult>(m, "LogicalResult")
        .def(py::init<Ports<TensorSpec>, Ports<TensorSpec>, Ports<TensorSpec>, Ports<Names>>(), "outputs"_a,
             "params"_a = py::dict(), "aux"_a = py::dict(), "routes"_a = py::dict())
        .CM_REPLACE(LogicalResult, outputs)
        .CM_REPLACE(LogicalResult, params)
        .CM_REPLACE(LogicalResult, aux)
        .CM_REPLACE(LogicalResult, routes)
        .def_readwrite("forward", &LogicalResult::forward);
    py::class_<PartitionResult>(m, "PartitionResult")
        .def(py::init<>())
        .CM_REPLACE(PartitionResult, outputs)
        .CM_REPLACE(PartitionResult, params)
        .CM_REPLACE(PartitionResult, aux)
        .CM_REPLACE(PartitionResult, grad_layout)
        .CM_REPLACE(PartitionResult, grad_groups)
        .def_readwrite("communication", &PartitionResult::communication);
}

} // namespace costmodel::flow
