#include "bindings/rank.hpp"
#include "bindings/convert.hpp"
#include "bindings/models.hpp"
#include "compiler/rank.hpp"

namespace costmodel {

void bind_rank(py::module_& m) {
    using namespace py::literals;
    py::classh<RankCompiler, DistributedCompiler>(m, "_RankCompiler")
        .def("compile",
             [](const RankCompiler& compiler, const BoundModels& models, std::shared_ptr<const Workload> w,
                Hardware h, const ParallelCandidate& c) {
                 CM_CHECK(!models.callback, "model callback snapshot cannot escape its request");
                 return compiler.compile(models, std::move(w), std::move(h), c);
             },
             "graphs"_a, "workload"_a, "hardware"_a, "candidate"_a,
             py::call_guard<py::gil_scoped_release>());
    m.def("_rank", [] { return std::make_shared<RankCompiler>(); });
}

} // namespace costmodel
