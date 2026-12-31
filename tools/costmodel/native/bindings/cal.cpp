#include "bindings/cal.hpp"
#include "bindings/publish.hpp"
#include "hardware/calibration.hpp"

namespace costmodel {
namespace py = pybind11;
namespace {

py::object calibrate(py::handle specification, py::handle measurements, py::handle replacement) {
    std::optional<BudgetScope> local;
    if (!BudgetScope::current()) local.emplace();
    const auto& spec = specification.cast<const HardwareModel&>();
    size_t count = py::len(measurements);
    auto bytes = host_bytes(count, sizeof(PyObject*), sizeof(PyTupleObject) + 2 * sizeof(void*));
    auto storage = commit(reserve(bytes), bytes);
    std::vector<const Measurement*> samples;
    if (count > samples.max_size()) throw HostLimit();
    samples.reserve(count);
    py::tuple batch(count);
    for (size_t i = 0; i < count; ++i) {
        py::object item = measurements[py::int_(i)];
        batch[i] = item;
        samples.push_back(py::isinstance<Measurement>(item) ? item.cast<const Measurement*>() : nullptr);
    }

    HardwareModel expected;
    {
        py::gil_scoped_release unlock;
        expected = calibration::measure(spec, count, [&](size_t i) -> const Measurement& {
            if (!samples[i])
                throw py::type_error("measurements[" + std::to_string(i) + "] must be a Measurement");
            return *samples[i];
        });
    }
    if (replacement.is_none()) return binding::publish(std::move(expected));

    auto actual = replacement.attr("calibrate")(specification, batch);
    if (!py::isinstance<HardwareModel>(actual))
        throw py::value_error("calibration must return a HardwareModel");
    const auto& result = actual.cast<const HardwareModel&>();
    {
        py::gil_scoped_release unlock;
        CM_CHECK(&result != &spec, "calibration must return a separate hardware record");
        CM_CHECK(result == expected, "calibration disagrees with specification or measurements");
    }
    return actual;
}

} // namespace

void bind_cal(py::module_& m) {
    m.def("_cal", [] { return py::module_::import("costmodel.hardware").attr("_MeasuredCalibrator")(); });
    m.def("_calibrate", &calibrate);
}

} // namespace costmodel
