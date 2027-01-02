#include "bindings/cal.hpp"
#include "bindings/publish.hpp"
#include "bindings/storage.hpp"
#include "hardware/calibration.hpp"

namespace costmodel {
namespace py = pybind11;
namespace {

// Accessed with the GIL held. Overlapping calibrations may borrow the same
// read-only sequence, even while the first one has released the GIL to group it.
struct SampleInput {
    struct Entry {
        Lease lease;
        size_t readers;
    };
    static inline std::map<PyObject*, Entry> active;
    PyObject* key;

    explicit SampleInput(py::handle value) : key(value.ptr()) {
        if (auto it = active.find(key); it != active.end()) {
            ++it->second.readers;
            return;
        }
        // Use the built-in size, including excess list capacity, without
        // invoking application-defined __sizeof__ or reading any samples.
        Bytes bytes = Py_TYPE(key)->tp_basicsize;
        if (PyList_Check(key) || PyTuple_Check(key)) {
            auto* type = PyList_Check(key) ? &PyList_Type : &PyTuple_Type;
            bytes = py::handle(reinterpret_cast<PyObject*>(type)).attr("__sizeof__")(value).cast<Bytes>();
        }
        if (PyObject_IS_GC(key)) bytes = host_bytes(1, bytes, 2 * sizeof(void*));
        active.emplace(key, Entry{binding::storage(bytes), 1});
    }

    SampleInput(const SampleInput&) = delete;
    ~SampleInput() {
        auto it = active.find(key);
        if (!--it->second.readers) active.erase(it);
    }
};

py::object calibrate(py::handle specification, py::handle measurements, py::handle replacement, bool cache) {
    std::optional<BudgetScope> local;
    if (!BudgetScope::current()) local.emplace();
    const auto& spec = specification.cast<const HardwareModel&>();
    size_t count = py::len(measurements);
    const bool frozen = PyTuple_Check(measurements.ptr()) &&
                        py::type::of(measurements).is(py::module_::import("costmodel._storage").attr("Batch")) &&
                        py::hasattr(measurements, "_storage");
    std::optional<SampleInput> original;
    if (!frozen) original.emplace(measurements);
    std::vector<const Measurement*> samples;
    if (count > samples.max_size()) throw HostLimit();
    samples.reserve(count);
    auto batch = frozen ? py::reinterpret_borrow<py::tuple>(measurements) : binding::snapshot_batch(count);
    for (size_t i = 0; i < count; ++i) {
        py::object item = measurements[py::int_(i)];
        if (!frozen) batch[i] = item;
        samples.push_back(py::isinstance<Measurement>(item) ? item.cast<const Measurement*>() : nullptr);
        if (calibration::completed_block(i + 1, count)) {
            py::gil_scoped_release unlock;
            calibration::report_block("calibrate_read", i + 1, cache);
        }
    }

    HardwareModel expected;
    {
        py::gil_scoped_release unlock;
        expected = calibration::measure(spec, count, [&](size_t i) -> const Measurement& {
            if (!samples[i])
                throw py::type_error("measurements[" + std::to_string(i) + "] must be a Measurement");
            return *samples[i];
        }, cache);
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
    m.def("_calibrate", &calibrate, py::arg("specification"), py::arg("measurements"),
          py::arg("replacement"), py::arg("cache") = false);
}

} // namespace costmodel
