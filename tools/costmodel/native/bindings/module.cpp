#include <algorithm>
#include <bit>
#include <chrono>
#include <limits>
#include <string_view>

#include "bindings/column.hpp"

namespace costmodel {
namespace {

struct Lease {
    Py_buffer buffer{};

    explicit Lease(py::buffer source) {
        if (PyObject_GetBuffer(source.ptr(), &buffer, PyBUF_FULL_RO) < 0)
            throw py::error_already_set();
    }
    ~Lease() { PyBuffer_Release(&buffer); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
};

bool native_format(const Py_buffer& view) {
    std::string_view format(view.format ? view.format : "");
    bool native = true;
    bool native_size = format.size() == 1 || format.starts_with('@');
    if (format.size() == 2) {
        switch (format.front()) {
            case '@': case '=': break;
            case '<': native = std::endian::native == std::endian::little; break;
            case '>': case '!': native = std::endian::native == std::endian::big; break;
            default: input_error("format", "column", py::str(format), py::str("native or <>!=@"));
        }
        format.remove_prefix(1);
    }
    bool valid = (format == "B" && view.itemsize == 1)
        || (format == "H" && view.itemsize == 2)
        || (format == "I" && view.itemsize == 4)
        || (format == "L" && view.itemsize == (native_size ? py::ssize_t(sizeof(unsigned long)) : 4))
        || (format == "Q" && view.itemsize == 8);
    if (!valid)
        input_error("format", "column", py::str(format), py::str("unsigned B/H/I/L/Q"));
    return native || view.itemsize == 1;
}

void validate(const Py_buffer& view, py::ssize_t offset, py::ssize_t count) {
    if (view.ndim != 1 || !view.shape || !view.strides || view.suboffsets)
        input_error("shape", "column", py::int_(view.ndim), py::str("direct 1D buffer"));
    auto size = view.shape[0];
    if (view.len < 0 || view.len % view.itemsize || size != view.len / view.itemsize
        || (size && !view.buf))
        input_error("length", "column", py::int_(view.len), py::str("shape * itemsize"));
    if (offset < 0 || offset > size)
        input_error("offset", "column", py::int_(offset), py::int_(size));
    if (count < 0 || count > size - offset)
        input_error("length", "column", py::int_(count), py::int_(size - offset));
    // A valid exporter owns the full strided range. Check signed index
    // arithmetic separately, including for reversed views.
    if (size > 1) {
        auto bound = std::numeric_limits<py::ssize_t>::max() / (size - 1);
        if (view.strides[0] < -bound || view.strides[0] > bound)
            input_error("range", "column.stride", py::int_(view.strides[0]), py::int_(bound));
    }
}

py::object immutable_owner(py::buffer source) {
    auto root = source.ptr();
    if (PyMemoryView_Check(root)) root = PyMemoryView_GET_BASE(root);
    if (root && (PyBytes_CheckExact(root) || py::isinstance<Column>(root)))
        return py::reinterpret_borrow<py::object>(root);
    return {};
}

}  // namespace

Column::Column(std::shared_ptr<ColumnStats> stats, py::buffer source, int layout,
               py::ssize_t offset, py::ssize_t count) : stats_(std::move(stats)) {
    if (layout != version)
        input_error("version", "column", py::int_(layout), py::int_(version));
    Lease lease(source);
    const auto& view = lease.buffer;
    bool native = native_format(view);
    validate(view, offset, count);
    width_ = view.itemsize;
    auto stride = view.strides[0];
    auto data = static_cast<const std::byte*>(view.buf);
    if (count) data += offset * stride;
    auto length = count * width_;
    if (view.readonly && native && stride == view.itemsize
        && reinterpret_cast<uintptr_t>(data) % width_ == 0)
        owner_ = immutable_owner(source);

    if (owner_) {
        bytes_ = {data, length};
        ++stats_->borrows;
    } else if (length) {
        auto start = std::chrono::steady_clock::now();
        storage_.resize(length);
        if (native && stride == view.itemsize) {
            std::memcpy(storage_.data(), data, length);
        } else {
            for (py::ssize_t i = 0; i < count; ++i) {
                auto src = data + i * stride;
                auto dst = storage_.data() + i * width_;
                if (native) std::memcpy(dst, src, width_);
                else std::reverse_copy(src, src + width_, dst);
            }
        }
        auto elapsed = std::chrono::steady_clock::now() - start;
        copy_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        stats_->bytes_read += length;
        bytes_ = storage_;
    }
    ++stats_->handles;
}

Column::~Column() {
    if (!PyGILState_Check()) ++stats_->releases_without_gil;
    --stats_->handles;
    if (owner_) --stats_->borrows;
}

py::buffer_info Column::view() const {
    const char* format;
    switch (width_) {
        case 1: format = "B"; break;
        case 2: format = "H"; break;
        case 4: format = "I"; break;
        default: format = "Q";
    }
    return py::buffer_info(const_cast<std::byte*>(bytes_.data()), width_, format, 1,
                           {py::ssize_t(bytes_.size() / width_)}, {py::ssize_t(width_)}, true);
}

void bind_assessment(py::module_& module);
void bind_report(py::module_& module);
void bind_records(py::module_& module);
void bind_simulation(py::module_& module);
void bind_columns(py::module_& module);
void bind_proofs(py::module_& module);

PYBIND11_MODULE(_lazyinfra_costmodel, module) {
    auto stats = std::make_shared<ColumnStats>();
    module.attr("COLUMN_VERSION") = Column::version;
    py::class_<Column>(module, "Column", py::buffer_protocol())
        .def(py::init([stats](py::buffer source, py::ssize_t count,
                              py::ssize_t offset, int version) {
            return std::make_unique<Column>(stats, source, version, offset, count);
        }), py::arg("source"), py::arg("count"), py::arg("offset") = 0,
            py::arg("version") = Column::version,
            "Seal a range of unsigned elements. Count and offset are in elements.")
        .def_property_readonly("copied_bytes", &Column::copied_bytes)
        .def_property_readonly("copy_ns", &Column::copy_ns)
        .def_property_readonly("borrowed", &Column::borrowed)
        .def_buffer(&Column::view);
    module.def("column_stats", [stats] {
        using namespace py::literals;
        return py::dict("handles"_a=stats->handles, "borrows"_a=stats->borrows,
                        "bytes_read"_a=stats->bytes_read,
                        "releases_without_gil"_a=stats->releases_without_gil);
    });
    bind_columns(module);
    bind_proofs(module);
    bind_records(module);
    bind_assessment(module);
    bind_report(module);
    bind_simulation(module);
}

}  // namespace costmodel
