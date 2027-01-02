#include "bindings/views.hpp"

namespace costmodel::binding {

py::object freeze(py::object value) {
    if (py::isinstance<py::list>(value)) {
        auto items = py::reinterpret_borrow<py::list>(value);
        py::tuple result(items.size());
        for (size_t i = 0; i < items.size(); ++i) result[i] = freeze(items[i]);
        return result;
    }
    if (py::isinstance<py::dict>(value)) {
        auto items = py::reinterpret_borrow<py::dict>(value);
        for (auto [key, child] : items) items[key] = freeze(py::reinterpret_borrow<py::object>(child));
        return py::module_::import("frozendict").attr("frozendict")(items);
    }
    return value;
}

void bind_views(py::module_& m) {
    py::class_<Sequence>(m, "SequenceView")
        .def("__len__", [](const Sequence& rows) { return rows.size; })
        .def("__eq__", [](const Sequence& rows, py::sequence other) {
            if (!py::isinstance<Sequence>(other) && !py::isinstance<py::tuple>(other) &&
                !py::isinstance<py::list>(other)) return false;
            if (rows.size != other.size()) return false;
            for (size_t i = 0; i < rows.size; ++i)
                if (!rows.get(i).equal(other[i])) return false;
            return true;
        }, py::is_operator())
        .def("__getitem__",
             [](const Sequence& rows, py::ssize_t index) {
                 auto size = static_cast<py::ssize_t>(rows.size);
                 if (index < 0) index += size;
                 if (index < 0 || index >= size) throw py::index_error();
                 return rows.get(index);
             })
        .def("__getitem__",
             [](const Sequence& rows, const py::slice& slice) {
                 py::ssize_t start, stop, step, count;
                 if (!slice.compute(rows.size, &start, &stop, &step, &count)) throw py::error_already_set();
                 py::tuple result(count);
                 for (py::ssize_t i = 0; i < count; ++i) result[i] = rows.get(start + i * step);
                 return result;
             })
        .def("__getitem__", [](const Sequence& rows, const std::string& name) {
            if (!rows.find) throw py::type_error("expected an integer or slice");
            try {
                size_t i;
                {
                    py::gil_scoped_release release;
                    i = rows.find(name);
                }
                return rows.get(i);
            } catch (const std::out_of_range&) {
                throw py::key_error(name);
            }
        });
}

} // namespace costmodel::binding
