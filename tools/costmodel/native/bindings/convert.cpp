#include "bindings/convert.hpp"
#include "bindings/views.hpp"

namespace costmodel::flow {
namespace {

std::string object_key(py::handle key) {
    if (PyUnicode_Check(key.ptr())) return py::cast<std::string>(key);
    if (key.is_none()) return "null";
    if (PyBool_Check(key.ptr())) return key.is(py::bool_(true)) ? "true" : "false";
    if (PyFloat_Check(key.ptr()) && !std::isfinite(PyFloat_AS_DOUBLE(key.ptr())))
        throw py::value_error("non-finite JSON key");
    if (PyLong_Check(key.ptr()) || PyFloat_Check(key.ptr())) return py::str(key).cast<std::string>();
    throw py::type_error("expected a JSON object key");
}

Json convert(py::handle obj, std::vector<PyObject*>& stack) {
    if (obj.is_none()) return nullptr;
    if (PyBool_Check(obj.ptr())) return obj.is(py::bool_(true));
    if (PyLong_Check(obj.ptr())) {
        int overflow = 0;
        auto n = PyLong_AsLongLongAndOverflow(obj.ptr(), &overflow);
        if (!overflow) return n;
        auto large = PyLong_AsUnsignedLongLong(obj.ptr());
        if (PyErr_Occurred()) throw py::error_already_set();
        return large;
    }
    if (PyFloat_Check(obj.ptr())) {
        double d = PyFloat_AS_DOUBLE(obj.ptr());
        if (!std::isfinite(d)) throw py::value_error("non-finite JSON number");
        return d;
    }
    if (PyUnicode_Check(obj.ptr())) return py::cast<std::string>(obj);
    if (has(stack, obj.ptr())) throw py::value_error("circular reference in JSON input");
    if (Py_EnterRecursiveCall(" while reading JSON input")) throw py::error_already_set();
    struct Leave {
        ~Leave() { Py_LeaveRecursiveCall(); }
    } leave;
    stack.push_back(obj.ptr());
    Json result;
    if (PyDict_Check(obj.ptr())) {
        result = Json::object();
        for (auto [key, value] : py::reinterpret_borrow<py::dict>(obj)) {
            auto name = object_key(key);
            if (result.contains(name)) throw py::value_error("duplicate JSON key " + name);
            result[name] = convert(value, stack);
        }
    } else if (PyList_Check(obj.ptr()) || PyTuple_Check(obj.ptr()) || py::isinstance<binding::Sequence>(obj)) {
        Json::array_t items;
        items.reserve(py::len(obj));
        for (auto item : obj) items.push_back(convert(item, stack));
        result = std::move(items);
    } else {
        throw py::type_error("expected a JSON-compatible value");
    }
    stack.pop_back();
    return result;
}
} // namespace

Json parse(py::handle value) {
    std::vector<PyObject*> stack;
    return convert(value, stack);
}

// Convert the requested data directly. Only file IO needs encoded JSON text.
py::object python(const Json& v, py::handle freeze) {
    if (v.is_object()) {
        py::dict d;
        for (const auto& [name, item] : v.items()) d[py::str(name)] = python(item, freeze);
        return freeze ? freeze(d) : std::move(d);
    }
    if (v.is_array()) {
        py::list items(v.size());
        size_t i = 0;
        for (auto& item : v) items[i++] = python(item, freeze);
        if (freeze) return py::tuple(items);
        return items;
    }
    if (v.is_string()) return py::str(v.get_ref<const std::string&>());
    if (v.is_boolean()) return py::bool_(v.get<bool>());
    if (v.is_number_unsigned()) return py::int_(v.get<uint64_t>());
    if (v.is_number_integer()) return py::int_(v.get<Int>());
    if (v.is_number_float()) return py::float_(v.get<double>());
    return py::none();
}
} // namespace costmodel::flow
