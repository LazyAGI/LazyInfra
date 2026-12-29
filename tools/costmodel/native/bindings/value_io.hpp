#pragma once

#include <cmath>

#include "bindings/boundary.hpp"
#include "common/value.hpp"

namespace costmodel {

// CPython can retain each distinct name object in its type lookup cache.
// Share only fixed field names, with local references in the current interpreter.
template<size_t N>
py::str attribute_name(const char (&name)[N]) {
    auto value = PyUnicode_InternFromString(name);
    if (!value) throw py::error_already_set();
    return py::reinterpret_steal<py::str>(value);
}

// Hold the GIL throughout import/export. Only this batch owns Python objects.
// Structural sharing uses typed content in ValueBuilder, never Python ==.
class ValueWriter {
    using Id = columns::Id;
    using Value = columns::Value;
    using Tag = columns::Tag;
    columns::ValueBuilder& builder_;
    py::object contracts_ = contracts();
    py::object frozen_ = contracts_.attr(attribute_name("FrozenMap"));
    py::object fraction_ = contracts_.attr(attribute_name("Fraction"));
    py::object projection_ = contracts_.attr(attribute_name("SnapshotView"));
    struct Record {
        std::string name;
        std::vector<std::pair<Id, py::object>> fields;
    };
    std::unordered_map<PyObject*, Record> records_;
    struct Entry { py::object owner; Value value; };
    columns::IndexMemory memory_{builder_.budget(), "values.input"};
    std::pmr::unordered_map<PyObject*, Entry> seen_{&memory_};

    static std::string_view text(py::handle obj) {
        Py_ssize_t length;
        auto data = PyUnicode_AsUTF8AndSize(obj.ptr(), &length);
        if (!data) throw py::error_already_set();
        return {data, size_t(length)};
    }

    Value write_record(py::handle obj, bool paged) {
        auto type = py::type::of(obj);
        auto entry = records_.find(type.ptr());
        if (entry == records_.end()) {
            auto key = contracts_.attr(attribute_name("_record_key"))(type);
            Record spec{key.cast<std::string>(), {}};
            for (auto field : contracts_.attr(attribute_name("_fields"))(type)) {
                auto name = py::reinterpret_borrow<py::object>(field);
                spec.fields.emplace_back(write(name).id, std::move(name));
            }
            entry = records_.emplace(type.ptr(), std::move(spec)).first;
        }
        auto& spec = entry->second;
        auto children = builder_.child_buffer(2*spec.fields.size());
        for (auto& [id, key] : spec.fields) {
            children.push_back(id);
            children.push_back(write(obj.attr(key),paged).id);
        }
        return builder_.insert(Tag::record, spec.name, children);
    }

    // Bound Python references to one import page even for a large storage
    // or message table. Dictionary ID equality is still global to this plan.
    Value sequence(py::handle obj, bool map, bool paged) {
        Id stride = map ? 2 : 1;
        Id count = columns::product(stride, py::len(obj));
        auto point = map ? "plan.map" : "plan.sequence";
        auto children = builder_.child_buffer(count,paged ? point : nullptr);
        std::unique_ptr<ValueWriter> page;
        auto items = map ? obj.attr(attribute_name("_rows"))() : py::reinterpret_borrow<py::object>(obj);
        for (auto item : items) {
            if (paged && children.size() % (4096*stride) == 0)
                page = std::make_unique<ValueWriter>(builder_);
            auto& writer = page ? *page : *this;
            if (map) {
                auto row = py::reinterpret_borrow<py::tuple>(item);
                children.push_back(writer.write(row[0]).id);
                children.push_back(writer.write(row[1]).id);
            } else children.push_back(writer.write(item).id);
        }
        return builder_.insert(map ? Tag::map : Tag::tuple, {}, children);
    }

    Value convert(py::handle obj, bool paged) {
        auto ptr = obj.ptr();
        if (PyUnicode_Check(ptr)) return builder_.insert(Tag::text, text(obj));
        if (PyLong_Check(ptr) || PyFloat_Check(ptr)) {
            bool integer = PyLong_Check(ptr);
            if (!integer) columns::require(std::isfinite(PyFloat_AS_DOUBLE(ptr)), "nonfinite number");
            // json encodes the numeric value, ignoring subclass display overrides.
            auto repr = integer ? PyLong_Type.tp_repr : PyFloat_Type.tp_repr;
            auto number = py::reinterpret_steal<py::str>(repr(ptr));
            if (!number) throw py::error_already_set();
            return builder_.insert(integer ? Tag::integer : Tag::floating, text(number));
        }
        if (PyBytes_Check(ptr))
            return builder_.insert(Tag::bytes, {PyBytes_AS_STRING(ptr), size_t(PyBytes_GET_SIZE(ptr))});
        if (PyTuple_Check(ptr) || PyList_Check(ptr))
            return sequence(obj,false,paged && PyTuple_Check(ptr) && py::len(obj)>4096);
        if (py::isinstance(obj, projection_)) return write(obj.attr(attribute_name("snapshot"))(),paged);
        if (py::isinstance(obj, frozen_)) return sequence(obj,true,paged);
        if (PyDict_Check(ptr)) return write(frozen_(obj));
        if (py::isinstance(obj, fraction_)) {
            std::array parts{write(obj.attr(attribute_name("numerator"))).id,
                             write(obj.attr(attribute_name("denominator"))).id};
            return builder_.insert(Tag::rational, {}, parts);
        }
        if (py::hasattr(obj, attribute_name("__dataclass_fields__"))) return write_record(obj,paged);
        throw py::type_error("unsupported D01 value");
    }

public:
    explicit ValueWriter(columns::ValueBuilder& builder) : builder_(builder) {}

    Value write(py::handle obj, bool paged = false) {
        if (obj.is_none()) return builder_.insert(Tag::null);
        if (PyBool_Check(obj.ptr()))
            return builder_.insert(Tag::boolean, obj.ptr() == Py_True ? "true" : "false");
        auto [it, inserted] = seen_.try_emplace(obj.ptr());
        auto& entry = it->second;
        if (!inserted) {
            columns::require(bool(entry.value), "cyclic D01 value");
            return entry.value;
        }
        entry.owner = py::reinterpret_borrow<py::object>(obj);
        entry.value = convert(obj,paged);
        return entry.value;
    }
};

template<class V> py::object read_value(V value) {
    using columns::Tag;
    using columns::Id;
    auto text = value.text();
    switch (value.tag()) {
        case Tag::missing: throw py::key_error("missing D01 value");
        case Tag::null: return py::none();
        case Tag::boolean: return py::bool_(text == "true");
        case Tag::integer: return py::int_(py::str(text));
        case Tag::floating: return py::float_(py::str(text));
        case Tag::text: return py::str(text);
        case Tag::bytes: return py::bytes(text.data(), text.size());
        case Tag::rational:
            return contracts().attr(attribute_name("Fraction"))(read_value(value.item(0)), read_value(value.item(1)));
        case Tag::tuple: {
            py::tuple items(value.size());
            for (Id i = 0; i < value.size(); ++i) items[i] = read_value(value.item(i));
            return items;
        }
        case Tag::map: case Tag::record: {
            py::dict fields;
            for (Id i = 0; i < value.size(); ++i)
                fields[read_value(value.key(i))] = read_value(value.item(i));
            if (value.tag() == Tag::map) return contracts().attr(attribute_name("FrozenMap"))(fields);
            py::object type = contracts().attr(attribute_name("_RECORDS"))[py::str(text)];
            // Keep pybind11's conversion and duplicate checks for unusual keys.
            // Ordinary records already have a complete string-keyed keyword dict.
            for (auto field : fields)
                if (!PyUnicode_CheckExact(field.first.ptr())) return type(**fields);
            auto result = PyObject_Call(type.ptr(), py::tuple().ptr(), fields.ptr());
            if (!result) throw py::error_already_set();
            return py::reinterpret_steal<py::object>(result);
        }
    }
    throw py::type_error("unknown D01 type");
}

}  // namespace costmodel
