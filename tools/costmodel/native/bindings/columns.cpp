#include <pybind11/stl.h>

#include "bindings/column.hpp"
#include "planning/draft.hpp"
#include "bindings/plan_io.hpp"

namespace costmodel {
namespace {
using namespace columns;
using namespace py::literals;
constexpr Id default_limit = 1'024'000'000;
constexpr Id default_reserve = 8'388'608;

template<class Rows>
const Dense& find_column(const Rows& rows, std::string_view name) {
    const Dense* found = nullptr;
    rows.layout([&](auto key, const Dense& col) {
        if (name == key) found = &col;
    });
    if (!found) throw py::key_error(std::string(name));
    return *found;
}

template<class Rows>
py::dict layout(const Rows& rows) {
    py::dict result;
    rows.layout([&](auto key, const Dense& col) {
        result[py::str(key)] = py::dict("size"_a=col.size(), "width"_a=col.width(),
                                         "bytes"_a=col.bytes(), "capacity"_a=col.capacity());
    });
    return result;
}

template<class F>
py::object checked(F run) {
    try {
        return run();
    } catch (const MemoryLimit& error) {
        return contracts().attr("Failure")("INCOMPLETE", "host_memory", error.point,
                                            "actual"_a=error.limit, "required"_a=error.required);
    } catch (const std::bad_alloc&) {
        return contracts().attr("Failure")("INCOMPLETE", "host_memory", "column");
    }
}

template<class Rows, class... Args>
py::object seal(py::dict data, Budget budget, Args... args) {
    return checked([&] {
        budget.check("columns.input", sizeof(Rows));
        // Hold each owner separately: the Python dictionary itself may be
        // cleared by another thread during construction.
        std::vector<py::object> owners;
        Fields fields;
        for (auto item : data) {
            auto key = py::cast<std::string>(item.first);
            const auto& col = py::cast<const Column&>(item.second);
            owners.emplace_back(py::reinterpret_borrow<py::object>(item.second));
            fields.emplace(std::move(key), Input(col.bytes(), col.width()));
        }
        std::shared_ptr<Rows> rows;
        {
            py::gil_scoped_release release;
            if constexpr (std::is_same_v<Rows, BaseRows>)
                rows = std::make_shared<Rows>(budget, fields, args...);
            else {
                auto [base, positions, details] = std::tuple(args...);
                rows = std::make_shared<Rows>(budget, base, fields, positions, details);
            }
        }
        return py::cast(std::move(rows));
    });
}

// Return one bounded chunk in the old width and native byte order. Zero is
// a valid prefix, so NO_ID denotes an omitted prefix.
template<class T, class F>
py::bytes encode(Budget budget, Id size, F value) {
    Id bytes = product(size, sizeof(T));
    budget.check("column.export", bytes);
    if (bytes > PY_SSIZE_T_MAX) throw std::overflow_error("wire length");
    auto raw = PyBytes_FromStringAndSize(nullptr, py::ssize_t(bytes));
    if (!raw) throw py::error_already_set();
    auto result = py::reinterpret_steal<py::bytes>(raw);
    auto dest = PyBytes_AS_STRING(raw);
    for (Id i = 0; i < size; ++i) {
        Id v = value(i);
        if (v > std::numeric_limits<T>::max()) throw std::overflow_error("wire field");
        T element = T(v);
        std::memcpy(dest + i*sizeof(T), &element, sizeof(T));
    }
    return result;
}

py::bytes legacy(const BaseRows& rows, std::string_view name, Id start, Id stop, Id prefix) {
    require(start <= stop, "chunk order");
    auto budget = rows.budget;
    auto& graph = rows.graph;
    if (name == "uses") {
        require(stop <= rows.size(), "uses range");
        Id count = 0;
        for (Id i = start; i < stop; ++i) count = add(count, graph.reader_count()[i]);
        Id row = start, j = 0;
        return encode<uint32_t>(budget, count, [&](Id) {
            while (j == graph.reader_count()[row]) { ++row; j = 0; }
            return graph.readers(row)[j++];
        });
    }
    if (name == "ends") {
        require(stop <= rows.size()+1, "ends range");
        if (prefix == NO_ID) {
            prefix = 0;
            for (Id i = 0; i < start; ++i) prefix = add(prefix, graph.reader_count()[i]);
        }
        return encode<uint32_t>(budget, stop-start, [&](Id j) {
            if (j) prefix = add(prefix, graph.reader_count()[start+j-1]);
            return prefix;
        });
    }
    if (name == "offset" || name == "parents") {
        auto& values = find_column(rows, name);
        require(stop <= values.size(), "edge range");
        return encode<uint32_t>(budget, stop-start, [&](Id j) { return values[start+j]; });
    }
    require(stop <= rows.size(), "base range");
    using Getter = Id (BaseRows::*)(Id) const;
    auto field = [&](auto type, Getter get) {
        return encode<decltype(type)>(budget, stop-start, [&](Id j) { return (rows.*get)(start+j); });
    };
    if (name == "slots") return field(Id{}, &BaseRows::slots);
    if (name == "duration") return field(Id{}, &BaseRows::duration);
    if (name == "released") return field(Id{}, &BaseRows::released);
    if (name == "allowed") return field(Id{}, &BaseRows::allowed);
    if (name == "demand") return field(uint32_t{}, &BaseRows::demand);
    if (name == "group") return field(uint32_t{}, &BaseRows::group);
    auto& values = find_column(rows, name);
    require(stop <= values.size(), "column range");
    return encode<uint32_t>(budget, stop-start, [&](Id j) { return values[start+j]; });
}

py::bytes dispatch(const BoundRows& rows, std::string_view name, Id start, Id stop) {
    require(start <= stop && stop <= rows.size(), "schedule range");
    auto& plan = rows.plan;
    if (name == "tail") return encode<uint32_t>(rows.budget, stop-start, [&](Id j) {
        Id value = plan.prev(start+j);
        if (value != NO_ID && value > INT32_MAX) throw std::overflow_error("signed tail");
        return value == NO_ID ? Id(UINT32_MAX) : value;
    });
    if (name == "recorded") return encode<uint8_t>(rows.budget, stop-start, [&](Id j) {
        return plan.recorded(start+j);
    });
    auto& values = find_column(rows, name);
    require(stop <= values.size(), "dispatch range");
    auto get = [&](Id j) { return values[start+j]; };
    if (name == "lane") return encode<uint8_t>(rows.budget, stop-start, get);
    return encode<uint32_t>(rows.budget, stop-start, get);
}

template<class Rows>
auto bind_rows(py::module_& module, const char* name) {
    return py::class_<Rows, std::shared_ptr<Rows>>(module, name)
        .def("__len__", &Rows::size)
        .def("column", [](std::shared_ptr<Rows> owner, std::string_view key) {
            return ReadOnly{owner, find_column(*owner, key).view()};
        })
        .def("layout", &layout<Rows>)
        .def_property_readonly("usage", [](const Rows& rows) {
            auto& b = rows.budget;
            return py::dict("charged"_a=b.allocated, "peak_admission"_a=b.peak,
                            "metadata"_a=sizeof(Rows));
        });
}

template<class Range>
py::tuple ids(Range range) {
    py::list result;
    for (Id row : range) result.append(row);
    return py::tuple(result);
}
}  // namespace

void bind_columns(py::module_& module) {
    py::class_<ReadOnly>(module, "SealedColumn", py::buffer_protocol()).def_buffer(&ReadOnly::buffer);
    py::class_<Annotations, std::shared_ptr<Annotations>>(module, "Annotations");
    py::class_<PlanDraft>(module, "PlanDraft")
        .def(py::init([](Id limit, Id reserve, Id pending) {
            return std::make_unique<PlanDraft>(Budget{limit, pending, reserve});
        }), "limit"_a=default_limit, "reserve"_a=default_reserve, "pending"_a=0)
        .def("extend", [](PlanDraft& draft, py::tuple rows, py::tuple services) {
            return checked([&] { return draft.extend(rows, services); });
        })
        .def("seal", [](PlanDraft& draft, py::object roots, py::tuple profiles) {
            return checked([&] { return py::cast(draft.seal(roots, profiles)); });
        }, "roots"_a, "profiles"_a=py::tuple());
    bind_rows<BaseRows>(module, "BaseRows")
        .def("representatives", [](const BaseRows& base) {
            auto budget = base.budget;
            auto rows = allocate<uint32_t>(budget, base.profiles(), "profiles.examples");
            std::fill(rows.begin(), rows.end(), UINT32_MAX);
            for (Id i = 0; i < base.size(); ++i) {
                require(i < UINT32_MAX, "representative range");
                auto& first = rows[base.profile(i)];
                if (first == UINT32_MAX) first = uint32_t(i);
            }
            return encode<uint32_t>(budget, rows.size(), [&](Id i) { return rows[i]; });
        })
        .def_property_readonly("profiles", &BaseRows::profiles)
        .def("select_profiles", [](const BaseRows& base, const std::vector<Id>& profiles) {
            auto budget = base.budget;
            Dense selected(budget, base.profiles(), 1);
            for (Id p : profiles) selected.set(p, 1);
            Id count = 0;
            for (Id i = 0; i < base.size(); ++i) count += selected[base.profile(i)];
            Id i = 0;
            return encode<uint32_t>(budget, count, [&](Id) {
                while (!selected[base.profile(i)]) ++i;
                return i++;
            });
        })
        .def("plan_digest", &plan_digest)
        .def("field", [](const BaseRows& base, Id i, std::string_view name) {
            return maybe_read(base.field(i, name));
        })
        .def("attribute", [](const BaseRows& base, Id i, std::string_view name) {
            return maybe_read(base.field(i, "attrs").get(name));
        })
        .def("policy", [](const BaseRows& base, Id i) {
            auto attrs = base.field(i, "attrs");
            py::dict policy;
            for (auto name : {"schedule", "group", "serial", "position", "bitmap", "protocol",
                              "runtime", "message"})
                if (auto value = attrs.get(name)) policy[name] = read_value(value);
            return policy;
        })
        .def("key_matches", [](const BaseRows& base, Id i, const py::object& key) {
            auto id = base.field(i, "id");
            auto matches = [&](const auto& name) {
                auto value = id.get(name);
                py::object attr = key.attr(attribute_name(name));
                if (value.tag() == Tag::text && PyUnicode_CheckExact(attr.ptr()))
                    return py::cast<std::string_view>(attr) == value.text();
                if (value.tag() == Tag::null) return attr.is_none();
                return read_value(value).equal(attr);
            };
            return matches("stage") && matches("layer") && matches("operation") &&
                   matches("block") && matches("purpose");
        })
        .def("key_wire", [](const BaseRows& base, const std::vector<Id>& indices) {
            canonical::Text out;
            for (Id i = 0; i < indices.size(); ++i) {
                if (i) out.update(",");
                canonical::write(out, base.field(indices[i], "id"));
            }
            return py::bytes(out.data);
        })
        .def("instruction", [](const BaseRows& base, Id i) {
            require(bool(base.details), "missing instructions");
            return read_value(base.details->instruction(i));
        })
        .def("pages", [](const BaseRows& base, const std::vector<Id>& rows) {
            py::gil_scoped_release release;
            require(bool(base.details), "missing instructions");
            constexpr std::string_view refs[] = {"costmodel.contracts.InstructionId", "costmodel.contracts.SignalId"};
            std::vector<std::string> pages;
            for (Id start = 0; start < rows.size(); start += 256) {
                canonical::Sha256 hash;
                hash.update(canonical::prefix);
                hash.update(R"(["list",[)");
                for (Id i = start; i < std::min<Id>(start + 256, rows.size()); ++i) {
                    if (i != start) hash.update(",");
                    canonical::write(hash, base.details->instruction(rows[i]), refs);
                }
                hash.update("]]]");
                pages.push_back(hash.hex());
            }
            return pages;
        })
        .def("chunk", [](const BaseRows& rows, std::string_view name, Id start, Id stop, Id prefix) {
            return checked([&] { return legacy(rows, name, start, stop, prefix); });
        }, "name"_a, "start"_a, "stop"_a, "prefix"_a=NO_ID);
    bind_rows<BoundRows>(module, "BoundRows")
        .def("submit", &BoundRows::submit)
        .def("priority", &BoundRows::priority)
        .def("host", [](const BoundRows& plan, Id i) { return ids(plan.host(i)); })
        .def("predecessors", [](const BoundRows& view, Id i) { return ids(view.plan.predecessors(i)); })
        .def("chunk", [](const BoundRows& rows, std::string_view name, Id start, Id stop) {
            return checked([&] { return dispatch(rows, name, start, stop); });
        })
        .def("sync_count", [](const BoundRows& rows, Id rank, bool waits) {
            return rows.sync.count(rank, waits);
        })
        .def("sync_at", [](const BoundRows& rows, Id rank, bool waits, Id j) {
            return rows.sync.get(rank, waits, j);
        });
    py::class_<Draft>(module, "RowDraft")
        .def(py::init<>())
        .def("extend", [](Draft& draft, py::bytes rows, py::bytes parents,
                          Id limit, Id reserve, Id pending) {
            return checked([&] {
                auto view = [](py::bytes data) {
                    return Input(std::as_bytes(std::span(PyBytes_AS_STRING(data.ptr()),
                                                         size_t(PyBytes_GET_SIZE(data.ptr())))), 4);
                };
                Budget budget{limit, pending, reserve};
                draft.extend(budget, view(rows), view(parents));
                return py::none();
            });
        }, "rows"_a, "parents"_a, "limit"_a=default_limit, "reserve"_a=default_reserve, "pending"_a=0)
        .def("seal", [](Draft& draft, py::dict profiles, Id limit, Id reserve, Id pending,
                         std::shared_ptr<Annotations> details) {
            return checked([&] {
                Budget budget{limit, pending, reserve};
                Fields inputs;
                for (auto pair : profiles) {
                    const auto& column = py::cast<const Column&>(pair.second);
                    inputs.emplace(py::cast<std::string>(pair.first), Input(column.bytes(), column.width()));
                }
                return py::cast(draft.seal(budget, inputs, details));
            });
        }, "profiles"_a, "limit"_a=default_limit, "reserve"_a=default_reserve, "pending"_a=0,
           "details"_a=nullptr);
    module.def("seal_base", [](py::dict fields, Id limit, Id reserve, Id pending,
                                std::shared_ptr<Annotations> details) {
        return seal<BaseRows>(fields, {limit, pending, reserve}, details);
    }, "fields"_a, "limit"_a=default_limit, "reserve"_a=default_reserve, "pending"_a=0, "details"_a=nullptr);
    module.def("bind_view", [](std::shared_ptr<BaseRows> base, py::dict fields,
                               Id limit, Id reserve, Id pending, bool positions, std::shared_ptr<Annotations> details) {
        if (!base) throw py::value_error("base handle");
        return seal<BoundRows>(fields, {limit, pending, reserve}, base, positions, details);
    }, "base"_a, "fields"_a, "limit"_a=default_limit, "reserve"_a=default_reserve,
       "pending"_a=0, "positions"_a=false, "details"_a=nullptr);
    module.attr("_memory_budget") = py::module_::import("contextvars").attr("ContextVar")(
        "plan_budget", "default"_a=py::dict());
    py::class_<Promise>(module, "_Promise")
        .def("__enter__", &Promise::enter)
        .def("__exit__", [](Promise& p, py::args) { p.leave(); })
        .def("shrink", &Promise::shrink)
        .def("close", &Promise::close);
    module.def("_host_usage", [] {
        auto& h = host();
        Budget b;
        Sample sample;
        Id required, mapped, evictions, caches, windows, promises;
        {
            std::lock_guard lock(h.gate);
            required = h.demand(b, 0, true, &sample);
            promises = h.promises.size();
            mapped = h.mapped;
            evictions = h.evictions;
            caches = h.caches.size();
            windows = h.windows.size();
        }
        return py::dict("required"_a=required, "rss"_a=sample.rss,
                        "promises"_a=promises, "promised"_a=sample.promised,
                        "reserve"_a=b.reserve, "external"_a=b.pending,
                        "mapped"_a=mapped, "missing"_a=sample.missing, "evictions"_a=evictions,
                        "caches"_a=caches, "windows"_a=windows);
    });
    // Called with the GIL and without host().gate. The C API skips a GC in progress.
    module.def("_collect_garbage", &PyGC_Collect);
    module.def("admit", [](std::string point, Id growth, Id limit, Id reserve, Id pending, bool retain) {
        return checked([&] {
            Budget b{limit, pending, reserve};
            if (retain) return py::cast(std::make_unique<Promise>(point.c_str(), growth, b));
            b.check(point.c_str(), growth, true);
            return py::cast(b.peak);
        });
    }, "point"_a, "growth"_a, "limit"_a=default_limit, "reserve"_a=default_reserve,
       "pending"_a=0, "retain"_a=false);
}

}  // namespace costmodel
