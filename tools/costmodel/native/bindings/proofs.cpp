#include <pybind11/stl.h>

#include "common/canonical.hpp"
#include "planning/sealed.hpp"
#include "bindings/value_io.hpp"

namespace costmodel {
namespace {
using namespace columns;

bool enabled(Value value) {
    if (!value) return false;
    auto result = PyObject_IsTrue(read_value(value).ptr());
    if (result < 0) throw py::error_already_set();
    return result;
}

// One byte per shared service. Keep expression/bitmap distinct from conditional
// execution: the latter only disqualifies its own storage witness.
py::bytes proof_flags(const BaseRows& base) {
    require(bool(base.details), "missing proof input");
    std::string result(base.profiles(), 0);
    for (Id p = 0; p < base.profiles(); ++p) {
        auto service = base.details->service(p);
        auto phase = service.get("phase").text();
        auto attrs = service.get("attrs");
        bool runtime = enabled(service.get("expression")) || enabled(attrs.get("expr")) || enabled(attrs.get("bitmap"));
        bool condition = enabled(service.get("schedule").get("condition"));
        bool initial = phase == "initialize" || enabled(attrs.get("runtime").get("once"))
                       || enabled(attrs.get("semantic").get("cold_start_only"));
        bool work = !initial && (phase == "forward" || phase == "backward");
        result[p] = runtime | (condition << 1) | (initial << 2) | (work << 3);
    }
    return py::bytes(result);
}

// Project only the operands required by the existing exact Python formulas.
// Keep serial stage order and the distinction between absent and empty fields.
py::tuple stage_demands(const BaseRows& base, Id profile, bool stream) {
    require(bool(base.details) && profile < base.profiles(), "missing proof profile");
    auto stages = base.details->service(profile).get("stages");
    py::tuple result(stages.size());
    for (Id i = 0; i < stages.size(); ++i) {
        auto stage = stages.item(i);
        auto key = stage.get("key");
        if (stage.tag() != Tag::map || (stream && key && key.tag() != Tag::map)) {
            result[i] = read_value(stage);
            continue;
        }
        py::dict data;
        if (stream && key.get("primitive")) {
            for (auto name : {"totals", "peaks"})
                if (auto v = stage.get(name)) data[name] = read_value(v);
            py::dict marker;
            marker["primitive"] = py::none();
            data["key"] = std::move(marker);
        } else if (auto v = stage.get("essential")) {
            data["essential"] = read_value(v);
        }
        result[i] = std::move(data);
    }
    return result;
}

// Only the three lists of owner IDs enter a capacity proof. The caller asks
// for bounded batches in original key order, including accesses without a
// corresponding allocation or release.
py::tuple storage_uses(const BaseRows& base, const std::vector<Id>& rows) {
    std::unordered_map<Id, py::object> ids;
    auto owners = [&](Value list, bool accesses) {
        py::tuple result(list.size());
        for (Id i = 0; i < list.size(); ++i) {
            auto owner = accesses ? list.item(i).get("storage") : list.item(i);
            auto [it, inserted] = ids.try_emplace(owner.id);
            if (inserted) it->second = read_value(owner);
            result[i] = it->second;
        }
        return result;
    };
    py::tuple result(rows.size());
    for (Id n = 0; n < rows.size(); ++n) {
        Id i = rows[n];
        require(i < base.size(), "missing proof row");
        result[n] = py::make_tuple(owners(base.field(i, "allocate"), false),
                                   owners(base.field(i, "release"), false),
                                   owners(base.field(i, "cost").get("accesses"), true));
    }
    return result;
}
}  // namespace

void bind_proofs(py::module_& module) {
    module.def("training_digest", [](py::object graph, const std::vector<std::string>& shared) {
        // Release writer-owned Python references before hashing the owned DAG.
        columns::Budget budget;
        columns::ValueBuilder values(budget);
        auto root = ValueWriter(values).write(graph);
        std::vector<std::string_view> names(shared.begin(), shared.end());
        py::gil_scoped_release release;
        return canonical::digest(root, names);
    }, py::arg("graph"), py::arg("shared") = py::tuple());
    module.def("proof_flags", &proof_flags);
    module.def("stage_demands", &stage_demands);
    module.def("storage_uses", &storage_uses);
}

}  // namespace costmodel
