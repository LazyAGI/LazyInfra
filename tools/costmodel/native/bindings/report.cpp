#include <pybind11/stl.h>

#include "records/result.hpp"
#include "bindings/value_io.hpp"

namespace costmodel {
namespace {
using namespace records;

// Within a packed profile the stage and operation are fixed. Packed.key
// omits the layer on publish. Call is the unique physical row number.
std::vector<Id> last_rows(const columns::BaseRows& base, const std::vector<bool>& publish) {
    require(publish.size() == base.profiles(), "report profile coverage");
    std::vector<Id> last(base.profiles(), columns::NO_ID);
    for (Id row = 0; row < base.size(); ++row) {
        auto profile = base.profile(row);
        auto key = [&](Id i) {
            return std::tuple{base.rank[i], publish[profile] ? Id{0} : base.layer(i), i};
        };
        auto& previous = last[profile];
        if (previous == columns::NO_ID || key(previous) < key(row)) previous = row;
    }
    std::erase(last, columns::NO_ID);
    return last;
}

// Preserve the public map order supplied by the plan. Identical service
// profiles have identical stages, but an intervening key can override a spec.
py::list stages(const columns::BaseRows& base, const std::vector<Id>& rows) {
    require(rows.size() <= page_size, "report page size");
    py::list result;
    std::unordered_map<Id, py::object> shared;
    for (auto row : rows) {
        require(row < base.size(), "report row");
        auto [pos, fresh] = shared.try_emplace(base.profile(row));
        if (fresh) pos->second = read_value(base.field(row, "stages"));
        result.append(pos->second);
    }
    return result;
}

py::list precision(const columns::BaseRows& base, Id start) {
    py::list rows;
    auto end = std::min(base.size(), add(start, page_size));
    for (Id row = start; row < end; ++row) {
        auto attrs = base.field(row, "attrs");
        auto entry = attrs.get("precision");
        auto transfers = attrs.get("precision_transfers");
        if (!entry && !transfers.size()) continue;
        auto key = read_value(base.field(row, "id"));
        auto wave = read_value(base.field(row, "wave"));
        if (entry) rows.append(py::make_tuple(key, wave, read_value(entry)));
        else for (Id i = 0; i < transfers.size(); ++i)
            rows.append(py::make_tuple(key, wave, read_value(transfers.item(i))));
    }
    return rows;
}

py::list bindings(const Result& run, Id number) {
    auto page = run.page(number);
    py::list result;
    for (Id row = 0; row < page.rows(); ++row) {
        if (page[Column::kind][row] != Id(Kind::bind)) continue;
        result.append(read_value(page.detail(row).get("instruction").get("stages")));
    }
    return result;
}

py::list starts(const Result& run, const std::vector<Id>& ordinals) {
    require(ordinals.size() <= page_size, "report chain length");
    std::optional<Block> page;
    py::list times;
    for (auto ordinal : ordinals) {
        require(ordinal < run.size(), "report ordinal");
        if (!page || page->number() != 1 + ordinal / page_size)
            page.emplace(run.page(ordinal / page_size));
        times.append(read_value(page->detail(ordinal % page_size).get("start_ns")));
    }
    return times;
}

// Discard unrelated records, especially memory snapshots, before decoding.
// The queue of profiles for a launch may cross a page boundary.
py::list services(const Result& run, Id number, bool domains) {
    auto page = run.page(number);
    py::list rows;
    std::unordered_map<Id, py::object> instances;
    for (Id row = 0; row < page.rows(); ++row) {
        auto kind = Kind(page[Column::kind][row]);
        if (kind != Kind::service && !(domains && (kind == Kind::phase || kind == Kind::interval)))
            continue;
        auto detail = page.detail(row);
        if (kind == Kind::phase && detail.get("name").text() != "body") continue;
        if (kind == Kind::interval && detail.get("phase").text() != "body") continue;
        auto [pos, fresh] = instances.try_emplace(page[Column::instance][row]);
        if (fresh) pos->second = read_value(run.owner(page, row));
        const auto& instance = pos->second;
        if (kind == Kind::service) {
            rows.append(py::make_tuple(instance, read_value(detail.get("profile")), read_value(detail.get("state"))));
        } else if (kind == Kind::phase) {
            rows.append(py::make_tuple(instance, py::none(), py::none()));
        } else {
            auto part = detail.get("part");
            auto span = py::make_tuple(read_value(part.get("start_ns")), read_value(part.get("end_ns")));
            rows.append(py::make_tuple(instance, py::none(), span));
        }
    }
    return rows;
}

}  // namespace

void bind_report(py::module_& module) {
    module.def("report_last_rows", &last_rows, py::call_guard<py::gil_scoped_release>());
    module.def("report_stages", &stages);
    module.def("report_precision", &precision);
    module.def("report_bindings", &bindings);
    module.def("report_starts", &starts);
    module.def("report_services", &services);
    module.def("report_domains", [](const columns::BaseRows& base) {
        for (Id i = 0; i < base.size(); ++i) {
            auto domain = base.field(i, "attrs").get("runtime").get("domain");
            if (domain && domain.tag() != Tag::null) return true;
        }
        return false;
    }, py::call_guard<py::gil_scoped_release>());
}
}  // namespace costmodel
