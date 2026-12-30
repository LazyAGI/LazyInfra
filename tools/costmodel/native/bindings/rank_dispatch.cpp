#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "planning/repeat_schedule.hpp"

namespace costmodel {
namespace py = pybind11;
namespace planning::periodic {

namespace {

void load(Scheduler& scheduler, const py::dict& input, const py::list& descriptors,
          const std::vector<Id>& prices, const std::vector<bool>& persistent) {
    const auto copies = input["repeat"].cast<RowId>();
    auto raw = input["rows"].cast<py::list>();
    check(descriptors.size() == raw.size(), "missing scheduling descriptors");
    for (RowId i = 0; i < descriptors.size(); ++i) {
        auto spec = descriptors[i].cast<py::tuple>();
        auto item = raw[i].cast<py::tuple>();
        check(spec.size() == 10 && item.size() == 5, "invalid scheduling descriptor");
        auto& row = scheduler.rows[i];
        row.rank = item[0].cast<RowId>();
        row.peer = spec[0].cast<RowId>();
        row.call = spec[1].cast<Id>();
        row.duration = spec[2].cast<Id>();
        row.released = spec[3].cast<Id>();
        row.eager = spec[4].cast<bool>();
        row.gradient = spec[5].cast<bool>();
        row.collective = spec[6].cast<bool>();
        row.choices = spec[7].cast<List>();
        row.parents = spec[8].cast<List>();
        for (auto p : spec[9]) row.parents.push_back(p.cast<RowId>());
        row.global = item[4].cast<List>();
    }
    if (input.contains("profile_rows")) {
        for (auto entry : input["profile_rows"]) {
            auto [index, ids] = entry.cast<std::pair<RowId, List>>();
            auto& row = scheduler.rows.at(index);
            check(ids.size() == copies && row.durations.empty(), "invalid duration variants");
            for (auto id : ids) row.durations.push_back(prices.at(id));
        }
    }
    for (auto entry : input["groups"]) {
        auto [period, members] = entry.cast<std::pair<RowId, List>>();
        scheduler.joint(period, members);
    }
    check(persistent.size() == py::len(input["storage"]), "missing persistent descriptors");
    scheduler.buffers.reserve(persistent.size());
    for (auto entry : input["storage"]) {
        auto spec = entry.cast<py::tuple>();
        auto& buf = scheduler.buffers.emplace_back();
        check(spec.size() == 4, "invalid scheduling buffer");
        buf.rank = spec[0].cast<RowId>();
        buf.size = spec[1].cast<Id>();
        buf.acquire = spec[2].is_none() ? missing : spec[2].cast<RowId>();
        buf.release = spec[3].cast<List>();
        buf.persistent = persistent[scheduler.buffers.size() - 1];
    }
    if (input.contains("storage_bytes")) {
        for (auto entry : input["storage_bytes"]) {
            auto [index, sizes] = entry.cast<std::pair<RowId, std::vector<Id>>>();
            auto& buf = scheduler.buffers.at(index);
            check(sizes.size() == copies && buf.sizes.empty(), "invalid storage variants");
            buf.sizes = std::move(sizes);
        }
    }
}

// Preserve the existing replay format. Only a changed stream predecessor
// needs a new dependency list. Global fences stay separate from local edges.
py::list export_dispatch(const Scheduler& scheduler, const py::dict& input, const py::list& descriptors) {
    auto raw = input["rows"].cast<py::list>();
    RowId count = raw.size();
    RowId copies = input["repeat"].cast<RowId>();
    RowId width = input["width"].cast<RowId>();
    std::vector<List> original(count), device_parents(count), orders(copies);
    std::vector<py::int_> indices;
    indices.reserve(count);
    for (RowId i = 0; i < count; ++i) {
        indices.emplace_back(i);
        device_parents[i] = descriptors[i].cast<py::tuple>()[8].cast<List>();
        original[i] = raw[i].cast<py::tuple>()[3].cast<List>();
        std::sort(original[i].begin(), original[i].end());
    }
    for (auto& order : orders) order.reserve(count);
    for (auto i : scheduler.order) orders[i / count].push_back(i % count);
    py::list dispatch;
    List tails(product(width, 256)), edges;
    for (RowId copy = 0; copy < copies; ++copy) {
        std::fill(tails.begin(), tails.end(), missing);
        py::list order(count), lanes(count), changes;
        RowId position = 0;
        for (auto i : orders[copy]) {
            auto& row = scheduler.rows[i];
            auto lane = scheduler.lanes[copy * count + i];
            order[position++] = indices[i];
            lanes[i] = py::int_(lane);
            auto& tail = tails[Id(row.rank) * 256 + lane];
            edges = device_parents[i];
            if (tail != missing && std::find(row.global.begin(), row.global.end(), tail) == row.global.end())
                edges.push_back(tail);
            tail = i;
            std::sort(edges.begin(), edges.end());
            edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
            if (edges != original[i]) changes.append(py::make_tuple(i, edges));
        }
        dispatch.append(py::make_tuple(order, lanes, changes));
    }
    return dispatch;
}

}  // namespace

py::list project(const py::dict& input, const py::list& descriptors, const std::vector<Id>& prices,
                 const std::vector<bool>& persistent, Id capacity, const std::vector<Id>& totals) {
    const auto copies = input["repeat"].cast<RowId>();
    const auto width = input["width"].cast<RowId>();
    const auto count = py::len(input["rows"]);
    const auto size = product(count, copies);
    check(copies && width && width <= count && size < missing && product(width, copies) < missing
          && persistent.size() < missing, "invalid repeated geometry");
    columns::Budget budget;
    budget.limit = input["limit"].cast<Id>();
    budget.check("repeat.schedule", add(product(size, 112), product(product(copies, persistent.size()), 4)));
    Scheduler scheduler(width, copies, count, capacity, totals);
    load(scheduler, input, descriptors, prices, persistent);
    {
        py::gil_scoped_release release;
        scheduler.run();
    }
    return export_dispatch(scheduler, input, descriptors);
}

}  // namespace planning::periodic

void bind_rank_dispatch(py::module_& module) {
    module.def("rank_dispatch", &planning::periodic::project);
}
}  // namespace costmodel
