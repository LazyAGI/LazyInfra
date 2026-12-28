#pragma once

#include "planning/sealed.hpp"
#include "bindings/value_io.hpp"

namespace costmodel::sim {

// Only lookup and binding inputs cross into Python. Physical ports, storage
// and the complete diagnostic fields stay in their sealed columns.
inline py::tuple service_input(const columns::BaseRows& rows, columns::Id row) {
    columns::require(row < rows.size(), "service row");
    auto attrs = rows.field(row, "attrs");
    py::dict selected;
    for (auto name : {"estimate_ns", "runtime", "expr", "implementation", "migration",
                      "skipped", "traits", "random_key", "route_key", "suppress", "index",
                      "protocol", "activity", "group", "serial", "message"})
        if (auto value = attrs.get(name)) selected[name] = read_value(value);
    return py::make_tuple(read_value(rows.field(row, "id")), read_value(rows.field(row, "wave")),
                          read_value(rows.field(row, "kind")), read_value(rows.field(row, "stages")),
                          read_value(rows.field(row, "cost").get("expression")), selected);
}

}  // namespace costmodel::sim
