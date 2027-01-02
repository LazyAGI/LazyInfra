#pragma once

#include "common/budget.hpp"
#include "common/check.hpp"
#include "common/value_identity.hpp"
#include "hardware/model.hpp"

#include <memory>
#include <optional>
#include <string_view>

namespace costmodel {

using Hardware = std::shared_ptr<const HardwareModel>;

struct HardwareIndex {
    Hardware model;
    std::map<std::string, size_t> by_id;
    std::map<std::pair<std::string, std::string>, std::vector<size_t>> links;
    std::map<std::string, Exact> bandwidth;
};

// Names are length-delimited, while exception text crosses a NUL-terminated
// boundary. Escape only for diagnostics, preserving the indexing keys.
inline std::string hardware_name(std::string_view name) {
    constexpr char digits[] = "0123456789abcdef";
    std::string text;
    for (unsigned char c : name) {
        if (c < 32 || c == 127) {
            text += "\\x";
            text += digits[c >> 4];
            text += digits[c & 15];
        } else {
            if (c == '\\') text += '\\';
            text += char(c);
        }
    }
    return text;
}

inline HardwareIndex inspect(const HardwareModel& model, bool for_plan) {
    std::optional<BudgetScope> local;
    if (!BudgetScope::current()) local.emplace();
    CM_CHECK(!model.devices.empty(), "missing devices");
    CM_CHECK(!for_plan || !model.mock, "mock hardware in real prediction");
    HardwareIndex index;
    for (size_t i = 0; i < model.devices.size(); ++i) {
        const auto& d = model.devices[i];
        CM_CHECK(!d.device_id.empty() && index.by_id.emplace(d.device_id, i).second,
                 "devices[", i, "] empty or duplicate device_id ", hardware_name(d.device_id));
        CM_CHECK(d.sm_count, "devices[", i, "] sm_count must be positive");
        CM_CHECK(d.hbm_bytes_per_ns > 0, "devices[", i, "] hbm_bytes_per_ns must be positive");
        for (const auto& [op, rate] : d.ops_per_ns)
            CM_CHECK(!op.empty() && rate > 0, "devices[", i, "] invalid ops_per_ns ", hardware_name(op));
    }
    for (size_t j = 0; j < model.links.size(); ++j) {
        const auto& e = model.links[j];
        CM_CHECK(index.by_id.contains(e.source), "links[", j, "] unknown source ", hardware_name(e.source));
        CM_CHECK(index.by_id.contains(e.destination), "links[", j, "] unknown destination ", hardware_name(e.destination));
        CM_CHECK(!e.resource_id.empty(), "links[", j, "] empty resource_id");
        CM_CHECK(e.bytes_per_ns > 0, "links[", j, "] bytes_per_ns must be positive");
        CM_CHECK(e.latency_ns >= 0, "links[", j, "] latency_ns must be nonnegative");
        auto [it, added] = index.bandwidth.try_emplace(e.resource_id, e.bytes_per_ns);
        CM_CHECK(added || it->second == e.bytes_per_ns,
                 "links[", j, "] inconsistent bandwidth for ", hardware_name(e.resource_id));
        if (for_plan) index.links[{e.source, e.destination}].push_back(j);
    }
    return index;
}

inline HardwareIndex index_hardware(Hardware model) {
    CM_CHECK(owned(model), "missing hardware or ownership");
    auto index = inspect(*model, true);
    index.model = std::move(model);
    return index;
}

inline HardwareIndex index_hardware(const HardwareModel& model) {
    auto index = inspect(model, true);
    index.model = Hardware(Hardware{}, &model); // Borrowed only during synchronous screening.
    return index;
}

inline bool same_hardware(const Hardware& a, const Hardware& b) {
    return original(a, b);
}

struct RouteQuote {
    const Link* edge = nullptr;
    TimeNs duration;
};

inline RouteQuote quote_route(const HardwareIndex& index, const std::string& source,
                              const std::string& destination, Bytes bytes) {
    CM_CHECK(bytes > 0, "empty message");
    auto it = index.links.find({source, destination});
    if (it == index.links.end()) return {};
    RouteQuote best;
    for (auto i : it->second) {
        const Link& edge = index.model->links.at(i);
        TimeNs time = edge.latency_ns + Exact(bytes) / edge.bytes_per_ns;
        if (!best.edge || time < best.duration ||
            (time == best.duration && edge.resource_id < best.edge->resource_id)) {
            best.edge = &edge;
            best.duration = std::move(time);
        }
    }
    return best;
}

inline const Link* route(const HardwareIndex& index, const std::string& source,
                         const std::string& destination, Bytes bytes) {
    return quote_route(index, source, destination, bytes).edge;
}

} // namespace costmodel
