#include "search/search.hpp"

namespace costmodel::search {

TimeNs Prices::estimate(const HardwareIndex& hardware, const RankRequirements& q,
                        const vector<string>& ids, bool cache, Prediction& report) {
    auto unit = [&](const string& op, const Big& amount, const Exact& rate) -> TimeNs {
        flow::Key key;
        if (cache) {
            key.add(op); // Empty only for HBM.
            key.add(amount.str());
            key.add(rate.str());
        }
        return *rates.get(key.take(), cache, report, "search_price", [&] {
            return std::make_shared<const TimeNs>(Exact(amount) / rate);
        });
    };
    vector<TimeNs> time(ids.size());
    std::map<string_view, TimeNs> busy;
    for (size_t r = 0; r < ids.size(); ++r) {
        const auto& card = hardware.model->devices[hardware.by_id.at(ids[r])];
        const auto& x = q.ranks[r];
        time[r] = unit({}, x.hbm, card.hbm_bytes_per_ns);
        for (const auto& [op, amount] : x.compute)
            if (amount > 0) time[r] += unit(op, amount, card.ops_per_ns.at(op));
    }
    for (auto& m : q.messages) {
        auto& src = ids[m.source];
        auto& dst = ids[m.destination];
        flow::Key key;
        if (cache) {
            key.add(src);
            key.add(dst);
            key.add(m.bytes);
        }
        auto quote = routes.get(key.take(), cache, report, "search_route", [&] {
            auto* edge = route(hardware, src, dst, m.bytes);
            CM_CHECK(edge, "unreachable placed message at phase ", m.phase);
            TimeNs duration = edge->latency_ns + Exact(m.bytes) / edge->bytes_per_ns;
            return std::make_shared<const Quote>(edge, std::move(duration));
        });
        time[m.source] += quote->duration;
        busy[quote->edge->resource_id] += quote->duration;
    }
    TimeNs step = *std::ranges::max_element(time);
    for (auto& [_, duration] : busy) step = std::max(step, duration);
    return step;
}

bool earlier(const ParallelCandidate& a, const ParallelCandidate& b) {
    bool feasible = a.rejection.empty();
    if (feasible != b.rejection.empty()) return feasible;
    if (feasible && *a.estimated_step_ns != *b.estimated_step_ns)
        return *a.estimated_step_ns < *b.estimated_step_ns;
    return a.candidate_id < b.candidate_id;
}

} // namespace costmodel::search
