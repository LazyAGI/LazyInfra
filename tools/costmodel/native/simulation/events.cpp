#include "simulation/execution.hpp"

namespace costmodel::simulation {
namespace {

// Keep short failure prefixes lazy. Cap the last geometric growth so that a
// large, almost-full proof never allocates space for a second step.
template<class T> void cap_growth(std::vector<T>& rows, Index bound) {
    if (rows.size() != rows.capacity() || rows.size() <= bound / 2) return;
    CM_CHECK(rows.size() < bound, "more events than plan permits");
    rows.reserve(bound);
}

std::string fraction(const TimeNs& time) {
    return numerator(time).str() + "/" + denominator(time).str();
}

constexpr const char* names[] = {
    "ready", "arrive", "meet", "wait_slot", "start", "launch_end", "done",
    "slot_take", "slot_free", "allocate", "free", "workspace_take", "workspace_free",
    "join", "leave", "rate"
};

std::string_view mismatch(const TimelineEvent& event, const TimelineEvent& observed) {
    if (event.at_ns != observed.at_ns) return "at_ns";
    if (event.rank != observed.rank) return "rank";
    if (event.phase != observed.phase) return "phase";
    if (event.kind != observed.kind) return "kind";
    if (event.resource != observed.resource) return "resource";
    if (event.allocation != observed.allocation) return "allocation";
    if (event.amount != observed.amount) return "amount";
    return {};
}

}  // namespace

std::string oom(const TimeNs& time, Index rank, Index group, Bytes live, const Big& add, Bytes capacity) {
    return "oom " + fraction(time) + " " + std::to_string(rank) + " " + std::to_string(group) +
           " " + std::to_string(live) + " " + add.str() + " " + std::to_string(capacity);
}

std::string blocked(const TimeNs& time, Index phase) {
    return "blocked " + fraction(time) + " " + std::to_string(phase);
}

void Sink::emit(const TimeNs& time, Index rank, Action action, const Exact& amount) {
    if (receipt) {
        if (receipt->clocks.empty() || receipt->clocks.back().second != time)
            receipt->clocks.emplace_back(receipt->actions.size(), time);
        cap_growth(receipt->actions, bound);
        receipt->actions.push_back(action);
    }
    const auto [kind, p, item] = action;
    CM_CHECK(static_cast<size_t>(kind) < std::size(names), "unknown simulation event");
    TimelineEvent event{time, rank, p, names[static_cast<size_t>(kind)], {}, {}, amount};
    if (kind == Event::allocate || kind == Event::free) event.allocation = item;
    if (kind == Event::slot_take || kind == Event::slot_free || kind == Event::join ||
        kind == Event::leave || kind == Event::rate) event.resource = item;
    if (output) {
        cap_growth(*output, bound);
        output->push_back(std::move(event));
        return;
    }
    if (!difference) {
        auto field = cursor == actual.size() ? std::string_view("missing") : mismatch(event, actual[cursor]);
        if (!field.empty()) difference.emplace(cursor, field);
    }
    ++cursor;
}

void Sink::check(Status status) const {
    if (status == Status::incomplete) {
        CM_CHECK(actual.empty(), "incomplete timeline must be empty");
        return;
    }
    CM_CHECK(!difference, "event ", difference->first, " differs at ", difference->second);
    CM_CHECK(cursor == actual.size(), "extra event ", cursor);
}

}  // namespace costmodel::simulation
