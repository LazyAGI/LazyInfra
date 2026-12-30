#pragma once

#include <optional>

#include "common/relations.hpp"

namespace costmodel::records {

using columns::Budget;
using columns::Dense;
using columns::Id;
using columns::add;
using columns::require;

// The first eleven codes match JournalSummary's <QIB> protocol. A detail
// reference is local to its kind and page, including for repeated values.
enum class Kind : uint8_t {
    registration, submit, submitted, ready, start, phase, finish, publish, blocked,
    transfer, receive, memory, update, grouping, post, wake, bind, service, reserve,
    fallback, allocate, unretain, lease, release_lease, residency, pause, saved,
    restore, resumed, estimate, stale, interval, timer, trim, boundary, stall,
    scalar, state_commit, failure, cancel, rollback, count
};

constexpr std::string_view names[] = {
    "register", "submit", "submitted", "ready", "start", "phase", "finish", "publish",
    "blocked", "transfer", "receive", "memory", "update", "grouping", "post", "wake",
    "bind", "service", "reserve", "fallback", "allocate", "unretain", "lease",
    "release_lease", "residency", "pause", "saved", "restore", "resumed", "estimate",
    "stale", "interval", "timer", "trim", "boundary", "stall", "scalar", "state_commit",
    "failure", "cancel", "rollback"
};
static_assert(std::size(names) == Id(Kind::count));

constexpr bool global(Kind kind) {
    switch (kind) {
        case Kind::memory: case Kind::update: case Kind::grouping: case Kind::stale:
        case Kind::timer: case Kind::trim: case Kind::boundary: case Kind::stall:
        case Kind::failure: case Kind::rollback: return true;
        default: return false;
    }
}

struct Payload { Kind kind; Id row; };
struct Fact {
    Id time_ns, ordinal;
    std::optional<Id> instance;
    Payload detail;
};

// Immutable header columns. The owner of the payload tables uses the same
// page number and per-kind indices. The final page stores its actual length.
class FactPage {
protected:
    Dense time_, kind_, instance_, payload_;

public:
    static constexpr Id capacity = 256;

    FactPage(Budget& budget, Id begin, Id instances, std::span<const Fact> rows) {
        require(begin % capacity == 0 && !rows.empty() && rows.size() <= capacity,
                "event page range");
        add(begin, rows.size());
        time_ = Dense(budget, rows.size(), columns::NO_ID);
        kind_ = Dense(budget, rows.size(), Id(Kind::count)-1);
        instance_ = Dense(budget, rows.size(), instances);
        payload_ = Dense(budget, rows.size(), rows.size()-1);
        std::array<Id, std::size(names)> next{};
        for (Id i = 0; i < rows.size(); ++i) {
            auto& event = rows[i];
            Id code = Id(event.detail.kind);
            require(code < next.size(), "event kind");
            require(event.ordinal == begin+i, "event ordinal");
            require(!i || event.time_ns >= rows[i-1].time_ns, "event time");
            require(global(event.detail.kind) ? !event.instance :
                    event.instance && *event.instance < instances, "event instance");
            require(event.detail.row == next[code]++, "event payload");
            time_.set(i, event.time_ns);
            kind_.set(i, code);
            instance_.set(i, event.instance ? *event.instance+1 : 0);
            payload_.set(i, event.detail.row);
        }
    }

    template<class F> void layout(F visit) const {
        visit("time_ns", time_);
        visit("kind", kind_);
        visit("instance", instance_);
        visit("payload", payload_);
    }
};

}  // namespace costmodel::records
