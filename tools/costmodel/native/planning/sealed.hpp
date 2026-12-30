#pragma once

#include "planning/identity.hpp"
#include "planning/annotations.hpp"

namespace costmodel::columns {

// Packed columns retain service IDs, not per-row copies of service constants.
// Signed group and tail values use their original unsigned wire bit patterns.
class BaseRows {
    Dense peer_, profile_, persistent_, layer_, wave_, block_, node_;
    Dense allowed_, group_, sizes_, durations_, demands_, released_, high_masks_;

public:
    Graph graph;
    Dense rank;
    std::unique_ptr<const Identities> identities;
    Budget budget;

    std::shared_ptr<const Annotations> details;

    BaseRows(Budget& b, const Fields& data, std::shared_ptr<const Annotations> extra = {})
        : peer_(b, data.at("peer"), 2), profile_(b, data.at("profile"), 2),
          persistent_(b, data.at("persistent")), layer_(b, data.at("layer")),
          wave_(b, data.at("wave")), block_(b, data.at("block")), node_(b, data.at("node"), 2),
          allowed_(b, optional(data, "allowed")), group_(b, optional(data, "group")),
          sizes_(b, data.at("profile_size")), durations_(b, data.at("profile_duration")),
          demands_(b, data.at("profile_demand")),
          released_(b, optional(data, "released")), high_masks_(b, optional(data, "high_masks")),
          graph(b, data.at("offset"), data.at("parents"), data.at("reads"),
                optional(data, "sort_key"), data.contains("ordered_ports"),
                optional(data, "logical_row"), optional(data, "logical_ids")),
          rank(b, data.at("rank"), 2), identities(Identities::seal(b, data, graph)),
          details(std::move(extra)) {
        for (auto col : {&rank, &peer_, &profile_, &persistent_, &layer_, &wave_, &block_, &node_})
            require(col->size() == size(), "base size");
        for (auto col : {&allowed_, &group_, &released_})
            require(!col->size() || col->size() == size(), "constraint size");
        require(durations_.size() == sizes_.size() && demands_.size() == sizes_.size() &&
                (!size() || profile_.view().maximum() < sizes_.size()), "profile coverage");
        require(persistent_.view().maximum() <= 1, "persistent flag");
        require(!high_masks_.size() || (size() && high_masks_.size()%size() == 0), "mask segments");
        if (details) {
            require(details->services.size() == sizes_.size(), "service coverage");
            require(!details->instructions.size() || details->instructions.size() == size(),
                    "instruction coverage");
            if (details->instructions.size()) {
                // Named execution uses these keys as an inverse permutation.
                require(graph.keys().size() == size(), "instruction order");
                Dense seen(b, size(), 1);
                for (Id i = 0; i < size(); ++i) {
                    Id pos = graph.keys()[i];
                    require(pos < size() && !seen[pos], "instruction order");
                    seen.set(pos, 1);
                }
            }
        }
        b.check("base.seal");
        budget = b;
    }

    Id size() const { return graph.size(); }
    std::optional<Id> wave(Id i) const {
        if (identities && !identities->has_wave(i)) return std::nullopt;
        return wave_[i];
    }
    Slice reads(Id i) const {
        auto result = graph.parents(i);
        result.last = result.first + graph.reads()[i];
        return result;
    }
    Id layer(Id i) const { return layer_[i]; }
    Id block(Id i) const { return block_[i]; }
    Id profiles() const { return sizes_.size(); }
    Value root(std::string_view name) const { return details ? details->root(name) : Value{}; }
    Value service(Id i) const {
        Id index = profile(i);
        return details ? details->service(index) : Value{};
    }
    Value field(Id i, std::string_view name) const {
        if (details && details->instructions.size()) return details->instruction(i).get(name);
        return service(i).get(name);
    }
    bool persistent(Id i) const { return persistent_[i]; }
    Id profile(Id i) const { return profile_[i]; }
    Id peer(Id i) const { return peer_[i]; }
    Id slots(Id i) const { return sizes_[profile(i)]; }
    Id duration(Id i) const { return durations_[profile(i)]; }
    Id demand(Id i) const { return demands_[profile(i)]; }
    Id released(Id i) const {
        if (released_.size()) return released_[i];
        Id bytes = slots(i);
        auto sources = graph.parents(i);
        for (Id j = 0; j < graph.reads()[i]; ++j) bytes = add(bytes, slots(sources[j]));
        return bytes;
    }
    Id allowed(Id i) const { return allowed_.size() ? allowed_[i] : 0; }
    Id group(Id i) const { return group_.size() ? group_[i] : UINT32_MAX; }
    template<class F> void layout(F visit) const {
        visit("rank", rank);
        visit("peer", peer_);
        visit("profile", profile_);
        visit("persistent", persistent_);
        visit("layer", layer_);
        visit("wave", wave_);
        visit("block", block_);
        visit("node", node_);
        graph.layout(visit);
        visit("allowed", allowed_);
        if (high_masks_.size()) visit("high_masks", high_masks_);
        if (released_.size()) visit("released", released_);
        if (details) details->layout(visit);
        visit("group", group_);
        visit("profile_size", sizes_);
        visit("profile_duration", durations_);
        visit("profile_demand", demands_);
        if (identities) identities->layout(visit);
    }
};

class BoundRows {
    Value default_issue_;
    Dense offsets_, hosts_, issuers_, submit_, levels_, owners_, level_starts_;

    void check_row(Id i) const {
        if (i >= size()) throw std::out_of_range("bound row");
    }

public:
    std::shared_ptr<const BaseRows> base;
    Plan plan;
    SyncIndex sync;
    Budget budget;

    std::shared_ptr<const Annotations> details;

    BoundRows(Budget& b, const Fields& data, std::shared_ptr<const BaseRows> owner, bool positions,
              std::shared_ptr<const Annotations> extra = {})
        : offsets_(b, optional(data, "host_offset")), hosts_(b, optional(data, "host_parent")),
          issuers_(b, optional(data, "issuer")), submit_(b, optional(data, "submit")),
          levels_(b, optional(data, "priority")), owners_(b, optional(data, "rank_owner")),
          level_starts_(b, optional(data, "level_start")), base(std::move(owner)),
          plan(b, base->graph, data.at("order"), data.at("lane"), data.at("tail"), {},
               optional(data, "recorded"), optional(data, "wait"), optional(data, "thread"),
               optional(data, "gate_offset"), optional(data, "gate_parent"), &base->rank),
          sync(b, plan, positions), budget(b), details(std::move(extra)) {
        for (auto col : {&issuers_, &submit_})
            require(!col->size() || col->size() == size(), "bound coverage");
        if (level_starts_.size()) {
            require(level_starts_.size() == plan.ranks()+1 && level_starts_[0] == 0 &&
                    level_starts_[plan.ranks()] == levels_.size(), "priority offsets");
            for (Id i = 0; i < plan.ranks(); ++i)
                require(level_starts_[i] <= level_starts_[i+1], "priority order");
            for (Id i = 0; i < size(); ++i) {
                Id rank = plan.rank(i);
                require(stream(i) < level_starts_[rank+1]-level_starts_[rank], "priority coverage");
            }
        } else require(!levels_.size(), "missing priority offsets");
        require(!owners_.size() || owners_.size() == plan.ranks(), "rank owners");
        if (issuers_.size() || owners_.size()) {
            require(!issuers_.size() || !owners_.size(), "ambiguous issuer");
            auto names = allocate<Id>(b, plan.queues(), "issuer.order");
            Id used = 0;
            for (Id t = 0; t < plan.queues(); ++t) {
                auto queue = plan.queue(t);
                if (!queue.size()) continue;
                Id owner = issuer(queue[0]);
                for (Id i : queue) require(issuer(i) == owner, "mixed queue issuers");
                names[used++] = owner;
            }
            names.resize(used);
            std::ranges::sort(names);
            require(std::adjacent_find(names.begin(), names.end()) == names.end(), "split issuer");
        }
        if (offsets_.size()) {
            require(offsets_.size() == size()+1 && offsets_[0] == 0 &&
                    offsets_[size()] == hosts_.size(), "host offsets");
            for (Id i = 0; i < size(); ++i) {
                require(offsets_[i] <= offsets_[i+1] && offsets_[i+1] <= hosts_.size(), "host order");
                for (Id parent : host(i)) require(parent < size() && parent != i, "host parent");
            }
        } else require(!hosts_.size(), "missing host offsets");
        if (!submit_.size()) default_issue_ = root("hardware").get("device").get("host_issue_ns");
        b.check("bind.extensions");
    }
    Slice host(Id i) const {
        check_row(i);
        return offsets_.size() ? Slice{&hosts_, offsets_[i], offsets_[i+1]} : Slice{};
    }
    Value root(std::string_view name) const {
        auto v = details ? details->root(name) : Value{};
        return v ? v : base->root(name);
    }
    Id issuer(Id i) const {
        if (issuers_.size()) return issuers_[i];
        return owners_.size() ? owners_[plan.rank(i)] : plan.rank(i);
    }
    Id stream(Id i) const { return plan.lane(i); }
    int64_t priority(Id i) const {
        check_row(i);
        if (!levels_.size()) return 0;
        return std::bit_cast<int64_t>(levels_[level_starts_[plan.rank(i)] + stream(i)]);
    }
    Id submit(Id i) const {
        check_row(i);
        if (submit_.size()) return submit_[i];
        return default_issue_ ? default_issue_.number() : 0;
    }
    Value wait_device(Id i) const { return base->field(i, "attrs").get("schedule").get("wait_device"); }

    BoundRows(BoundRows&&) = delete;
    Id size() const { return plan.size(); }
    template<class F> void layout(F visit) const {
        plan.layout(visit);
        if (auto graph = plan.gates()) {
            graph->layout([&](auto name, const Dense& col) {
                visit(std::string("gate_") + name, col);
            });
        }
        sync.layout(visit);
        if (offsets_.size()) {
            visit("host_offset", offsets_);
            visit("host_parent", hosts_);
        }
        if (issuers_.size()) visit("issuer", issuers_);
        if (owners_.size()) visit("rank_owner", owners_);
        if (submit_.size()) visit("submit", submit_);
        if (levels_.size()) visit("priority", levels_);
        if (level_starts_.size()) visit("level_start", level_starts_);
        if (details) details->layout(visit);
    }
};

// Capacity planning and the runtime use the same widths. A cause/slot column
// stores ordinal + 1. Publication is separate from a zero completion time.
struct ExecutionRows {
    Dense finish, cause, active, remaining, published;
    ExecutionRows(Budget& b, Id n, Id max_releases)
        : finish(b, n, NO_ID), cause(b, n, n, 4), active(b, n, n, 4),
          remaining(b, n, max_releases), published(b, add(n, 63)/64, NO_ID) {
        b.check("execution.initialize");
    }
    template<class F> void layout(F visit) const {
        visit("finish_ns", finish);
        visit("cause", cause);
        visit("active_slot", active);
        visit("remaining", remaining);
        visit("published", published);
    }
};

}  // namespace costmodel::columns
