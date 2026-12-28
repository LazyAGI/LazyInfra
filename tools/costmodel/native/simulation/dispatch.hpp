#pragma once

#include <map>
#include <set>

#include "simulation/dependencies.hpp"

namespace costmodel::sim {

// sort_key ordinals preserve the full externally visible ordering. For the
// common singleton case no auxiliary allocation or span lifetime is required.
struct RequestOrder {
    Id key, queued, rank, member;
    int64_t priority = 0;
    bool prefetch = false;
    Id phase = 0, thread = 0, ordinal = 0;
    std::span<const Id> sorted_members{};

    bool operator<(const RequestOrder& other) const {
        if (prefetch != other.prefetch) return !prefetch;
        if (priority != other.priority) return priority > other.priority;
        if (queued != other.queued) return queued < other.queued;
        if (rank != other.rank) return rank < other.rank;
        if (member != other.member) return member < other.member;
        if (!sorted_members.empty() || !other.sorted_members.empty()) {
            auto members = sorted_members.empty() ? std::span(&member, 1) : sorted_members;
            auto peers = other.sorted_members.empty() ? std::span(&other.member, 1)
                                                       : other.sorted_members;
            auto order = std::lexicographical_compare_three_way(
                members.begin(), members.end(), peers.begin(), peers.end());
            if (order != 0) return order < 0;
        }
        return std::tie(phase, thread, ordinal, key) <
               std::tie(other.phase, other.thread, other.ordinal, other.key);
    }
};

using Jobs = std::set<Id>;
// A flexible queue's reachable closure, including the cross-frame tail as a
// dependency and previous unsubmitted lane heads as host parents. The holder
// set includes the proposed job. No real cursor or resource is modified.
struct Job {
    Id slot, group;
    Jobs host, gates, dependencies;
};

struct Feasibility {
    std::map<Id, Job> jobs;
    std::map<Id, Id> limits;
    Id states = 0, visits = 0;

    bool can_release(Budget& budget, const Jobs& held) {
        budget.check("dispatch.search", columns::product(jobs.size(), 256));
        struct Joint { Jobs members, parents; };
        struct Choice { const Jobs* group; Jobs required; };
        using State = std::pair<Jobs, Jobs>;
        std::map<Id, Joint> groups;
        for (const auto& [row, job] : jobs) {
            auto& group = groups[job.group];
            group.members.insert(row);
            group.parents.insert(job.dependencies.begin(), job.dependencies.end());
        }
        std::vector<State> stack;
        std::set<State> seen;
        stack.emplace_back(Jobs{}, held);
        while (!stack.empty()) {
            budget.check("dispatch.search", columns::product(jobs.size(), 256));
            auto [done, active] = std::move(stack.back());
            stack.pop_back();
            if (!seen.emplace(done, active).second) continue;
            ++states;
            auto settled = [&](Id row) { return done.contains(row); };
            std::vector<Choice> choices;
            for (;;) {
                if (done.size() == jobs.size()) return true;
                std::map<Id, Id> occupied;
                for (Id row : active) ++occupied[jobs.at(row).slot];
                Jobs immediate;
                choices.clear();
                for (const auto& [key, group] : groups) {
                    ++visits;
                    if (done.contains(*group.members.begin()) ||
                        !std::ranges::all_of(group.parents, settled)) continue;
                    Jobs required;
                    std::vector<Id> pending(group.members.begin(), group.members.end());
                    while (!pending.empty()) {
                        Id row = pending.back();
                        pending.pop_back();
                        if (settled(row) || active.contains(row) || !required.insert(row).second)
                            continue;
                        const auto& host = jobs.at(row).host;
                        pending.insert(pending.end(), host.begin(), host.end());
                    }
                    std::map<Id, Id> demand;
                    bool fits = true, local = true;
                    for (Id row : required) {
                        const auto& job = jobs.at(row);
                        Id capacity = limits.contains(job.slot) ? limits.at(job.slot) : 1;
                        if (!std::ranges::all_of(job.gates, settled) ||
                            ++demand[job.slot] + occupied[job.slot] > capacity) {
                            fits = false;
                            break;
                        }
                        local &= group.members.contains(row);
                    }
                    if (!fits) continue;
                    if (local) immediate.insert(group.members.begin(), group.members.end());
                    else choices.push_back({&group.members, std::move(required)});
                }
                if (immediate.empty()) break;
                for (Id row : immediate) {
                    active.erase(row);
                    done.insert(row);
                }
            }
            for (const auto& [members, required] : choices) {
                auto& [finished, occupied] = stack.emplace_back(done, active);
                occupied.insert(required.begin(), required.end());
                for (Id row : *members) {
                    finished.insert(row);
                    occupied.erase(row);
                }
            }
        }
        return false;
    }
};

}  // namespace costmodel::sim
