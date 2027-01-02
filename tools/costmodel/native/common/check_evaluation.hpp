#pragma once

#include <unordered_map>
#include <unordered_set>

#include "common/identity.hpp"

namespace costmodel {

inline void check_evaluation(const std::vector<Outcome>& expected, Index tokens_per_step,
                             const Prediction& result) {
    const auto& rank = result.ranking;
    CM_CHECK(result.outcomes == expected, "evaluator changed ordered outcomes");
    std::unordered_map<Result, Index> pending;
    size_t rejected = 0;
    for (const auto& row : expected) {
        if (!row.result) continue;
        CM_CHECK(original(result.outcomes.at(row.order).result, row.result), "evaluator changed result");
        if (row.result->status == Status::feasible) {
            CM_CHECK(pending.emplace(row.result, row.order).second, "duplicate result");
        } else {
            CM_CHECK(rejected < rank.rejected.size() && original(rank.rejected[rejected], row.result),
                     "invalid rejected result");
            ++rejected;
        }
    }
    CM_CHECK(rejected == rank.rejected.size(), "extra rejected results");
    std::unordered_set<std::string> seen;
    std::optional<std::pair<Exact, Index>> last;
    for (const auto& entry : rank.feasible) {
        auto it = pending.find(entry.result);
        CM_CHECK(it != pending.end() && original(entry.result, it->first), "invalid feasible result");
        const auto& row = expected.at(it->second);
        pending.erase(it);
        Exact score = Exact(tokens_per_step) * 1000000000 / *row.result->step_ns;
        CM_CHECK(entry.tokens_per_second == score, "incorrect throughput for ", row.candidate_id);
        CM_CHECK(!last || last->first > score || (last->first == score && last->second < row.order),
                 "invalid ranking order");
        last.emplace(score, row.order);
        if (seen.insert(row.candidate_id).second) {
            auto winner = rank.best_by_candidate.find(row.candidate_id);
            CM_CHECK(winner != rank.best_by_candidate.end() && original(winner->second.result, row.result) &&
                         winner->second.tokens_per_second == score, "invalid best result for ", row.candidate_id);
        }
    }
    CM_CHECK(pending.empty() && seen.size() == rank.best_by_candidate.size(), "invalid ranking coverage");
}

} // namespace costmodel
