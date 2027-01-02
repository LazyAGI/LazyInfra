#pragma once

#include "common/budget.hpp"
#include "simulation/evaluation.hpp"

namespace costmodel {

struct ExactEvaluator final : Evaluator {
    Ranking rank(const Workload& workload, std::span<const Result> results) const override;
};

// Direct callers need a budget. Inside predict, keep using the request's ticket and account.
namespace scoring {
struct LocalBudget {
    std::optional<BudgetScope> local;

    LocalBudget() {
        if (!BudgetScope::current()) local.emplace();
    }
};
} // namespace scoring

} // namespace costmodel
