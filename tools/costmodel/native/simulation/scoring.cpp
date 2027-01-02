#include "simulation/scoring.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <unordered_set>

#include "common/host_blocks.hpp"
#include "common/identity.hpp"

namespace costmodel {
namespace {

using flow::Json;

void check_json(const Json& root) {
    std::vector<const Json*> pending{&root};
    while (!pending.empty()) {
        const auto& value = *pending.back();
        pending.pop_back();
        CM_CHECK(!value.is_binary() && !value.is_discarded(), "invalid JSON value");
        if (value.is_number_float())
            CM_CHECK(std::isfinite(value.get<double>()), "non-finite JSON number");
        if (value.is_structured())
            for (const auto& child : value) pending.push_back(&child);
    }
}

void check_input_types(const Microbatch& batch) {
    const auto& symbols = batch.symbols;
    CM_CHECK(batch.inputs.is_object() && symbols.is_object(), "expected input and symbol objects");
    check_json(batch.inputs);
    check_json(symbols);
    for (const auto& [name, spec] : batch.inputs.items()) {
        CM_CHECK(spec.is_object() && spec.at("shape").is_array(), "invalid shape at ", name);
        CM_CHECK(!spec.contains("batch") || spec.at("batch").is_boolean(), "invalid batch at ", name);
        CM_CHECK(!spec.contains("dtype") || spec.at("dtype").is_string(), "invalid dtype at ", name);
        for (const auto& dim : spec.at("shape")) {
            const auto& value = dim.is_string() ? symbols.at(dim.get_ref<const std::string&>()) : dim;
            if (value.is_number_unsigned()) {
                const auto n = value.get<Index>();
                CM_CHECK(n > 0 && n <= std::numeric_limits<flow::Int>::max(), "invalid dimension at ", name);
            } else {
                CM_CHECK(value.is_number_integer() && value.get<flow::Int>() > 0,
                         "invalid dimension at ", name);
            }
        }
    }
}

Index validated_tokens(const Workload& workload) {
    try {
        for (const auto& batch : workload.microbatches) check_input_types(batch);
        (void)workload.logical_inputs();
        return workload.tokens_per_step();
    } catch (const Json::exception& e) {
        CM_THROW(flow::Error, "invalid workload: ", e.what());
    } catch (const std::out_of_range& e) {
        CM_THROW(flow::Error, "invalid workload: ", e.what());
    }
}

// Borrowed addresses and views live only for this call. An ID-only graph can arrive
// before a graph that supplies the actual workload.
struct Basis {
    std::optional<std::string_view> id;
    const Workload* full = nullptr;
    std::optional<Index> tokens;
    std::shared_ptr<const Workload> learned;
    std::unordered_set<const Workload*> matched;

    void check(const Result& result) {
        CM_CHECK(owned(result), "missing or unowned result");
        check_observation(*result);
        const auto& graph = *result->plan->graph;
        if (!id) id = graph.workload_id;
        CM_CHECK(*id == graph.workload_id, "foreign workload");
        const auto& workload = graph.workload;
        if (!workload) return;
        CM_CHECK(owned(workload) && workload->workload_id == graph.workload_id, "graph workload mismatch");
        if (!full) {
            tokens = validated_tokens(*workload);
            learned = workload;
            full = workload.get();
        } else if (full != workload.get() && !matched.contains(workload.get())) {
            CM_CHECK(same_workload(*full, *workload), "different workload contents");
            matched.insert(workload.get());
        }
    }
};

Ranking score(std::span<const Result> rows, Index tokens) {
    Ranking ranking;
    std::vector<size_t> done;
    done.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i]->status == Status::feasible)
            done.push_back(i);
        else
            ranking.rejected.push_back(rows[i]);
    }
    if (done.empty()) return ranking;
    // With a positive common numerator, ranking by duration avoids sorting large rates.
    // With zero supervision, input order already breaks every tie.
    if (tokens > 0) {
        std::sort(done.begin(), done.end(), [&](size_t i, size_t j) {
            const auto& x = *rows[i]->step_ns;
            const auto& y = *rows[j]->step_ns;
            return x == y ? i < j : x < y;
        });
    }
    const Exact numerator = Exact(tokens) * 1'000'000'000;
    ranking.feasible.reserve(done.size());
    for (size_t i : done) {
        const auto& result = rows[i];
        ranking.feasible.push_back({result, numerator / *result->step_ns});
        ranking.best_by_candidate.try_emplace(result->plan->graph->candidate_id, ranking.feasible.back());
    }
    return ranking;
}

enum class Kind { rejection, result };

// A by-value argument can bring heap storage allocated before LocalBudget.
// Inline characters already belong to the Outcome. Keep paid heap blocks and
// replace only external ones, including a long buffer holding a short value.
void account_string(std::string& text) {
    auto offset = reinterpret_cast<std::uintptr_t>(text.data()) - reinterpret_cast<std::uintptr_t>(&text);
    if (offset >= sizeof(text) && !host_blocks::tracked(text.data()))
        std::string(text).swap(text);
}

void check_fields(Kind kind, const Outcome& row) {
    if (kind == Kind::result) {
        CM_CHECK(row.stage == "simulate" && !row.candidate_id.empty() && row.strategy_index && row.result,
                 "invalid simulation outcome");
        return;
    }
    CM_CHECK(!row.result && !row.reason.empty(), "invalid rejection");
    if (row.stage != "search")
        CM_CHECK((row.stage == "compile" || row.stage == "schedule") && !row.candidate_id.empty(),
                 "invalid rejection stage or candidate");
    CM_CHECK(row.stage == "schedule" || !row.strategy_index, "unexpected strategy index");
}

} // namespace

Ranking ExactEvaluator::rank(const Workload& workload, std::span<const Result> rows) const {
    scoring::LocalBudget budget;
    Basis basis{workload.workload_id, &workload, validated_tokens(workload)};
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& result = rows[i];
        try {
            basis.check(result);
        } catch (const flow::Error& e) {
            std::string_view candidate = "<unknown>";
            if (owned(result) && owned(result->plan) && owned(result->plan->graph))
                candidate = result->plan->graph->candidate_id;
            CM_THROW(flow::Error, "result ", i, " candidate ", candidate, ": ", e.what());
        }
    }
    return score(rows, *basis.tokens);
}

struct CollectorState {
    PlanEvaluator& collector;

    Basis basis() const {
        if (collector.bound)
            return {collector.bound->workload_id, collector.bound.get(), collector.tokens};
        if (!collector.first_result) return {};
        const auto& row = collector.outcomes.at(*collector.first_result);
        return {row.result->plan->graph->workload_id};
    }

    void accept(Kind kind, std::span<Outcome> batch) const {
        if (batch.empty()) return;
        scoring::LocalBudget budget;
        auto& rows = collector.outcomes;
        auto& orders = collector.orders;
        const auto old = rows.size();
        CM_CHECK(batch.size() <= rows.max_size() - old && batch.size() <= orders.max_size() - orders.size(),
                 "too many outcomes");

        auto next = basis();
        auto first = collector.first_result;
        std::set<Index> delta;
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto& row = batch[i];
            try {
                check_fields(kind, row);
                CM_CHECK(!orders.contains(row.order) && delta.insert(row.order).second, "duplicate outcome order");
                if (kind == Kind::result) {
                    next.check(row.result);
                    CM_CHECK(row.candidate_id == row.result->plan->graph->candidate_id, "candidate mismatch");
                    CM_CHECK(row.reason == row.result->diagnostic, "diagnostic mismatch");
                    if (!next.full && !first) first = old + i;
                }
            } catch (const flow::Error& e) {
                CM_THROW(flow::Error, "outcome ", i, " order ", row.order,
                         " candidate ", row.candidate_id, ": ", e.what());
            }
        }
        for (auto& row : batch) {
            account_string(row.candidate_id);
            account_string(row.stage);
            account_string(row.reason);
        }
        const auto capacity = rows.capacity();
        const auto size = old + batch.size();
        if (size > capacity)
            rows.reserve(std::max(size, capacity + std::min(capacity, rows.max_size() - capacity)));

        // Commit only after all potentially throwing validation and allocation.
        // Both sets use the same allocator and compare plain unsigned integers.
        static_assert(std::is_nothrow_move_constructible_v<Outcome>);
        orders.merge(delta);
        for (auto& row : batch) rows.push_back(std::move(row));
        if (next.learned) collector.bound = std::move(next.learned);
        collector.first_result = collector.bound ? std::nullopt : first;
        collector.tokens = next.tokens;
    }
};

void PlanEvaluator::add_rejection(Outcome record) {
    CollectorState{*this}.accept(Kind::rejection, {&record, 1});
}

void PlanEvaluator::add_rejections(std::vector<Outcome> records) {
    CollectorState{*this}.accept(Kind::rejection, records);
}

void PlanEvaluator::add_results(std::vector<Outcome> records) {
    CollectorState{*this}.accept(Kind::result, records);
}

Prediction PlanEvaluator::finish() {
    scoring::LocalBudget budget;
    Prediction snapshot;
    snapshot.outcomes = outcomes;
    std::ranges::sort(snapshot.outcomes, {}, &Outcome::order);
    std::vector<Result> ordered;
    for (const auto& row : snapshot.outcomes)
        if (row.result) ordered.push_back(row.result);
    if (!ordered.empty()) {
        CM_CHECK(tokens.has_value(), "missing workload for evaluation");
        snapshot.ranking = score(ordered, *tokens);
    }
    return snapshot;
}

} // namespace costmodel
