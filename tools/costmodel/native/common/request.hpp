#pragma once

#include "common/budget.hpp"
#include "common/identity.hpp"
#include "hardware/index.hpp"
#include "predict.hpp"

#include <unordered_set>

namespace costmodel {

struct BatchFacts {
    std::string key;
    Index count, maximum, total, effective_tokens;
    bool packed = false;
};

struct ValidatedInputs {
    std::vector<flow::LogicalInput> logical;
    std::vector<BatchFacts> batches;
    Index tokens_per_step = 0;
};

enum class Mode { mock, real };
struct Offers;
struct RankWorkspace;
struct RankRequirements;
struct BatchStorage;
using Needs = std::shared_ptr<const RankRequirements>;

struct RequestContext {
    Mode mode = Mode::real;
    bool direct_simulator = false;
    size_t workers = 1;
    std::shared_ptr<Account> account;
    std::optional<SearchConstraints> constraints;
    flow::Json policy = flow::Json::object();
    ValidatedInputs inputs;
    std::shared_ptr<const Workload> validated_workload;
    Index workload_generation = 0;
    flow::ModelSet models{};
    HardwareIndex hardware;
    std::shared_ptr<RankWorkspace> rank;
    Offers* offers = nullptr;
    std::map<std::string, Needs> proofs;
    BatchStorage* batch = nullptr;
    Index next_batch = 1;
    Prediction report;
    std::vector<Plan> plans;
    std::vector<Index> pending;
    std::unordered_set<std::string> ids;
    std::shared_ptr<PlanEvaluator> evaluation;
};

inline const Link* route(const RequestContext& ctx, const std::string& source,
                         const std::string& destination, Bytes bytes) {
    return route(ctx.hardware, source, destination, bytes);
}

inline Index count_sum(Index a, Index b) {
    CM_CHECK(b <= std::numeric_limits<Index>::max() - a, "count overflow");
    return a + b;
}

ValidatedInputs validate_inputs(const Workload& workload);
void match_inputs(const ValidatedInputs& inputs, const flow::ModelSet& models);
void prepare_models(const PredictRequest&, const flow::Registry&, RequestContext&);

} // namespace costmodel
