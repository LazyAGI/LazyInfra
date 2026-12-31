#pragma once

#include "compiler/rank.hpp"
#include "ir/key.hpp"
#include "progress.hpp"

#include <future>

namespace costmodel::rank {

using flow::Int;
using flow::LocalId;
using flow::LocalValue;
using flow::LocalPhase;
using flow::PartitionedIR;
using flow::StepId;
using flow::Key;
using std::string;
using std::vector;

inline void increment(std::map<string, Index>& table, const string& name, Index amount = 1) {
    auto& total = table[name];
    total = count_sum(total, amount);
}

// Keep diagnostics outside per-instance loops. All counters belong to the
// calling thread, including when search gives a worker a private report.
class Progress {
    RequestContext& ctx;
    const char* name;
    Index start = prediction::now_ns();
    int exceptions = std::uncaught_exceptions();
    Index& elapsed;
    Index& hits;
    Index& misses;

  public:
    Index count = 0;
    Progress(RequestContext& ctx, const char* stage)
        : ctx(ctx), name(stage), elapsed(ctx.report.stage_ns[name]),
          hits(ctx.report.cache_hits[name]), misses(ctx.report.cache_misses[name]) {
        prediction::progress(stage, "start", 0, ctx.models.cache, hits, misses);
    }
    ~Progress() {
        elapsed += prediction::now_ns() - start;
        auto state = exceptions == std::uncaught_exceptions() ? "done" : "error";
        prediction::progress(name, state, count, ctx.models.cache, hits, misses);
    }
};

inline Index narrow(const Big& value) {
    CM_CHECK(value >= 0 && value <= std::numeric_limits<Index>::max(), "rank quantity overflow");
    return value.convert_to<Index>();
}

inline string field(std::string_view value) {
    return std::to_string(value.size()) + "#" + string(value);
}

// Only one owner computes a missing key. A failing owner erases its slot before
// publishing the exception so a subsequent retry can start immediately.
template<class T> class Memo {
    using Result = std::shared_ptr<const T>;
    std::mutex mutex;
    std::unordered_map<string, std::shared_future<Result>> rows;

  public:
    void evict() {
        std::unique_lock guard(mutex);
        auto remaining = rows.size();
        for (auto it = rows.begin(); it != rows.end() && remaining; --remaining) {
            if (it->second.wait_for(std::chrono::seconds{}) != std::future_status::ready) {
                ++it;
                continue;
            }
            auto row = rows.extract(it);
            guard.unlock();
            row = {};
            guard.lock();
            it = rows.begin();
        }
    }

    Result get(const string& key, bool enabled, Prediction& report, const string& name, auto make,
               const string& rule = {}) {
        auto build = [&] {
            increment(report.calls, name);
            increment(report.cache_misses, name);
            if (!rule.empty()) {
                increment(report.calls, name + "." + rule);
                increment(report.cache_misses, name + "." + rule);
            }
            return make();
        };
        if (!enabled) return build();
        std::unique_lock guard(mutex);
        if (auto it = rows.find(key); it != rows.end()) {
            auto result = it->second;
            guard.unlock();
            auto value = result.get();
            increment(report.cache_hits, name);
            if (!rule.empty()) increment(report.cache_hits, name + "." + rule);
            return value;
        }
        std::promise<Result> promise;
        rows.emplace(key, promise.get_future().share());
        guard.unlock();
        try {
            auto result = build();
            promise.set_value(result);
            return result;
        } catch (...) {
            std::lock_guard erase(mutex);
            rows.erase(key);
            promise.set_exception(std::current_exception());
            throw;
        }
    }
};

struct Pattern;
struct Observation {
    string position;
    std::optional<string> result;
};
struct Verdict {
    string position;
    Part part;
};

bool same_part(const Part&, const Part&);
bool same_access(const Access&, const Access&);
bool same_block(const Allocation&, const Allocation&);
bool same_exchange(const Exchange&, const Exchange&);
void expand(RequestContext&, RankRequirements&, const ParallelCandidate&);
Needs derive_impl(RequestContext&, const flow::ModelSet&, const Workload&, const ParallelCandidate&,
                  Graph, std::vector<flow::Stats>&, const string& stage);

} // namespace costmodel::rank

namespace costmodel {

struct RankWorkspace {
    rank::Memo<flow::PartitionedIR> partitions;
    rank::Memo<RankRequirements> requirements;
    rank::Memo<rank::Pattern> patterns;
    rank::Memo<WorkProfile> prices;
    std::mutex mutex;
    std::unordered_map<std::string, Index> layouts;
    std::unordered_map<std::string, rank::Observation> callbacks;
    std::unordered_map<std::string, rank::Verdict> first;

    void evict() {
        prices.evict();
        patterns.evict();
        requirements.evict();
    }
};

} // namespace costmodel
