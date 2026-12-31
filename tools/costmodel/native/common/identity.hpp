#pragma once

#include "simulation/evaluation.hpp"

namespace costmodel {

template <class T> bool owned(const std::shared_ptr<T>& p) {
    return p && p.use_count() != 0;
}

template <class T, class U> bool original(const std::shared_ptr<T>& p, const std::shared_ptr<U>& expected) {
    return owned(p) && owned(expected) && p.get() == expected.get() &&
           !p.owner_before(expected) && !expected.owner_before(p);
}

// JSON's native equality rounds large integers when comparing them to floating-point values.
inline bool same_json(const flow::Json& a, const flow::Json& b) {
    std::vector<std::pair<const flow::Json*, const flow::Json*>> pending{{&a, &b}};
    while (!pending.empty()) {
        auto [x, y] = pending.back();
        pending.pop_back();
        if (x->type() != y->type()) {
            if (!x->is_number_integer() || !y->is_number_integer()) return false;
            if (x->is_number_unsigned()) std::swap(x, y);
            if (!std::cmp_equal(x->get<int64_t>(), y->get<uint64_t>())) return false;
        } else if (x->is_object() || x->is_array()) {
            if (x->size() != y->size()) return false;
            auto j = y->begin();
            for (auto i = x->begin(); i != x->end(); ++i, ++j) {
                if (x->is_object() && i.key() != j.key()) return false;
                pending.emplace_back(&*i, &*j);
            }
        } else if (*x != *y) {
            return false;
        }
    }
    return true;
}

inline bool same_workload(const Workload& a, const Workload& b) {
    if (a.workload_id != b.workload_id || a.microbatches.size() != b.microbatches.size()) return false;
    for (size_t i = 0; i < a.microbatches.size(); ++i) {
        const auto& x = a.microbatches[i];
        const auto& y = b.microbatches[i];
        if (x.sequence_lengths != y.sequence_lengths || x.effective_tokens != y.effective_tokens ||
            !same_json(x.inputs, y.inputs) || !same_json(x.symbols, y.symbols))
            return false;
    }
    return true;
}

inline void check_observation(const SimulationResult& row) {
    CM_CHECK(row.status == Status::feasible || row.status == Status::out_of_memory ||
                 row.status == Status::blocked || row.status == Status::incomplete,
             "unknown simulation status");
    CM_CHECK(owned(row.plan) && owned(row.plan->graph), "unowned plan or graph");
    row.check();
}

} // namespace costmodel
