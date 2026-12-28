#pragma once

#include "common/relations.hpp"

namespace costmodel::columns {

struct Costs {
    Id host_record, host_wait, record, wait;
};

class Plan {
    const Graph& graph_;
    Dense owned_rank_;
    Input rank_;
    Dense order_, queue_, starts_, prev_, next_, lane_, waits_, flags_;
    std::unique_ptr<Graph> gates_;
    bool rank_queues_;
    Id ranks_;
    enum Flag { record = 1, overlap = 2 };

    void project(Budget& budget, Input thread) {
        Id groups = size() ? add(thread.maximum(), 1) : 0;
        starts_ = Dense(budget, add(groups, 1), size(), 4);
        for (Id i = 0; i < size(); ++i) starts_.set(thread[i]+1, starts_[thread[i]+1] + 1);
        Dense cursor(budget, groups, size(), 4);
        for (Id i = 0; i < groups; ++i) {
            starts_.set(i+1, starts_[i] + starts_[i+1]);
            cursor.set(i, starts_[i]);
        }
        Dense seen(budget, size(), 1);
        for (Id i = 0; i < size(); ++i) {
            Id row = order_[i];
            require(row < size() && !seen[row], "order permutation");
            seen.set(row, 1);
            Id t = thread[row];
            queue_.set(cursor[t], row);
            cursor.set(t, cursor[t] + 1);
        }
    }

    void bind(Budget& budget, Input prev, Input gate_offset, Input gate_parent) {
        Dense marks(budget, size(), size(), 4);
        Dense offsets, parents;
        if (gate_offset.size) {
            require(gate_offset.size == add(size(), 1) && gate_offset[0] == 0 &&
                    gate_offset[size()] == gate_parent.size, "gate offsets");
            offsets = Dense(budget, size()+1, gate_parent.size, 4);
            parents = Dense(budget, gate_parent.size, size(), 4);
        } else require(!gate_parent.size, "missing gate offsets");
        Id written = 0;
        for (Id row = 0; row < size(); ++row) {
            Id waits = 0;
            auto insert = [&](Id source) {
                require(source < size() && source != row, "predecessor");
                if (marks[source] == row+1) return false;
                marks.set(source, row+1);
                if (cross(row, source)) {
                    ++waits;
                    flags_.set(source, flags_[source] | record);
                }
                return true;
            };
            for (Id source : graph_.parents(row)) insert(source);
            if (gate_offset.size) {
                require(gate_offset[row] <= gate_offset[row+1] &&
                        gate_offset[row+1] <= gate_parent.size, "gate range");
                for (Id j = gate_offset[row]; j < gate_offset[row+1]; ++j) {
                    if (insert(gate_parent[j])) parents.set(written++, gate_parent[j]);
                }
                offsets.set(row+1, written);
            }
            waits_.grow(budget, waits);
            waits_.set(row, waits);
            Id tail = prev[row];
            if (tail == prev.sentinel()) continue;
            require(tail < size() && tail != row && !cross(row, tail) &&
                    !next_[tail], "stream tail");
            prev_.set(row, tail+1);
            next_.set(tail, row+1);
            if (marks[tail] == row+1) flags_.set(row, flags_[row] | overlap);
        }
        // Each row has at most one successor and one predecessor. A cycle
        // has no head and would disappear when the runtime enumerates streams.
        Id visited = 0;
        for (Id i = 0; i < size(); ++i)
            if (!prev_[i])
                for (Id j = i; j != NO_ID; j = next(j)) ++visited;
        require(visited == size(), "stream cycle");
        if (written) {
            Dense zero(budget, size(), 0);
            auto used = parents.view();
            used.size = written;
            budget.check("gate.allocate", sizeof(Graph));
            gates_ = std::make_unique<Graph>(budget, offsets.view(), used, zero.view(),
                                            graph_.keys().view());
        }
    }

public:
    Plan(Budget& budget, const Graph& graph, Input order, Input lane, Input prev, Input rank,
         Input recorded = {}, Input wait = {}, Input threads = {}, Input gate_offset = {},
         Input gate_parent = {}, const Dense* shared_rank = nullptr)
        : graph_(graph), owned_rank_(shared_rank ? Dense{} : Dense(budget, rank, 2)),
          rank_(shared_rank ? shared_rank->view() : owned_rank_.view()),
          order_(budget, order, 4), queue_(budget, graph.size(), graph.size(), 4),
          prev_(budget, graph.size(), graph.size(), 4), next_(budget, graph.size(), graph.size(), 4),
          lane_(budget, lane), waits_(budget, graph.size(), 0), flags_(budget, graph.size(), 0),
          rank_queues_(!threads.size), ranks_(size() ? add(rank_.maximum(), 1) : 0) {
        for (auto values : {order, lane, prev, rank_}) require(values.size == size(), "plan size");
        require(prev.sentinel() >= size(), "ambiguous stream sentinel");
        if (threads.size) require(threads.size == size(), "thread size");
        project(budget, rank_queues_ ? rank_ : threads);
        bind(budget, prev, gate_offset, gate_parent);
        if (recorded.size || wait.size) {
            require(recorded.size == size() && wait.size == size(), "sync size");
            for (Id i = 0; i < size(); ++i)
                require(recorded[i] == this->recorded(i) && wait[i] == waits_[i], "sync mismatch");
        }
        budget.check("plan.seal");
    }

    const Graph* gates() const { return gates_.get(); }
    Id size() const { return graph_.size(); }
    Id ranks() const { return ranks_; }
    Id queues() const { return starts_.size()-1; }
    Id rank(Id row) const { return rank_[row]; }
    Id lane(Id row) const { return lane_[row]; }
    Id prev(Id row) const { return prev_[row] - 1; }
    Id next(Id row) const { return next_[row] - 1; }
    bool duplicate(Id row) const { return flags_[row] & overlap; }
    bool recorded(Id row) const { return flags_[row] & record; }
    Id wait(Id row) const { return waits_[row]; }
    bool cross(Id a, Id b) const { return rank(a) != rank(b) || lane(a) != lane(b); }
    std::array<Id, 3> sync_cost(Id row, Costs unit) const {
        Id n = wait(row);
        bool emit = recorded(row);
        return {add(emit ? unit.host_record : 0, product(unit.host_wait, n)),
                product(unit.wait, n), emit ? unit.record : 0};
    }
    Slice order() const { return {&order_, 0, size()}; }
    Slice queue(Id thread) const { return {&queue_, starts_[thread], starts_[thread+1]}; }
    Slice rank_order(Id rank) const { return rank_queues_ ? queue(rank) : order(); }
    Relations predecessors(Id row) const {
        Slice extra = gates_ ? gates_->parents(row) : Slice{};
        auto [logical, repeated] = graph_.logical(row);
        return {{logical, extra, {}}, duplicate(row) ? NO_ID : prev(row), nullptr, repeated};
    }
    Relations successors(Id row) const {
        auto result = graph_.successors(row);
        if (gates_) {
            auto gate = gates_->successors(row);
            result.parts[2] = gate.parts[0].size() ? gate.parts[0] : gate.parts[1];
        }
        Id child = next(row);
        if (child != NO_ID && !duplicate(child)) result.link = child;
        return result;
    }
    template<class F> void layout(F visit) const {
        visit("order", order_);
        visit("queue", queue_);
        visit("prev", prev_);
        visit("next", next_);
        visit("lane", lane_);
        visit("wait", waits_);
        visit("flags", flags_);
        visit("thread_start", starts_);
        visit("owned_rank", owned_rank_);
    }
};

class SyncIndex {
    const Plan& plan_;
    Dense records_, waits_, producers_, rec_start_, wait_start_;

    template<class F> void generate(Id rank, bool waits, F emit) const {
        for (Id i : rank == NO_ID ? plan_.order() : plan_.rank_order(rank)) {
            if (rank != NO_ID && plan_.rank(i) != rank) continue;
            if (!waits) {
                if (plan_.recorded(i) && !emit(i, i)) return;
            } else if (plan_.wait(i)) {
                for (Id p : plan_.predecessors(i))
                    if (plan_.cross(i, p) && !emit(i, p)) return;
            }
        }
    }

public:
    SyncIndex(Budget& budget, const Plan& plan, bool indexed) : plan_(plan) {
        Id n = plan.ranks();
        Id total_wait = 0;
        for (Id i = 0; i < plan.size(); ++i) total_wait = add(total_wait, plan.wait(i));
        rec_start_ = Dense(budget, add(n, 1), plan.size(), 4);
        wait_start_ = Dense(budget, add(n, 1), total_wait, 4);
        for (Id i = 0; i < plan.size(); ++i) {
            Id rank = plan.rank(i);
            rec_start_.set(rank+1, rec_start_[rank+1] + plan.recorded(i));
            wait_start_.set(rank+1, wait_start_[rank+1] + plan.wait(i));
        }
        for (Id i = 0; i < n; ++i) {
            rec_start_.set(i+1, rec_start_[i] + rec_start_[i+1]);
            wait_start_.set(i+1, wait_start_[i] + wait_start_[i+1]);
        }
        if (indexed) {
            try {
                Dense records(budget, rec_start_[n], plan.size(), 4, "sync.records");
                Dense waits(budget, total_wait, plan.size(), 4, "sync.waits");
                Dense producers(budget, total_wait, plan.size(), 4, "sync.producers");
                // Reuse the prefix table as cursors. Scan global order once
                // per kind, even when a rank spans multiple host queues.
                for (bool waiting : {false, true}) {
                    auto& starts = waiting ? wait_start_ : rec_start_;
                    generate(NO_ID, waiting, [&](Id i, Id p) {
                        Id rank = plan.rank(i), pos = starts[rank];
                        if (waiting) {
                            waits.set(pos, i);
                            producers.set(pos, p);
                        } else records.set(pos, i);
                        starts.set(rank, pos+1);
                        return true;
                    });
                    for (Id r = n; r; --r) starts.set(r, starts[r-1]);
                    starts.set(0, 0);
                }
                records_ = std::move(records);
                waits_ = std::move(waits);
                producers_ = std::move(producers);
            } catch (const MemoryLimit&) {
                // Locals above are gone. The same generator serves bounded reads.
            }
        }
        budget.check("sync.seal");
    }
    template<class F> void layout(F visit) const {
        visit("record_start", rec_start_);
        visit("wait_start", wait_start_);
        visit("records", records_);
        visit("waits", waits_);
        visit("producers", producers_);
    }
    bool indexed() const { return records_.size() || waits_.size(); }
    Id count(Id rank, bool waits) const {
        const auto& starts = waits ? wait_start_ : rec_start_;
        return starts[rank+1] - starts[rank];
    }
    std::pair<Id, Id> get(Id rank, bool waits, Id j) const {
        if (j >= count(rank, waits)) throw std::out_of_range("sync item");
        if (indexed()) {
            if (waits) {
                Id pos = wait_start_[rank] + j;
                return {waits_[pos], producers_[pos]};
            }
            Id row = records_[rec_start_[rank] + j];
            return {row, row};
        }
        std::pair<Id, Id> result;
        generate(rank, waits, [&](Id i, Id p) {
            if (j--) return true;
            result = {i, p};
            return false;
        });
        return result;
    }
};

}  // namespace costmodel::columns
