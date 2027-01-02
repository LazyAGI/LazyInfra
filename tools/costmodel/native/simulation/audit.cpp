#include "simulation/execution.hpp"

#include <algorithm>
#include <unordered_map>

#include "common/request.hpp"
#include "progress.hpp"

namespace costmodel::simulation {
namespace {

// Reconstruct physical observations from the plan and the private action proof.
// The public row is only read by Sink, never used to advance this clock.
struct Audit {
    struct PhaseTimes {
        std::optional<TimeNs> ready, start, done;
        bool launched = false;
        Index services = 0;
    };
    struct Member {
        Exact amount, remaining, origin;
    };
    struct ResourceState {
        Exact available, share = 0;
        TimeNs last = 0;
        std::unordered_map<Index, Member> members;
        Index departures = 0;
        bool dirty = false;
    };

    const DistributedIR& graph;
    const planning::Structure& shape;
    const Receipt& proof;
    const GraphIndex& index;
    Sink& sink;
    Counters& stats;
    TimeNs now = 0;
    Index cursor = 0, clock = 0;
    Index decision = 0, unpublished = 0, untried = 0;
    std::vector<PhaseTimes> times;
    std::vector<std::optional<Index>> previous;
    std::vector<const Submission*> rows;
    std::vector<std::vector<Index>> groups;
    std::vector<Index> arrived, uses;
    std::vector<Index> pending;
    std::vector<bool> waited, held;
    std::vector<Bytes> live, peaks;
    std::vector<ResourceState> resources;
    std::vector<Exact> demands;

    Audit(const Plan& plan, planning::Structure& shape, const Receipt& proof, Sink& sink,
          Counters& stats)
        : graph(*plan->graph), shape(shape), proof(proof), index(*proof.spec->index), sink(sink),
          stats(stats), times(graph.phases.size()), previous(times.size()), rows(times.size()),
          groups(times.size()), arrived(graph.exchanges.size()), uses(graph.allocations.size()), pending(times.size()),
          waited(times.size()), held(uses.size()), live(graph.ranks.size()), peaks(live.size()),
          resources(graph.resources.size()), demands(resources.size()) {
        const Submission* last = nullptr;
        Index offset = 0;
        for (auto i : stream_order(*plan)) {
            const auto& row = plan->submissions[i];
            const Index p = row.phase;
            rows[p] = &row;
            if (last && last->stream == row.stream && rank(last->phase) == rank(p)) {
                previous[p] = last->phase;
                ++offset;
            } else offset = 0;
            const auto& stream = proof.spec->streams.at(proof.spec->stream.at(p));
            CM_CHECK(stream.rank == rank(p) && stream.label == row.stream && stream.fifo.at(offset) == p,
                     "invalid simulation stream for phase ", p);
            // Extend this audit's private hard-edge graph. Count each source
            // separately even where FIFO, waits and hard edges coincide.
            pending[p] = shape.pred[p].size() + row.waits.size() + previous[p].has_value();
            if (previous[p]) shape.succ[*previous[p]].push_back(p);
            for (auto parent : row.waits) shape.succ[parent].push_back(p);
            if (!pending[p] && shape.reg[rank(p)] != p) ++unpublished;
            last = &row;
        }
        for (Index u = 0; u < resources.size(); ++u) resources[u].available = capacity(u);
        std::vector<Index> counts(uses.size());
        for (Index p = 0; p < times.size(); ++p) {
            groups[shape.root[p]].push_back(p);
            check_layout(p, counts);
        }
    }

    Index rank(Index p) const { return graph.phases[p].rank; }
    const WorkProfile& cost(Index p) const { return graph.profiles[graph.phases[p].profile]; }
    const Exact& capacity(Index u) const { return graph.resources[u].capacity; }

    // Use immutable sorted lists only as permutations. Recompute totals from the original tables.
    void check_layout(Index p, std::vector<Index>& counts) {
        const auto& phase = graph.phases[p];
        const auto& local = index.local.at(p);
        for (auto* accesses : {&phase.reads, &phase.writes}) {
            for (const auto& access : *accesses) {
                const auto a = access.allocation;
                uses[a] = count_sum(uses[a], 1);
                ++counts[a];
            }
        }
        std::optional<Index> last;
        Index count = 0;
        for (const auto& [a, n] : local.touch) {
            CM_CHECK((!last || *last < a) && n > 0 && counts.at(a) == n);
            counts[a] = 0;
            count = count_sum(count, n);
            last = a;
        }
        CM_CHECK(count == count_sum(phase.reads.size(), phase.writes.size()));

        size_t positive = 0;
        for (Index j = 0; j < phase.resources.size(); ++j) {
            auto& sum = demands[phase.resources[j]];
            const auto& amount = cost(p).demands[j].amount;
            if (amount > 0 && sum == 0) ++positive;
            sum += amount;
        }
        const auto& layout = *local.layout;
        CM_CHECK(positive == layout.charges.size() && layout.slots <= positive);
        last.reset();
        for (Index i = 0; i < positive; ++i) {
            const auto& charge = layout.charges[i];
            const auto u = charge.resource;
            if (i == layout.slots) last.reset();
            CM_CHECK(!last || *last < u);
            CM_CHECK(charge.amount > 0 && charge.amount == demands.at(u));
            CM_CHECK((i < layout.slots) == (graph.resources[u].kind == ResourceKind::sm_slots));
            demands[u] = 0;
            last = u;
        }
    }

    bool more() const {
        return cursor < proof.actions.size() && (clock == proof.clocks.size() ||
                                                 proof.clocks[clock].first > cursor);
    }
    bool next(Event event) const { return more() && proof.actions[cursor].kind == event; }
    void expect(Event kind, Index p, Index item = 0, const Exact& amount = 0) {
        stats.widths.observe(now);
        stats.widths.observe(amount);
        CM_CHECK(next(kind) && proof.actions[cursor].phase == p && proof.actions[cursor].item == item,
                 "unexpected action ", cursor);
        sink.emit(now, rank(p), proof.actions[cursor++], amount);
    }

    std::optional<TimeNs> ready_at(Index p) const {
        TimeNs time = 0;
        if (previous[p]) {
            auto& done = times[*previous[p]].done;
            if (!done) return {};
            time = *done;
        }
        for (const auto* parents : {&shape.pred[p], &rows[p]->waits}) {
            for (auto parent : *parents) {
                if (!times[parent].done) return {};
                time = std::max(time, *times[parent].done);
            }
        }
        return time;
    }

    void check_head(Index group) {
        CM_CHECK(decision < proof.admissions.size() && proof.admissions[decision].first == cursor &&
                 proof.admissions[decision].second == group, "wrong admission at action ", cursor);
        ++decision;
    }

    void publish() {
        std::optional<Index> last;
        while (next(Event::ready)) {
            const Index p = proof.actions[cursor].phase;
            CM_CHECK(p < times.size() && (!last || *last < p));
            CM_CHECK(unpublished && !pending[p] && !times[p].ready && !times[p].start && ready_at(p) == now);
            --unpublished;
            expect(Event::ready, p);
            times[p].ready = now;
            if (auto e = shape.exchange[p]) {
                expect(Event::arrive, p);
                if (++arrived[*e] == graph.exchanges[*e].endpoints.size()) {
                    expect(Event::meet, p);
                    ++untried;
                }
            } else ++untried;
            last = p;
        }
        CM_CHECK(!unpublished, "delayed readiness at action ", cursor);
    }

    bool fits(Index g) {
        std::vector<Index> touched;
        for (auto p : groups[g]) {
            const auto& phase = graph.phases[p];
            for (Index j = 0; j < phase.resources.size(); ++j) {
                const auto& demand = cost(p).demands[j];
                if (demand.kind != ResourceKind::sm_slots || demand.amount == 0) continue;
                auto u = phase.resources[j];
                if (demands[u] == 0) touched.push_back(u);
                demands[u] += demand.amount;
            }
        }
        bool result = true;
        for (auto u : touched) {
            if (demands[u] > resources[u].available) result = false;
            demands[u] = 0;
        }
        return result;
    }

    void start(Index p) {
        auto r = rank(p);
        const auto& local = index.local[p];
        for (Index j = 0; j < local.layout->slots; ++j) {
            const auto& charge = local.layout->charges[j];
            auto& room = resources[charge.resource].available;
            CM_CHECK(room >= charge.amount);
            room -= charge.amount;
            expect(Event::slot_take, p, charge.resource, charge.amount);
        }
        auto allocate = [&](Bytes bytes) {
            CM_CHECK(bytes <= graph.ranks[r].capacity_bytes - live[r]);
            live[r] += bytes;
        };
        for (const auto& [a, _] : local.touch) {
            if (held[a]) continue;
            held[a] = true;
            const auto bytes = graph.allocations[a].bytes;
            allocate(bytes);
            if (bytes) expect(Event::allocate, p, a, bytes);
        }
        if (auto bytes = cost(p).workspace_bytes) {
            allocate(bytes);
            expect(Event::workspace_take, p, 0, bytes);
        }
        peaks[r] = std::max(peaks[r], live[r]);
        expect(Event::start, p);
        times[p].start = now;
    }

    void admit(Index g) {
        CM_CHECK(g < groups.size() && !groups[g].empty());
        check_head(g);
        for (auto p : groups[g]) CM_CHECK(times[p].ready && !times[p].start);
        if (!waited[g]) {
            CM_CHECK(untried > 0);
            --untried;
        }
        if (next(Event::wait_slot)) {
            CM_CHECK(!waited[g] && !fits(g));
            waited[g] = true;
            for (auto p : groups[g]) expect(Event::wait_slot, p);
            return;
        }
        for (auto p : groups[g]) start(p);
        std::vector<Index> immediate;
        for (auto p : groups[g])
            if (cost(p).launch_ns == 0) launch(p, immediate);
        for (auto p : immediate) finish(p);
    }

    void finish(Index p) {
        auto& t = times[p];
        CM_CHECK(t.launched && !t.done && t.services == 0);
        const auto& local = index.local[p];
        for (Index j = 0; j < local.layout->slots; ++j) {
            const auto& charge = local.layout->charges[j];
            auto& room = resources[charge.resource].available;
            room += charge.amount;
            CM_CHECK(room <= capacity(charge.resource));
            expect(Event::slot_free, p, charge.resource, charge.amount);
        }
        auto& bytes = live[rank(p)];
        const auto workspace = cost(p).workspace_bytes;
        CM_CHECK(bytes >= workspace);
        bytes -= workspace;
        if (workspace) expect(Event::workspace_free, p, 0, workspace);
        for (const auto& [a, count] : local.touch) {
            CM_CHECK(held[a] && uses[a] >= count);
            uses[a] -= count;
            const auto& block = graph.allocations[a];
            if (uses[a] || block.persistent) continue;
            held[a] = false;
            CM_CHECK(bytes >= block.bytes);
            bytes -= block.bytes;
            if (block.bytes) expect(Event::free, p, a, block.bytes);
        }
        expect(Event::done, p);
        t.done = now;
        for (auto child : shape.succ[p]) {
            CM_CHECK(pending[child]);
            if (!--pending[child]) ++unpublished;
        }
    }

    ResourceState& settle(Index u) {
        auto& r = resources.at(u);
        const auto members = r.members.size();
        if (members) {
            auto& widths = stats.widths;
            auto elapsed = widths.term(now - r.last);
            auto units = widths.term(elapsed * capacity(u));
            r.share += widths.term(units / members);
            widths.observe(r.share);
        }
        r.last = now;
        return r;
    }

    void rate(Index p, Index u) {
        auto n = resources[u].members.size();
        expect(Event::rate, p, u, n ? capacity(u) / n : Exact(0));
    }

    void launch(Index p, std::vector<Index>& immediate) {
        auto& t = times.at(p);
        CM_CHECK(t.start && !t.launched && *t.start + cost(p).launch_ns == now);
        expect(Event::launch_end, p);
        t.launched = true;
        const auto& layout = *index.local[p].layout;
        for (Index j = layout.slots; j < layout.charges.size(); ++j) {
            const auto& charge = layout.charges[j];
            const auto u = charge.resource;
            auto& r = settle(u);
            CM_CHECK(r.members.try_emplace(p, charge.amount, charge.amount, r.share).second);
            ++t.services;
            expect(Event::join, p, u, charge.amount);
            rate(p, u);
        }
        if (!t.services) immediate.push_back(p);
    }

    void departures() {
        std::optional<std::pair<Index, Index>> previous;
        std::vector<Index> changed, finished;
        while (next(Event::leave)) {
            const auto [_, p, u] = proof.actions[cursor];
            CM_CHECK(!previous || *previous < std::make_pair(p, u));
            previous.emplace(p, u);
            auto& r = settle(u);
            auto it = r.members.find(p);
            CM_CHECK(it != r.members.end() &&
                     it->second.remaining == stats.widths.term(r.share - it->second.origin));
            expect(Event::leave, p, u, it->second.amount);
            r.members.erase(it);
            rate(p, u);
            ++r.departures;
            if (!r.dirty) changed.push_back(u);
            r.dirty = true;
            CM_CHECK(times[p].services);
            if (!--times[p].services) finished.push_back(p);
        }
        for (auto u : changed) {
            auto& r = resources[u];
            r.dirty = false;
            if (r.departures < r.members.size()) continue;
            for (auto& [_, member] : r.members) {
                member.remaining = Exact(member.remaining - stats.widths.term(r.share - member.origin));
                stats.widths.observe(member.remaining);
                CM_CHECK(member.remaining > 0);
                member.origin = Exact(0);
                ++stats.rebased;
            }
            r.share = Exact(0);
            r.departures = 0;
        }
        for (auto p : finished) finish(p);
    }

    End fail_allocation(Index g) const {
        std::vector<std::optional<Index>> at_rank(graph.ranks.size());
        for (auto p : groups[g]) at_rank[rank(p)] = p;
        std::vector<bool> counted(held.size());
        for (Index r = 0; r < at_rank.size(); ++r) {
            if (!at_rank[r]) continue;
            auto p = *at_rank[r];
            Big add = cost(p).workspace_bytes;
            const auto& phase = graph.phases[p];
            for (auto* accesses : {&phase.reads, &phase.writes}) {
                for (const auto& access : *accesses) {
                    auto a = access.allocation;
                    if (held[a] || counted[a]) continue;
                    counted[a] = true;
                    add += graph.allocations[a].bytes;
                }
            }
            const auto cap = graph.ranks[r].capacity_bytes;
            if (add > cap - live[r])
                return {Status::out_of_memory, {}, peaks, oom(now, r, g, live[r], add, cap)};
        }
        CM_THROW(flow::Error, "eligible group ", g, " fits at end of prefix");
    }

    End infer_end() {
        bool active = false;
        std::optional<Index> first;
        std::optional<Key> next_group;
        for (Index g = 0; g < groups.size(); ++g) {
            if (!times[g].done && !first) first = g;
            if (groups[g].empty()) continue;
            TimeNs last = 0;
            bool ready = true;
            for (auto p : groups[g]) {
                const auto& t = times[p];
                CM_CHECK(t.start == times[g].start);
                if (!t.start) {
                    CM_CHECK(t.ready == ready_at(p));
                    if (t.ready) last = std::max(last, *t.ready);
                    else ready = false;
                } else if (!t.done) {
                    active = true;
                    if (!t.launched) CM_CHECK(*t.start + cost(p).launch_ns > now);
                    else CM_CHECK(t.services > 0);
                }
            }
            if (!times[g].start && ready && fits(g)) {
                Key candidate{last, g};
                if (!next_group || candidate < *next_group) next_group = candidate;
            }
        }
        for (Index u = 0; u < resources.size(); ++u) {
            const auto& r = settle(u);
            for (const auto& [_, member] : r.members)
                CM_CHECK(member.remaining > stats.widths.term(r.share - member.origin));
            if (!active) CM_CHECK(r.members.empty() && r.available == capacity(u));
        }
        check_head(next_group ? next_group->second : groups.size());
        CM_CHECK(decision == proof.admissions.size() && !unpublished);
        if (next_group) return fail_allocation(next_group->second);
        CM_CHECK(!untried, "missing initial slot request");
        CM_CHECK(!active, "prefix ends with outstanding work");
        if (first) return {Status::blocked, {}, peaks, blocked(now, *first)};
        auto retained = live;
        for (Index a = 0; a < held.size(); ++a) {
            CM_CHECK(uses[a] == 0);
            if (!held[a]) continue;
            const auto& block = graph.allocations[a];
            CM_CHECK(block.persistent && retained[block.rank] >= block.bytes);
            retained[block.rank] -= block.bytes;
        }
        for (auto bytes : retained) CM_CHECK(bytes == 0);
        if (now == 0) return incomplete("incomplete zero");
        return {Status::feasible, now, peaks, {}};
    }

    End scan() {
        if (!proof.actions.empty()) {
            CM_CHECK(!proof.clocks.empty() && proof.clocks.front().first == 0 && proof.clocks.front().second == 0);
            ++clock;
        }
        for (auto reg : shape.reg) {
            if (!reg) continue;
            if (cursor == proof.actions.size()) {
                CM_CHECK(clock == proof.clocks.size() && proof.admissions.empty());
                return fail_allocation(*reg);
            }
            start(*reg);
            std::vector<Index> immediate;
            launch(*reg, immediate);
            finish(*reg);
        }
        while (cursor < proof.actions.size()) {
            if (clock < proof.clocks.size() && proof.clocks[clock].first <= cursor) {
                CM_CHECK(!unpublished && !untried, "clock advanced before draining ready groups");
                check_head(groups.size());
                const auto& [offset, time] = proof.clocks[clock++];
                CM_CHECK(offset == cursor && stats.widths.advances(time, now));
                now = time;
                CM_CHECK(next(Event::leave) || next(Event::launch_end));
            }
            departures();
            std::vector<Index> immediate;
            std::optional<Index> last;
            while (next(Event::launch_end)) {
                auto p = proof.actions[cursor].phase;
                CM_CHECK(!last || *last < p);
                last = p;
                launch(p, immediate);
            }
            for (auto p : immediate) finish(p);
            while (more()) {
                publish();
                if (more()) admit(proof.actions[cursor].phase);
            }
        }
        CM_CHECK(clock == proof.clocks.size());
        return infer_end();
    }
};

}  // namespace

End audit(const Plan& plan, const Receipt& proof, Sink& sink, Counters& stats) {
    try {
        auto shape = planning::inspect(*plan->graph);
        planning::check_rows(shape, plan->submissions);
        if (!plan->graph->phases.empty()) {
            CM_CHECK(proof.spec && proof.spec->index && original(proof.spec->index->source, plan->graph));
            return Audit(plan, shape, proof, sink, stats).scan();
        }
    } catch (const planning::Invalid& error) {
        CM_CHECK(!proof.spec && proof.actions.empty() && proof.clocks.empty() && proof.admissions.empty());
        return incomplete(invalid(error));
    }
    CM_CHECK(!proof.spec && proof.actions.empty() && proof.clocks.empty() && proof.admissions.empty());
    return incomplete("incomplete empty");
}

}  // namespace costmodel::simulation

namespace costmodel {

void verify_batch(std::span<const Plan> plans, std::span<const SimulationResult> rows,
                  RequestContext& ctx) {
    BudgetScope scope(ctx.account, {}, active_ledger());
    const auto* batch = ctx.batch;
    CM_CHECK(batch && batch->size == plans.size() && plans.size() == rows.size(),
             "simulation batch length mismatch");
    if (ctx.direct_simulator) {
        CM_CHECK((batch->attempt == 1 || batch->attempt == 2) && batch->receipts.size() == batch->size,
                 "invalid simulation attempt or receipt count");
        for (Index i = 0; i < batch->size; ++i) {
            const auto& receipt = batch->receipts[i];
            CM_CHECK(receipt.batch_id == batch->batch_id && receipt.attempt == batch->attempt &&
                     receipt.index == i && original(receipt.plan, plans[i]), "stale receipt at position ", i);
        }
    } else CM_CHECK(batch->attempt == 0 && batch->receipts.empty(), "unexpected direct receipts");

    auto first_line = [](std::string_view text) { return text.substr(0, text.find('\n')); };
    for (Index i = 0; i < batch->size; ++i) {
        try {
            const auto& plan = plans[i];
            const auto& row = rows[i];
            CM_CHECK(original(row.plan, plan), "wrong plan");
            check_observation(row);
            CM_CHECK(!row.mock && !plan->mock && !plan->graph->mock, "mock simulation evidence");
            simulation::Sink sink(row.timeline);
            simulation::Counters counts;
            simulation::End end;
            if (ctx.direct_simulator) {
                end = simulation::audit(plan, batch->receipts[i], sink, counts);
                ctx.report.calls["sim_audit_rebased"] =
                    count_sum(ctx.report.calls["sim_audit_rebased"], counts.rebased);
                counts.widths.record(ctx.report, true);
            } else {
                auto prepared = simulation::prepare(plans.subspan(i, 1), false, nullptr);
                end = simulation::execute(plan, prepared.front(), sink, counts);
                ++ctx.report.calls["sim_replay"];
            }
            sink.check(end.status);
            CM_CHECK(end.status == row.status, "status mismatch");
            CM_CHECK(end.step == row.step_ns, "step_ns mismatch");
            CM_CHECK(end.peaks == row.peak_bytes, "peak_bytes mismatch");
            if (end.status == Status::feasible) CM_CHECK(row.diagnostic.empty(), "diagnostic on success");
            else CM_CHECK(first_line(row.diagnostic) == first_line(end.diagnostic), "diagnostic mismatch");
            prediction::progress("verify", "done", i + 1, ctx.direct_simulator && ctx.report.cache,
                                 0, 0, batch->batch_id);
        } catch (const flow::Error& error) {
            CM_THROW(flow::Error, "simulation position ", i, ": ", error.what());
        }
    }
}

}  // namespace costmodel
