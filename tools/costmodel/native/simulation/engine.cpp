#include "simulation/slots.hpp"
#include "common/text.hpp"

#include <algorithm>

namespace costmodel::simulation {

bool Widths::advances(const TimeNs& next, const TimeNs& now) {
    const auto& a = next.backend();
    const auto& b = now.backend();
    if (a.denom().compare(b.denom()) == 0) return a.num().compare(b.num()) > 0;
    if (next <= 0 || now <= 0) return next > now;

    // A product of two positive integers occupies either the sum of their
    // widths or one bit less. Only materialize products when ranges overlap.
    const auto left = bits(a.num()) + bits(b.denom());
    const auto right = bits(b.num()) + bits(a.denom());
    if (left > right + 1) return true;
    if (right > left + 1) return false;
    Big after, before;
    eval_multiply(after.backend(), a.num(), b.denom());
    eval_multiply(before.backend(), b.num(), a.denom());
    clock_product = std::max({clock_product, bits(after.backend()), bits(before.backend())});
    return after > before;
}

namespace {

enum class PhaseState { pending, ready, launching, serving, done };

struct Binding {
    Index phase;
    const Charge* charge;
    std::optional<Index> position;
    std::optional<Exact> limit;
};

struct Later {
    bool operator()(const Binding* a, const Binding* b) const {
        return std::tie(*a->limit, a->phase) > std::tie(*b->limit, b->phase);
    }
};

struct Service {
    Exact share = 0;
    TimeNs settled = 0;
    Index departed = 0;
    bool dirty = false;
    std::vector<Binding*> active;
    std::priority_queue<Binding*, std::vector<Binding*>, Later> limits;
    std::optional<std::set<Key>::iterator> deadline;
};

struct Engine {
    const Spec& spec;
    const GraphIndex& index;
    const DistributedIR& graph;
    Sink& sink;
    Counters& stats;
    RunState state;
    Slots slots;
    std::vector<PhaseState> phases;
    std::vector<Index> left, absent;
    std::vector<std::vector<bool>> arrived;
    std::vector<bool> held;
    std::vector<Binding> bindings;
    std::vector<Service> services;
    std::priority_queue<Key, std::vector<Key>, std::greater<Key>> launch;
    std::set<Key> due;
    // Reuse the scratch arrays within this run. All entries are consumed
    // before the next clock step or round of admissions.
    std::vector<Index> changed, dirty, finished, affected;
    std::vector<Binding*> departures;
    Index completed = 0;

    Engine(const Plan& plan, const Spec& spec, Sink& sink, Counters& stats)
        : spec(spec), index(*spec.index), graph(*plan->graph), sink(sink), stats(stats),
          state{plan}, slots(index, stats), phases(graph.phases.size()), left(phases.size()),
          held(graph.allocations.size()), bindings(index.bindings), services(graph.resources.size()) {
        state.ranks.resize(graph.ranks.size());
        state.ready_endpoints.resize(graph.exchanges.size());
        state.active_phases.resize(graph.resources.size());
        for (const auto& stream : spec.streams)
            state.ranks[stream.rank].stream_cursors.push_back(0);
        for (const auto& exchange : graph.exchanges) {
            absent.push_back(exchange.endpoints.size());
            arrived.emplace_back(exchange.endpoints.size());
        }
        for (Index a = 0; a < held.size(); ++a)
            state.ranks[graph.allocations[a].rank].remaining_uses.push_back(index.uses[a]);
        for (Index p = 0; p < phases.size(); ++p) {
            const auto& local = index.local[p];
            auto& rank = state.ranks[graph.phases[p].rank];
            rank.missing_predecessors.push_back(spec.missing[p]);
            for (const auto& demand : profile(p).demands)
                rank.remaining_work.push_back(demand.amount);
            const auto& layout = *local.layout;
            left[p] = layout.charges.size() - layout.slots;
            for (Index i = 0; i < layout.charges.size(); ++i)
                bindings[local.binding + i] = {p, &layout.charges[i]};
        }
    }

    const WorkProfile& profile(Index p) const { return graph.profiles[graph.phases[p].profile]; }
    Index& missing(Index p) {
        return state.ranks[graph.phases[p].rank].missing_predecessors[index.local[p].phase];
    }
    bool head(Index p) const {
        const auto& stream = spec.streams[spec.stream[p]];
        const auto cursor = state.ranks[stream.rank].stream_cursors[stream.local];
        return cursor < stream.fifo.size() && stream.fifo[cursor] == p;
    }

    void emit(Event event, Index p, Index item = 0, const Exact& amount = 0) {
        stats.widths.observe(state.now_ns);
        stats.widths.observe(amount);
        Action action{event, p, item};
        slots.observe(state.now_ns, action, amount);
        sink.emit(state.now_ns, graph.phases[p].rank, action, amount);
    }

    void activate(Binding& binding) {
        const auto u = binding.charge->resource;
        auto& active = services[u].active;
        CM_CHECK(!binding.position);
        binding.position = active.size();
        active.push_back(&binding);
        state.active_phases[u].push_back(binding.phase);
    }

    // Positions sharing a physical resource progress proportionally. Each slot
    // in remaining_work holds its initial value until its service is retired.
    Exact remaining(const Binding& binding, Index j) const {
        const auto p = binding.phase;
        const auto u = binding.charge->resource;
        const auto& work = state.ranks[graph.phases[p].rank].remaining_work[index.local[p].work + j];
        if (!binding.limit) return work;
        const auto& service = services[u];
        auto& widths = stats.widths;
        Exact left = widths.term(*binding.limit - service.share);
        if (state.now_ns != service.settled)
            left -= widths.term(graph.resources[u].capacity * widths.term(state.now_ns - service.settled))
                    / service.active.size();
        if (left == 0 || binding.charge->positions.size() == 1) return left;
        return widths.term(left * work) / binding.charge->amount;
    }

    void release(Binding& binding) {
        const auto u = binding.charge->resource;
        const auto p = binding.phase;
        auto& active = services[u].active;
        auto& ids = state.active_phases[u];
        CM_CHECK(binding.position && active[*binding.position] == &binding);
        auto& work = state.ranks[graph.phases[p].rank].remaining_work;
        for (auto j : binding.charge->positions) {
            if (binding.limit) CM_CHECK(remaining(binding, j) == 0, "unfinished demand");
            work[index.local[p].work + j] = 0;
        }
        auto i = *binding.position;
        active[i] = active.back();
        active[i]->position = i;
        ids[i] = ids.back();
        ids.pop_back();
        active.pop_back();
        binding.position.reset();
    }

    void publish() {
        std::sort(changed.begin(), changed.end());
        for (Index p : changed) {
            if (phases[p] != PhaseState::pending || !head(p) || missing(p)) continue;
            phases[p] = PhaseState::ready;
            emit(Event::ready, p);
            if (const auto row = index.shape.exchange[p]) {
                const auto e = *row, pos = index.endpoint[p];
                CM_CHECK(!arrived[e][pos] && absent[e]);
                ++stats.arrivals;
                arrived[e][pos] = true;
                state.ready_endpoints[e].push_back(p);
                emit(Event::arrive, p);
                if (--absent[e]) continue;
                emit(Event::meet, p);
            }
            slots.submit({state.now_ns, index.shape.root[p]});
        }
        changed.clear();
    }

    std::vector<Bytes> peaks() const {
        std::vector<Bytes> result;
        result.reserve(state.ranks.size());
        for (const auto& rank : state.ranks) result.push_back(rank.peak_bytes);
        return result;
    }

    bool fits(Index p, Bytes room) const {
        for (const auto& [a, _] : index.local[p].touch) {
            if (held[a]) continue;
            auto bytes = graph.allocations[a].bytes;
            if (bytes > room) return false;
            room -= bytes;
        }
        return profile(p).workspace_bytes <= room;
    }

    void start(Index p) {
        const auto& local = index.local[p];
        auto& rank = state.ranks[graph.phases[p].rank];
        for (Index i = 0; i < local.layout->slots; ++i) {
            auto& binding = bindings[local.binding + i];
            const auto& charge = *binding.charge;
            slots.change(charge.resource, charge.amount, false);
            activate(binding);
            emit(Event::slot_take, p, charge.resource, charge.amount);
        }
        for (const auto& [a, _] : local.touch) {
            if (held[a]) continue;
            held[a] = true;
            if (const auto bytes = graph.allocations[a].bytes) {
                rank.live_bytes += bytes;
                emit(Event::allocate, p, a, bytes);
            }
        }
        if (const auto bytes = profile(p).workspace_bytes) {
            rank.live_bytes += bytes;
            emit(Event::workspace_take, p, 0, bytes);
        }
        rank.peak_bytes = std::max(rank.peak_bytes, rank.live_bytes);
        phases[p] = PhaseState::launching;
        emit(Event::start, p);
        Exact end = state.now_ns + profile(p).launch_ns;
        stats.widths.observe(end);
        launch.emplace(std::move(end), p);
    }

    void check_active_work() const {
        for (const auto& service : services) {
            for (const auto* binding : service.active) {
                if (!binding->limit) continue;
                for (auto j : binding->charge->positions) {
                    const auto amount = remaining(*binding, j);
                    CM_CHECK(amount > 0 && amount <= profile(binding->phase).demands[j].amount,
                             "invalid partial service balance");
                }
            }
        }
    }

    std::optional<End> admit(const Key& key) {
        const auto g = key.second;
        const auto& group = index.groups[g];
        auto exchange = index.shape.exchange[g];
        CM_CHECK(!exchange || !absent[*exchange]);
        if (auto d = slots.shortage(g)) {
            if (slots.stall(key, *d))
                for (auto p : group.members) emit(Event::wait_slot, p);
            return {};
        }
        // An exchange admits atomically. Rank order picks the first failure, phase order commits.
        for (auto p : group.rank_order()) {
            const auto r = graph.phases[p].rank;
            const auto live = state.ranks[r].live_bytes, capacity = graph.ranks[r].capacity_bytes;
            CM_CHECK(head(p) && !missing(p) && live <= capacity);
            CM_CHECK(phases[p] == (index.shape.reg[r] == p ? PhaseState::pending : PhaseState::ready));
            if (!fits(p, capacity - live)) {
                check_active_work();
                Big add = profile(p).workspace_bytes;
                for (const auto& [a, _] : index.local[p].touch)
                    if (!held[a]) add += graph.allocations[a].bytes;
                return End{Status::out_of_memory, {}, peaks(), oom(state.now_ns, r, g, live, add, capacity)};
            }
        }
        slots.grant(g);
        for (auto p : group.members) start(p);
        if (exchange) state.ready_endpoints[*exchange].clear();
        return {};
    }

    void finish(Index p) {
        CM_CHECK(phases[p] == PhaseState::serving && !left[p] && head(p));
        const auto& local = index.local[p];
        auto& rank = state.ranks[graph.phases[p].rank];
        for (Index i = 0; i < local.layout->slots; ++i) {
            auto& binding = bindings[local.binding + i];
            const auto& charge = *binding.charge;
            release(binding);
            slots.change(charge.resource, charge.amount, true);
            emit(Event::slot_free, p, charge.resource, charge.amount);
        }
        if (const auto bytes = profile(p).workspace_bytes) {
            CM_CHECK(rank.live_bytes >= bytes);
            rank.live_bytes -= bytes;
            emit(Event::workspace_free, p, 0, bytes);
        }
        for (const auto& [a, count] : local.touch) {
            auto& uses = rank.remaining_uses[index.block[a]];
            CM_CHECK(held[a] && uses >= count);
            uses -= count;
            const auto& block = graph.allocations[a];
            if (uses || block.persistent) continue;
            held[a] = false;
            CM_CHECK(rank.live_bytes >= block.bytes);
            rank.live_bytes -= block.bytes;
            if (block.bytes) emit(Event::free, p, a, block.bytes);
        }
        phases[p] = PhaseState::done;
        ++completed;
        emit(Event::done, p);
        const auto& stream = spec.streams[spec.stream[p]];
        auto cursor = ++rank.stream_cursors[stream.local];
        if (cursor < stream.fifo.size()) changed.push_back(stream.fifo[cursor]);
        for (const auto& edge : spec.succ[p]) {
            auto& count = missing(edge.phase);
            CM_CHECK(count > 0);
            if (--count == 0) changed.push_back(edge.phase);
        }
    }

    // Settle only the old members before changing their count.
    void settle(Index u) {
        auto& service = services[u];
        const auto n = service.active.size();
        if (n && service.settled != state.now_ns) {
            auto& widths = stats.widths;
            auto elapsed = widths.term(state.now_ns - service.settled);
            auto served = widths.term(graph.resources[u].capacity * elapsed);
            service.share += widths.term(served / n);
            widths.observe(service.share);
        }
        service.settled = state.now_ns;
    }

    void rate(Index u, Index p) {
        const auto n = services[u].active.size();
        emit(Event::rate, p, u, n ? graph.resources[u].capacity / n : Exact(0));
        if (!services[u].dirty) dirty.push_back(u);
        services[u].dirty = true;
    }

    void launch_due() {
        finished.clear();
        while (!launch.empty() && launch.top().first == state.now_ns) {
            const Index p = launch.top().second;
            launch.pop();
            CM_CHECK(phases[p] == PhaseState::launching);
            emit(Event::launch_end, p);
            phases[p] = PhaseState::serving;
            const auto& local = index.local[p];
            const auto& layout = *local.layout;
            for (Index j = layout.slots; j < layout.charges.size(); ++j) {
                auto& binding = bindings[local.binding + j];
                const auto& demand = *binding.charge;
                const Index u = demand.resource;
                settle(u);
                binding.limit = services[u].share + demand.amount;
                stats.widths.observe(*binding.limit);
                services[u].limits.push(&binding);
                activate(binding);
                emit(Event::join, p, u, demand.amount);
                rate(u, p);
            }
            if (!left[p]) finished.push_back(p);
        }
        for (Index p : finished) finish(p);
    }

    void expire_services() {
        departures.clear();
        affected.clear();
        finished.clear();
        while (!due.empty() && due.begin()->first == state.now_ns) {
            const auto u = due.begin()->second;
            affected.push_back(u);
            auto& service = services[u];
            service.deadline.reset();
            due.erase(due.begin());
            settle(u);
            auto& heap = service.limits;
            CM_CHECK(!heap.empty() && *heap.top()->limit == service.share);
            while (!heap.empty() && *heap.top()->limit == service.share) {
                departures.push_back(heap.top());
                heap.pop();
            }
        }
        std::sort(departures.begin(), departures.end(), [](const Binding* a, const Binding* b) {
            return std::tie(a->phase, a->charge->resource) < std::tie(b->phase, b->charge->resource);
        });
        for (auto* binding : departures) {
            const auto p = binding->phase, u = binding->charge->resource;
            release(*binding);
            ++services[u].departed;
            binding->limit.reset();
            emit(Event::leave, p, u, binding->charge->amount);
            rate(u, p);
            CM_CHECK(left[p]);
            if (--left[p] == 0) finished.push_back(p);
        }
        for (auto u : affected) {
            auto& service = services[u];
            CM_CHECK(service.active.size() == service.limits.size());
            if (service.departed < service.active.size()) continue;
            // A common translation preserves the heap order. Charge each visit to one departure.
            for (auto* binding : service.active) {
                CM_CHECK(*binding->limit > service.share);
                binding->limit = Exact(*binding->limit - service.share);
                stats.widths.observe(*binding->limit);
                ++stats.rebased;
            }
            service.departed = 0;
            service.share = Exact(0);
        }
        for (auto p : finished) finish(p);
    }

    void deadlines() {
        for (auto u : dirty) {
            auto& service = services[u];
            service.dirty = false;
            if (service.deadline) due.erase(*service.deadline);
            service.deadline.reset();
            if (service.active.empty()) continue;
            auto& widths = stats.widths;
            Exact remaining = widths.term(*service.limits.top()->limit - service.share);
            CM_CHECK(remaining > 0 && service.settled == state.now_ns);
            auto work = widths.term(remaining * service.active.size());
            auto delay = widths.term(work / graph.resources[u].capacity);
            service.deadline = due.emplace(state.now_ns + delay, u).first;
            widths.observe((*service.deadline)->first);
        }
        dirty.clear();
    }

    End complete() const {
        CM_CHECK(launch.empty() && due.empty());
        slots.check_complete();
        for (const auto& stream : spec.streams)
            CM_CHECK(state.ranks[stream.rank].stream_cursors[stream.local] == stream.fifo.size());
        for (Index e = 0; e < absent.size(); ++e)
            CM_CHECK(!absent[e] && state.ready_endpoints[e].empty());
        for (const auto& service : services) CM_CHECK(service.active.empty() && service.limits.empty());
        std::vector<Bytes> live(graph.ranks.size());
        for (Index a = 0; a < held.size(); ++a) {
            const auto& block = graph.allocations[a];
            CM_CHECK(held[a] == (block.persistent && index.uses[a] > 0));
            CM_CHECK(!state.ranks[block.rank].remaining_uses[index.block[a]]);
            if (held[a]) live[block.rank] += block.bytes;
        }
        for (Index r = 0; r < live.size(); ++r) CM_CHECK(live[r] == state.ranks[r].live_bytes);
        if (state.now_ns == 0) return incomplete("incomplete zero");
        return {Status::feasible, state.now_ns, peaks(), {}};
    }

    End stopped();
    End run() {
        for (const auto& reg : index.shape.reg) {
            if (!reg) continue;
            if (auto failure = admit({0, *reg})) return std::move(*failure);
            launch_due();
        }
        for (const auto& stream : spec.streams) {
            auto cursor = state.ranks[stream.rank].stream_cursors[stream.local];
            if (cursor < stream.fifo.size()) changed.push_back(stream.fifo[cursor]);
        }
        while (true) {
            expire_services();
            while (true) {
                launch_due();
                publish();
                auto key = slots.pop(sink);
                if (!key) break;
                if (auto failure = admit(*key)) return std::move(*failure);
            }
            deadlines();
            if (completed == phases.size()) return complete();
            if (launch.empty() && due.empty()) return stopped();
            const auto& next = due.empty() || (!launch.empty() && launch.top().first < due.begin()->first)
                ? launch.top().first : due.begin()->first;
            CM_CHECK(stats.widths.advances(next, state.now_ns), "non-advancing simulation");
            state.now_ns = next;
        }
    }
};

End Engine::stopped() {
    Index first = phases.size();
    std::vector<Index> ready(index.groups.size()), outstanding(phases.size());
    std::vector<std::vector<Index>> missing_hard(phases.size()), missing_wait(phases.size());
    for (Index p = 0; p < phases.size(); ++p) {
        if (phases[p] == PhaseState::done) continue;
        first = std::min(first, p);
        CM_CHECK(phases[p] == PhaseState::pending || phases[p] == PhaseState::ready);
        for (const auto& edge : spec.succ[p]) {
            ++outstanding[edge.phase];
            if (edge.hard) missing_hard[edge.phase].push_back(p);
            if (edge.wait) missing_wait[edge.phase].push_back(p);
        }
    }
    // Append directly so a failed expansion propagates the original HostLimit.
    auto details = blocked(state.now_ns, first);
    auto append = [&](const char* label, Index value) {
        append_text(details, label);
        append_text(details, std::to_string(value));
    };
    std::vector<std::vector<Index>> by_rank(graph.ranks.size());
    for (Index i = 0; i < spec.streams.size(); ++i) by_rank[spec.streams[i].rank].push_back(i);
    for (const auto& entries : by_rank) {
        for (auto i : entries) {
            const auto& stream = spec.streams[i];
            auto cursor = state.ranks[stream.rank].stream_cursors[stream.local];
            if (cursor == stream.fifo.size()) continue;
            auto p = stream.fifo[cursor];
            const auto g = index.shape.root[p];
            const bool reached = missing_hard[p].empty() && missing_wait[p].empty();
            CM_CHECK(outstanding[p] == missing(p) && reached == (phases[p] == PhaseState::ready));
            if (reached) ++ready[g];
            append("\nrank ", stream.rank);
            append(" stream ", stream.label);
            append(" head ", p);
            append(" group ", g);
            append_text(details, " predecessors");
            for (auto parent : missing_hard[p]) append(" ", parent);
            append_text(details, " waits");
            for (auto parent : missing_wait[p]) append(" ", parent);
            if (auto e = index.shape.exchange[p]) {
                CM_CHECK(reached == arrived[*e][index.endpoint[p]]);
                append(" exchange ", *e);
            }
        }
    }
    for (Index e = 0; e < absent.size(); ++e) {
        if (!absent[e]) continue;
        append("\nexchange ", e);
        append_text(details, " missing");
        const auto& row = graph.exchanges[e];
        for (Index j = 0; j < row.endpoints.size(); ++j)
            if (!arrived[e][j]) append(" ", row.endpoints[j]);
    }
    for (Index g = 0; g < ready.size(); ++g) {
        const auto& group = index.groups[g];
        if (!ready[g] || ready[g] != group.members.size()) continue;
        auto shortage = std::find_if(group.need.begin(), group.need.end(), [&](const auto& entry) {
            return entry.second > slots.free(entry.first);
        });
        CM_CHECK(shortage != group.need.end(), "eligible group stalled ", g);
        const auto& [u, amount] = *shortage;
        append("\ngroup ", g);
        append(" resource ", u);
        append_text(details, " needs ");
        append_text(details, amount.str());
        append_text(details, " free ");
        append_text(details, slots.free(u).str());
    }
    return {Status::blocked, {}, peaks(), std::move(details)};
}

}  // namespace

// Fixed-size state known before dispatch. Variable heaps, arithmetic limbs and
// container growth remain subject to the allocator's per-allocation checks.
Bytes workspace_bytes(const Spec& spec) {
    const auto& index = *spec.index;
    const auto& graph = *index.source;
    auto bytes = Slots::workspace(index);
    bytes = host_bytes(graph.phases.size(), sizeof(PhaseState) + 2 * sizeof(Index), bytes);
    bytes = host_bytes(graph.ranks.size(), sizeof(RankState), bytes);
    bytes = host_bytes(graph.allocations.size(), sizeof(Index), bytes);
    bytes = host_bytes(graph.resources.size(), sizeof(Service) + sizeof(std::vector<Index>), bytes);
    bytes = host_bytes(graph.exchanges.size(),
                       sizeof(std::vector<Index>) + sizeof(std::vector<bool>) + sizeof(Index), bytes);
    bytes = host_bytes(spec.streams.size(), sizeof(Index), bytes);
    bytes = host_bytes(index.bindings, sizeof(Binding), bytes);
    return host_bytes(index.demands, sizeof(Exact), bytes);
}

End execute(const Plan& plan, const Prepared& prepared, Sink& sink, Counters& stats) {
    if (!prepared.spec) return incomplete(prepared.issue);
    sink.set_bound(prepared.spec->index->max_events);
    return Engine(plan, *prepared.spec, sink, stats).run();
}

}  // namespace costmodel::simulation
