#include "simulation/sequence.hpp"
#include "records/result.hpp"
#include "simulation/observations.hpp"
#include "records/projection.hpp"

#include <queue>

namespace costmodel::sim {
namespace {

struct End { bool stalled = false; };

using records::Kind;

class Executor final : public Physics, private IdealVersions, private PortIndex {
    Budget& budget;
    Input& input;
    const columns::Plan& plan;
    const columns::BaseRows& base;
    records::Writer writer;
    Projection projection;
    Observations log;
    Stop callback;
    Totals totals;
    std::priority_queue<Pair, Pairs, std::greater<>> gaps;

    // Ideal pools need just an allocation generation and a registration
    // ordinal per owner. Nonideal pools keep their block and alias tables.
    columns::Dense generation, registration;
    Id allocated = 0, registrations = 0;
    Pairs retiring;
    std::vector<Attempt> frames;
    std::map<Id, Id> signal_timers;
    std::vector<RequestOrder> ready;
    std::map<Id, std::pair<Id, Ids>> user_timers;
    std::map<Pair, Id> pool_limits;
    std::map<Id, Allocation> storage;
    std::map<Id, std::vector<Line>>& cache;
    std::map<Id, std::set<Id>> host_waiters, slot_waiters;
    std::map<Id, Admission> host_wait;
    std::set<Id> pending_host;
    std::map<Id, Claim> claims;
    std::map<Id, Id> tails;
    std::map<Id, Ids> edges;
    LinesByDevice used_lanes;
    std::set<Id> threads, leases, persistent;
    Id resident = 0;
    std::pmr::vector<Id> held{&input.launch_memory};
    Ids edge_order;
    std::vector<Block> allocations;
    std::vector<std::pair<MemorySnapshot, Ids>> deferred;
    std::map<Pair, Value> scalars;
    const Slots& limits;
    Id oldest = 0, count = 0, peak = 0;
    Id admitting = NO_ID, checkpoint_at = 0;
    bool advancing = false, stopped = false;
    const bool detail, account, compressed;
    std::map<Id, std::pair<Progress, Demands>> paused_prices;
    std::optional<Admission> pending_reservation;
    std::vector<std::pair<Notice, Exact>> estimates;
    const Id resident_limit, events_limit, time_limit;
    Waits waits_view() const { return {edge_order,edges,pending_host}; }

    Launch& state(Id row) {
        auto& entries = input.frontier;
        auto [it,added] = entries.try_emplace(row);
        if (added) input.launch(row,it->second);
        return it->second;
    }
    Ids active_rows(bool cancelling=false) const {
        Ids rows;
        rows.reserve(resident);
        for (auto& [row,job] : input.frontier)
            if (job.registered != NO_ID) rows.push_back(row);
        if (cancelling && input.stage_totals)
            std::ranges::sort(rows,{},[&](Id row){ return input.cancellation_order(row); });
        else
            std::sort(rows.begin(), rows.end());
        return rows;
    }
    void visit_consumers(Id signal) override {
        Id source = input.producer(signal);
        if (source == NO_ID) return;
        Id frame = input.frame_of(source);
        for (Id i : plan.successors(input.index(source))) {
            Id target = input.id(frame,i);
            if (deps.rows.active[target])
                deps.indexed(target,signal,input.frontier.at(target).ports);
        }
    }
    bool before(Id a, Id b) const override {
        return records::less(input.port(a),input.port(b));
    }
    bool complete(Id row) const {
        return input.frame_of(row) < oldest || deps.published(input.completion(row));
    }
    bool issued(Id row) const {
        if (complete(row)) return true;
        auto it = input.frontier.find(row);
        return it != input.frontier.end() && it->second.issued;
    }
    bool started(Id row) const {
        if (complete(row)) return true;
        auto it = input.frontier.find(row);
        return it != input.frontier.end() && it->second.start != NO_ID;
    }

    void journal(Kind kind, Id row, Id signal = NO_ID) {
        auto mode = input.meta.recording.journal;
        if (mode == JournalMode::none) return;
        if (mode == JournalMode::legacy) writer.journal(clock.now, input.index(row), kind);
        else {
            auto key = input.sequence.frame(input.frame_of(row));
            auto instance = input.plan.instance(input.sequence.index,key,input.index(row));
            std::optional<Id> output;
            if (signal != NO_ID) output = input.output_port(row,signal);
            writer.journal(clock.now,Signal{instance,output},kind);
        }
    }
    template<class... T>
    void emit(std::string_view kind, Id row, const T&... values) {
        if (kind == "register") journal(Kind::registration,row);
        else if (kind == "submit") journal(Kind::submit,row);
        else if (kind == "submitted") journal(Kind::submitted,row);
        else if (kind == "ready") journal(Kind::ready,row);
        else if (kind == "start") journal(Kind::start,row);
        else if (kind == "phase") journal(Kind::phase,row);
        else if (kind == "finish") journal(Kind::finish,row);
        else if (kind == "host_block" || kind == "blocked") journal(Kind::blocked,row);
        else if (kind == "transfer") journal(Kind::transfer,row);
        else if (kind == "receive") journal(Kind::receive,row);
        if (detail || account || kind == "memory" || kind == "update" || kind == "post" ||
                kind == "timer" || kind == "trim")
            projection.emit(clock.now,kind,row,values...);
    }
    [[noreturn]] void halt(const char* reason, Id row, Id value = NO_ID) {
        projection.halt(clock.now,reason,row,value);
        throw End{};
    }
    void check(Id error, Id row) {
        if (error != NO_ID) halt("input", row, error);
    }
    Id host(Id row) const { return row+input.size(); }
    Id lease(Id row) const { return row+2*input.size(); }
    void discard_released() {
        std::erase_if(held, [&](Id owner) {
            if (owner >= 2*input.size()) return !leases.contains(owner-2*input.size());
            if (owner >= input.size()) return !arbiter.held(owner);
            if (arbiter.held(owner) && !leases.contains(owner)) return false;
            if (!flights().contains(owner)) return true;
            auto& flight = flights().at(owner);
            return !flight.active && flight.index+1 >= flight.task.steps.size();
        });
    }
    void remember_owner(Id owner) {
        // Host stalls and rollback need the original acquisition order even
        // without diagnostics. Compact stale entries before a growth once
        // live launches and leases occupy less than a quarter of the buffer.
        if (held.size()==held.capacity() && held.size()/4 > resident + leases.size())
            discard_released();
        held.push_back(owner);
    }
    Ids current() {
        discard_released();
        Ids owners(held.begin(),held.end());
        if (admitting != NO_ID && arbiter.held(admitting) && !std::ranges::count(owners, admitting))
            owners.push_back(admitting);
        return owners;
    }
    Slots available() const {
        Slots slots;
        for (auto [id, limit] : limits) slots.emplace(id, arbiter.free(id));
        return slots;
    }
    void memory_change(MemorySnapshot& snap) {
        if (advancing) deferred.emplace_back(std::move(snap), current());
        else emit("memory", NO_ID, snap, current());
    }
    void flush_memory() {
        for (auto& [snapshot, owners] : deferred) emit("memory", NO_ID, snapshot, owners);
        deferred.clear();
        advancing = false;
    }
    void flush_allocations() {
        for (auto& block : allocations) emit("allocate", NO_ID, block);
        allocations.clear();
    }
    void schedule(Id key, Id delay) {
        if (delay) {
            timer(key, add(clock.now, delay));
            if (!input.meta.empty_boundary) signal_timers[key] = clock.now+delay;
        } else {
            if (input.submission(key)==NO_ID) deps.publish(clock.now, {&key, 1});
            on_timer(key);
        }
    }

    void expand() {
        Id f = count++;
        auto& frame = frames[f];
        input.attempt(f,frame);
        for (auto& queue : frame.queues) threads.insert(queue.thread);
        emit("update", f);
        if (!f && !input.initial.empty()) {
            auto result = arbiter.memory.reserve_group(input.initial);
            if (result.status != "START") {
                auto target = std::ranges::find(input.initial,result.location,&MemoryRequest::location);
                // Initial reservations precede all launches. After rollback
                // there is no earlier holder that can unblock this request.
                if (result.status == "WAIT" && result.holders.empty()) result.status = "FAILED";
                projection.initial_error(clock.now,result,target->storage);
                throw End{};
            }
            track(result,input.initial);
            flush_allocations();
        }
        emit("post", f);
        for (const auto& item : frame.timers) {
            user_timers[item.signal] = {f,item.trim};
            schedule(item.signal,item.delay);
        }
        for (Id row : frame.skipped) {
            deps.publish(clock.now,state(row).task.outputs);
            input.frontier.erase(row);
        }
        checkpoint("update", f);
    }
    Ids& edge(Id row) {
        if (!edges.contains(row)) edge_order.push_back(row);
        return edges[row];
    }
    void clear_edges() {
        if (waits().empty()) {
            edges.clear();
            edge_order.clear();
            pending_host.clear();
        }
    }
public:
    void check_run_budget(bool final) {
        if (input.budget_exhausted && input.budget_exhausted(final)) {
            projection.budget_failure(input.wall_seconds,input.rss_bytes);
            throw End{};
        }
    }
    bool running() override {
        if (starts >= checkpoint_at) {
            budget.check("simulation.running");
            check_run_budget(false);
            checkpoint_at = starts + 2048;
        }
        clear_edges();
        return !stopped && oldest < count;
    }
    bool terminal() {
        auto& frame = frames[count-1];
        return std::ranges::all_of(frame.terminals, [&](Id s) { return deps.published(s); });
    }
    bool stop() override {
        if (input.sequence.drain || count != frames.size() || !terminal()) return false;
        boundary();
        return true;
    }

    Ids missing(Id row) {
        auto& job = state(row);
        auto& frame = frames[job.frame];
        Ids result;
        if (input.local && !input.meta.multi) return result;
        check(job.profile->host_error,row);
        for (Id parent : job.host) if (!issued(parent)) result.push_back(parent);
        for (auto [parent, key] : job.gates) if (!deps.published(key)) result.push_back(parent);
        if (job.cursor != NO_ID) {
            Id cursor = frame.cursors[{job.task.rank, job.cursor}];
            if (job.serial != cursor) {
                for (auto& [i,p] : input.frontier) {
                    if (p.frame == job.frame && p.cursor == job.cursor && p.serial == cursor &&
                        p.task.rank == job.task.rank) result.push_back(i);
                }
            }
        }
        for (Id signal : job.host_timers) if (!deps.published(signal)) result.push_back(signal);
        return result;
    }
    bool safe(Id row) {
        auto& root = state(row);
        if (input.fixed || (limits.contains(root.slot) && !arbiter.free(root.slot))) return true;
        Jobs held_rows{row};
        for (auto& [id, job] : input.frontier)
            if (job.registered != NO_ID && job.start == NO_ID) held_rows.insert(id);
        Feasibility graph;
        graph.limits = limits;
        Ids stack(held_rows.begin(), held_rows.end());
        while (!stack.empty()) {
            Id id = stack.back();
            stack.pop_back();
            if (graph.jobs.contains(id)) continue;
            auto& item = state(id);
            auto& job = graph.jobs[id];
            job.slot = item.slot;
            job.group = item.group.empty() ? id : item.group.front();
            for (Id peer : item.group) if (!graph.jobs.contains(peer)) stack.push_back(peer);
            auto add_parent = [&](Id p) {
                if (!started(p)) job.dependencies.insert(p);
            };
            for (Id p : item.parents) add_parent(p);
            Id tail = item.registered != NO_ID ? item.tail : tails.contains(item.lane) ? tails[item.lane] : NO_ID;
            if (tail != NO_ID && input.frame_of(tail) != item.frame) add_parent(tail);
            if (!held_rows.contains(id)) {
                for (Id parent : item.host) if (!issued(parent)) job.host.insert(parent);
                for (auto [parent, signal] : item.gates)
                    if (!started(parent)) job.gates.insert(parent);
                job.dependencies.insert(job.gates.begin(), job.gates.end());
            }
            stack.insert(stack.end(), job.dependencies.begin(), job.dependencies.end());
            stack.insert(stack.end(), job.host.begin(), job.host.end());
        }
        return graph.can_release(budget, held_rows);
    }
    Ids pending(Id row) {
        Ids result;
        auto peers = group(row);
        if (peers.empty()) peers = {&row, 1};
        for (Id peer : peers) {
            if (peer != row && !issued(peer) && !missing(peer).empty()) result.push_back(peer);
            for (Id parent : state(peer).parents) if (!complete(parent)) result.push_back(parent);
        }
        return result;
    }
    Id select(Id f, Queue& queue) {
        Id deferred = NO_ID;
        for (Id i = queue.cursor; i < queue.order.size(); ++i) {
            Id row = input.id(f,queue.order[i]);
            if (issued(row)) continue;
            auto& job = state(row);
            auto need = missing(row);
            if (need.empty() && safe(row)) {
                if (!input.fixed && limits.contains(job.slot) && !arbiter.free(job.slot) && limits.at(job.slot)) {
                    if (deferred == NO_ID) deferred = row;
                    continue;
                }
                return row;
            }
            if (input.local && !need.empty()) host_waiters[need.front()].insert(queue.thread);
            edge(row) = need.empty() ? pending(row) : need;
            if (input.fixed) break;
        }
        return deferred;
    }
    void head(Id f, Queue& queue) {
        if (queue.busy || queue.cursor == queue.order.size()) return;
        Id row;
        if (input.local && input.fixed && !input.meta.multi && frames.size() == 1) {
            row = input.id(f,queue.order[queue.cursor]);
        } else {
            row = select(f,queue);
            if (row == NO_ID) return;
        }
        auto& job = state(row);
        if (job.qualified == NO_ID) job.qualified = clock.now;
        // Full private depths block in issuer order, before arbitration of
        // available resources. The same head records this wait only once.
        if (input.stage_totals && !input.meta.multi && limits.contains(job.slot) &&
                limits.at(job.slot) && !arbiter.free(job.slot)) {
            if (!std::exchange(job.host_blocked,true)) {
                journal(Kind::blocked,row);
                if (log) log.line(clock.now,"host_block",row,job.task.rank);
            }
            return;
        }
        ready.push_back({row,job.qualified,job.task.rank,job.task.member,job.task.priority});
    }
    bool submit() override {
        if (threads.empty()) return false;
        ready.clear();
        if (input.local && count-oldest == 1) {
            auto& frame = frames[oldest];
            auto pending = std::exchange(threads,{});
            for (Id thread : pending) {
                auto it = frame.by_issuer.find(thread);
                if (it != frame.by_issuer.end()) head(oldest, frame.queues[it->second]);
            }
        } else {
            threads.clear();
            std::set<Id> occupied;
            for (Id f = oldest; f < count; ++f) {
                auto& frame = frames[f];
                for (auto& queue : frame.queues) {
                    while (queue.cursor < queue.order.size() && issued(input.id(f,queue.order[queue.cursor])))
                        ++queue.cursor;
                    if (queue.cursor == queue.order.size() || !occupied.insert(queue.thread).second) continue;
                    head(f,queue);
                }
            }
        }
        std::sort(ready.begin(), ready.end());
        bool changed = false;
        for (auto& order : ready) {
            auto row = order.key;
            auto& job = state(row);
            if (changed && !safe(row)) {
                threads.insert(job.thread);
                continue;
            }
            auto result = arbiter.admit(Request{host(row), {{job.slot, 1}}}, clock.now);
            if (!result.started()) {
                if (result.status != "WAIT") throw Halt{result.status, result.reason, row, result};
                if (!host_wait.contains(row) || host_wait[row].owners != result.owners)
                    emit("host_block", row, result);
                if (log && !host_wait.contains(row)) log.line(clock.now,"host_block",row,job.task.rank);
                host_wait[row] = result;
                pending_host.insert(row);
                if (input.meta.multi) slot_waiters[job.slot].insert(job.thread);
                continue;
            }
            pending_host.erase(row);
            remember_owner(host(row));
            if (resident+1 > resident_limit) halt("resident", row, resident+1);
            job.registered = registrations++;
            peak = std::max(peak, ++resident);

            Id tail = !input.meta.empty_boundary && tails.contains(job.lane) ? tails.at(job.lane) : NO_ID;
            input.attach(job,tail);
            if (input.static_edges) deps.join(row);
            else deps.join(row,row,job.ports);
            if (detail) {
                auto& b = writer.draft();
                std::vector<Value> labels;
                for (Id tag : job.profile->activity) labels.push_back(b.text(input.tags.at(tag)));
                writer.activity(input.execution(b,row),b.tuple(labels));
            }
            if (log) {
                log.line(clock.now,"host_acquire",row,job.task.rank,job.task.priority,job.qualified);
                if (input.static_edges) log.join(clock.now,row,plan,deps);
                log.line(clock.now,"register",row);
                for (auto wake : deps.immediate) log.line(clock.now,"wake",wake.row);
                log.line(clock.now,"submit",row,job.qualified,job.cost,input.symbol(job.thread).number());
            }
            auto& frame = frames[job.frame];
            Id position = input.meta.multi ? frame.by_thread[{job.task.rank, job.thread}] : frame.positions[job.task.rank];
            emit("register", row, position, job.tail);
            for (const auto& wake : deps.immediate) emit("immediate", row, wake.port, wake.signal);
            emit("submit", row, job.qualified, job.cost);
            frame.queues[frame.by_issuer.at(job.thread)].busy = true;
            schedule(job.submitted, job.cost);
            checkpoint("expand", row);
            changed = true;
        }
        return changed;
    }
    void on_timer(Id key) override {
        signal_timers.erase(key);
        if (key == input.cancel_signal) halt("cancelled", NO_ID, clock.now);
        if (Id row = input.submission(key); row != NO_ID) {
            auto& job = state(row);
            auto& frame = frames[job.frame];
            auto& queue = frame.queues[frame.by_issuer.at(job.thread)];
            queue.busy = false;
            job.issued = true;
            if (input.fixed && input.id(job.frame,queue.order[queue.cursor]) == row) ++queue.cursor;
            deps.submitted(row);
            deps.forget(job.submitted);
            threads.insert(job.thread);
            ++frame.positions[job.task.rank];
            if (input.meta.multi) {
                ++frame.by_thread[{job.task.rank, job.thread}];
                threads.merge(host_waiters[row]);
                host_waiters.erase(row);
            }
            if (!input.meta.empty_boundary) {
                if (job.tail != NO_ID && input.frame_of(job.tail) < oldest)
                    deps.forget(input.completion(job.tail));
                tails[job.lane] = row;
            }
            if (job.cursor != NO_ID && job.group.empty()) ++frame.cursors[{job.task.rank, job.cursor}];
            if (log) log.line(clock.now,"submitted",row,input.symbol(job.thread).number());
            emit("submitted", row);
        } else if (user_timers.contains(key)) {
            emit("timer", key);
            auto& [frame, trim] = user_timers.at(key);
            if (!trim.empty())
                emit("trim", key, arbiter.memory.trim(trim[0], trim[1], trim[2], clock.now));
            user_timers.erase(key);
        }
    }


    struct Peak {
        Id total = 0, time = 0, generation = 0, owner = NO_ID;
    };
    std::map<Id,Peak> ideal_peaks;
    bool live(Id row) const override { return generation[row] != 0; }

    Allocation identity(Id row) const {
        Id version = generation[row];
        return {base.peer(row), input.memory_domain(), input.memory_pool(), version-1, 0, version};
    }

    // The reverse read slice is in consumer ordinal order. Repeated operand
    // ports share one completion, and a control edge never retains a block.
    template<class F>
    void each_access(Id row, F visit) const {
        if (base.persistent(row)) return;
        visit(row);
        Id prior = NO_ID;
        for (Id reader : base.graph.readers(row)) {
            if (reader != prior && reader != row) visit(reader);
            prior = reader;
        }
    }

    Block materialize(Id row, const Allocation& id) const {
        auto req = input.direct(row);
        Block block{id, req.size, req.size, row, req.kind, {}, req.owner, NO_ID, false};
        each_access(row, [&](Id signal) {
            if (!deps.published(signal)) block.accesses.push_back(signal);
        });
        std::ranges::sort(block.accesses);
        return block;
    }

    void describe_block(MemorySnapshot& snap, Id row, const Allocation& id) const override {
        make_room(snap.blocks, budget, "memory.snapshot");
        make_room(snap.segments, budget, "memory.snapshot");
        budget.check("memory.snapshot", columns::product(add(base.graph.readers(row).size(), 1), sizeof(Id)));
        snap.blocks.push_back(materialize(row, id));
        snap.segments.push_back({id.segment, id.pool, base.slots(row), {}});
    }

    void describe_live(MemorySnapshot& snap) const override {
        if (snap.domain != input.memory_domain()) return;
        for (Id row = 0; row < plan.size(); ++row)
            if (live(row) && base.peer(row) == snap.device) describe_block(snap, row, identity(row));
    }

    void track(const Reservation& result, std::span<const MemoryRequest> requests) override {
        if (!input.ideal_versions) {
            Physics::track(result,requests);
            return;
        }
        require(result.allocations.size() == requests.size(), "static reservation count");
        for (size_t i = 0; i < requests.size(); ++i) {
            Id row = requests[i].storage;
            const auto& id = result.allocations[i];
            generation.set(row, id.generation);
            registration.set(row, ++allocated);
            require(id == identity(row), "static allocation order");
            Id count = 0;
            each_access(row, [&](Id signal) {
                require(!deps.published(signal), "access precedes its allocation");
                ++count;
            });
            deps.rows.remaining.set(row, count);
            // A transaction is published once per domain. Its allocations
            // are ordered by location, so the last one owns the committed
            // generation. An equal total retains the earlier peak.
            if (i+1 == requests.size() || result.allocations[i+1].device != id.device) {
                auto& peak = ideal_peaks.at(id.device);
                Id total = arbiter.memory.peak(id.device,id.domain);
                if (total > peak.total) peak = {total,clock.now,id.generation,admitting};
            }
            if (log) log.allocate(clock.now, materialize(row, id));
        }
    }

    void released(Id signal) override {
        if (!input.ideal_versions || signal >= plan.size()) return;
        retiring.clear();
        auto enqueue = [&](Id row) {
            if (deps.rows.remaining[row]) {
                make_room(retiring, budget, "memory.read_prefix");
                retiring.emplace_back(registration[row], row);
            }
        };
        enqueue(signal);
        auto parents = base.graph.parents(signal);
        for (Id i = 0; i < base.graph.reads()[signal]; ++i) enqueue(parents[i]);
        if (retiring.size() > 1) std::ranges::sort(retiring);
        Id previous = NO_ID;
        for (auto [order, row] : retiring) {
            if (row == previous) continue;
            previous = row;
            Id count = deps.rows.remaining[row]-1;
            deps.rows.remaining.set(row, count);
            if (count && !log) continue;
            auto id = identity(row);
            if (!count) {
                arbiter.memory.release_ideal(id, base.slots(row));
                generation.set(row, 0);
            }
            if (log) log.retire(clock.now, id, signal, count, false, !count);
        }
    }


    [[noreturn]] void binding_error(Id row, std::string_view reason, Value actual, Value required) {
        projection.binding_error(clock.now,reason,row,actual,required);
        throw End{};
    }

    bool resolved(Id row) {
        const auto& launch = state(row);
        if (launch.profile->missing) return false;
        auto checked = launch.profile->inputs;
        for (Id j = 0; j < checked.size(); ++j) {
            auto expression = checked.item(j);
            Id producer = input.id(launch.frame,expression.item(0).number());
            auto value = scalars.find({producer,expression.item(1).id});
            if (value == scalars.end()) return false;
            if (value->second != expression.item(2))
                binding_error(row,"rebinding",value->second,expression.item(2));
        }
        return launch.task.receive == NO_ID || launch.task.channel ||
               messages.sent_already(launch.task.receive);
    }

    bool bind(Id row) override {
        auto& launch = state(row);
        if (launch.bound) return true;
        if (!resolved(row)) {
            auto inputs = launch.profile->inputs;
            Ids missing;
            for (Id j = 0; j < inputs.size(); ++j) {
                auto expression = inputs.item(j);
                Id producer = input.id(launch.frame,expression.item(0).number());
                if (!scalars.contains({producer,expression.item(1).id})) missing.push_back(producer);
            }
            if (!missing.empty()) edge(row) = std::move(missing);
            return false;
        }
        check(launch.profile->bind_error,row);
        launch.bound = true;
        emit("bind", row);
        for (Id id : launch.unretain) {
            if (!storage.contains(id)) continue;
            auto aid = storage.at(id);
            if (arbiter.memory.cancel(aid, clock.now, launch.task.outputs.back())) invalidate(aid);
            emit("unretain", row, aid);
        }
        return true;
    }

    std::span<const Id> group(Id row) override { return state(row).group; }
    const Fetch* fetch(Id row) override {
        auto& fetch = state(row).fetch;
        return fetch ? &*fetch : nullptr;
    }
    Id resource_order(Resource resource) override {
        return input.resource_order.at(resource);
    }
    Task describe(Id row) override {
        const auto& launch = state(row);
        const auto& profile = *launch.profile;
        check(profile.request_error,row);
        Task task = launch.task;
        task.slots = profile.slots;
        task.grid = profile.grid;
        task.activity = profile.activity;
        if (input.ideal_versions) return task;
        std::erase_if(task.memory, [&](auto& request) {
            if (storage.contains(request.storage)) return true;
            std::erase_if(request.accesses, [&](Id signal) {
                auto i = input.frontier.find(signal-input.completion(0));
                if (i == input.frontier.end()) return false;
                const auto& reader = i->second;
                return reader.bound && std::ranges::count(reader.unretain,request.storage);
            });
            if (request.accesses.empty() && !request.owner) request.accesses.push_back(task.outputs.back());
            return false;
        });
        return task;
    }

    void publish_values(Id row, Launch& launch) {
        auto& service = *launch.profile;
        check(service.publish_error,row);
        auto publications = service.publications;
        for (Id j = 0; j < publications.size(); ++j) {
            auto symbol = publications.key(j);
            auto value = publications.item(j);
            Id signal = launch.task.outputs.front();
            if (input.publication(signal) != row || !deps.published(signal))
                binding_error(row,"unpublished",symbol,input.signal(writer.draft(),signal));
            auto forwarded = service.fields.get("forwarded");
            for (Id k = 0; k < forwarded.size(); ++k) {
                if (forwarded.key(k) != symbol) continue;
                Id source = input.id(launch.frame,forwarded.item(k).number());
                auto prior = scalars.find({source,symbol.id});
                if (prior == scalars.end())
                    binding_error(row,"unpublished",symbol,input.execution(writer.draft(),source));
                value = prior->second;
            }
            auto [it,added] = scalars.emplace(Pair{row,symbol.id},value);
            if (!added && it->second != value) binding_error(row,"rebinding",value,it->second);
        }
    }

    std::map<std::tuple<Id,Id,Id>,Id> owners;
    void configure(Request& request, std::span<const Task> tasks) override {
        if (tasks.size() > 1 && !state(request.key).profile->shared.empty()) {
            auto needs = std::exchange(request.slots, state(request.key).profile->shared);
            for (const auto& item : needs) request.claim(item.resource, item.amount);
        }
        for (const auto& task : tasks) {
            auto& job = state(task.row);
            job.trial = request.prefetch;
            if (job.fetch_ready) {
                emit("ready", task.row, job.trial);
                job.fetch_ready = false;
            }
        }
    }
    Guard prefetch(const Request& request) override {
        Guard checks;
        checks.staging_bytes = input.hardware.staging;
        checks.limits = pool_limits;
        Id row = request.key;
        auto peers = group(row);
        if (peers.empty()) peers = {&row, 1};
        for (Id peer : peers) {
            auto& job = state(peer);
            checks.devices.push_back(job.task.rank);
            for (auto& stream : input.streams()[job.task.rank]) {
                for (Id i : stream) {
                    Id candidate = input.id(job.frame,i);
                    if (started(candidate)) continue;
                    auto& item = state(candidate);
                    if (item.fetch ||
                        std::ranges::count(peers, candidate)) continue;
                    auto& probe = checks.probes.emplace_back();
                    probe.request.key = candidate;
                    auto partners = group(candidate);
                    if (partners.empty()) partners = {&candidate, 1};
                    if (partners.size() > 1) probe.request.slots = item.profile->shared;
                    for (Id id : partners) {
                        if (!resolved(id) || state(id).bitmap) {
                            probe.resolved = false;
                            break;
                        }
                        auto task = describe(id);
                        for (auto& slot : task.slots) probe.request.claim(slot.resource, slot.amount);
                        if (task.grid) probe.request.grids.push_back(*task.grid);
                        for (auto& req : task.memory) probe.request.memory.push_back(std::move(req));
                        for (Id p : state(id).parents)
                            if (state(p).task.lease_until == NO_ID) probe.release.push_back(p);
                    }
                    break;
                }
            }
        }
        return checks;
    }
    void before_admit(const Request& request, bool restore) override {
        Id row = request.key;
        auto amount = starts + std::max<size_t>(1, state(row).group.size());
        if (!restore && amount > events_limit) halt("events", row, amount);
        admitting = row;
    }
    void after_start(Id row) override {
        checkpoint("start", row);
    }
    void before_start(Id row) override {
        auto& job = state(row);
        flush_allocations();
        if (pending_reservation) {
            emit("reserve", row, *pending_reservation);
            pending_reservation.reset();
        }
        admitting = NO_ID;
        remember_owner(row);
        if (log) log.line(clock.now,"host_release",row);
        job.start = clock.now;
        arbiter.release(host(row), clock.now);
        threads.insert(job.thread);
        if (input.meta.multi) {
            threads.merge(slot_waiters[job.slot]);
            slot_waiters.erase(job.slot);
        }
        if (job.cursor != NO_ID && !job.group.empty()) ++frames[job.frame].cursors[{job.task.rank, job.cursor}];
        if (!input.static_edges) deps.publish(clock.now, {&job.started, 1});
    }
    void lookup(Task& task, const Admission& decision) override {
        auto& job = state(task.row);
        Id hits = 0, size = 0;
        if (task.grid) {
            auto it = std::ranges::find(decision.placements, task.grid->device, &Placement::device);
            size = it->positions.size();
        }
        if (job.cache) {
            job.lines.clear();
            auto& partition = cache[job.cache->partition];
            for (const auto& access : job.cache->accesses) {
                if (!storage.contains(access.storage)) halt("cache_reference", task.row, access.storage);
                auto& line = job.lines.emplace_back(Line{storage.at(access.storage), access.version, access.offset});
                if (!access.write && std::ranges::find(partition, line) != partition.end()) ++hits;
            }
            if (log) {
                for (Id i = 0; i < job.lines.size(); ++i) {
                    auto& line = job.lines[i];
                    auto& aid = line.allocation;
                    log.line(clock.now, "cache_lookup", task.row, job.cache->partition, i,
                             aid.device, aid.domain, aid.pool, aid.segment, aid.block, aid.generation,
                             line.version, line.offset, std::ranges::count(partition, line));
                }
            }
            emit("cache", task.row, job.lines, partition, hits);
        }
        auto it = job.profile->variants.find({size, hits});
        if (it == job.profile->variants.end()) it = job.profile->variants.find({0, hits});
        require(it != job.profile->variants.end(), "missing service variant");
        auto& variant = it->second;
        emit("service", task.row, variant.index);
        check(variant.error, task.row);
        // The reactor adds synchronization at either end of these steps.
        task.steps.reserve(variant.steps.size() + bool(task.wait) + bool(task.record || task.barrier));
        task.steps = variant.steps;
        for (auto& step : task.steps) {
            step.service.profile.priority = task.priority;
            if (step.service.owner != NO_ID) {
                auto attr = base.field(input.index(task.row),"attrs");
                auto packet = attr.get("index");
                auto token = std::tuple{job.frame,task.rank,packet ? packet.id : NO_ID};
                step.service.owner = owners.try_emplace(token,owners.size()).first->second;
            }
        }
    }
    void invalidate(const Allocation& aid) {
        for (auto& [key, partition] : cache) {
            std::erase_if(partition, [&](const auto& line) {
                if (line.allocation != aid) return false;
                if (log) log.line(clock.now, "cache_invalidate", key, aid.generation, line.version, line.offset);
                return true;
            });
        }
    }
    void finish(Id row) {
        auto& job = state(row);
        if (job.cache) {
            auto& partition = cache[job.cache->partition];
            for (Id i = 0; i < job.lines.size(); ++i) {
                auto& line = job.lines[i];
                std::erase_if(partition, [&](const Line& item) {
                    if (job.cache->accesses[i].write)
                        return line.allocation == item.allocation && line.offset == item.offset;
                    return line == item;
                });
                partition.push_back(line);
                if (partition.size() > job.cache->capacity)
                    partition.erase(partition.begin(), partition.end()-job.cache->capacity);
            }
            if (log) {
                for (const auto& line : partition)
                    log.line(clock.now, "cache_fill", job.cache->partition, line.allocation.generation,
                             line.version, line.offset);
            }
            for (auto& line : job.lines)
                if (!arbiter.memory.block(line.allocation)) invalidate(line.allocation);
        }
        if (job.persistent) for (Id id : persistent) invalidate(storage.at(id));
        for (Id id : job.invalidate) if (storage.contains(id)) invalidate(storage.at(id));
        publish_values(row,job);
        if (log) log.line(clock.now,"finish",row,job.start);
        emit("finish", row, job.start);

        --frames[job.frame].remaining;
        --resident;
        host_wait.erase(row);
        input.frontier.erase(row);
    }
    void admitted(const Request& request, const Admission& result) override {
        if (!input.meta.empty_boundary || account) claims[request.key] = {result.placements,request.memory};
        if (!log) return;
        const auto& task = state(request.key).task;
        log.acquire(clock.now, request, result, task.rank, task.priority, deps.ready_ns(task.row));
    }
    void retired(const Allocation& aid, Id signal, bool) override {
        if (log) log.retire(clock.now, aid, signal, arbiter.memory.block(aid));
    }
    void returned(Id row) override {
        claims.erase(row);
        if (log) log.line(clock.now, "release", row);
    }
    void settled(std::span<const Id> finished) override {
        if (log) log.settle(clock.now, finished, deps);
        flush_memory();
    }
    void observe(Event event, Id row, Observation data) override {
        switch (event) {
        case Event::ready:
            if (!input.static_edges && input.meta.recording.journal != JournalMode::none) {
                Id best = NO_ID, latest = 0;
                for (Id i : plan.predecessors(input.index(row))) {
                    Id parent = input.id(input.frame_of(row), i);
                    if (!deps.published(input.completion(parent))) continue;
                    Id time = deps.finish(input.completion(parent));
                    if (best == NO_ID || time > latest) {
                        best = parent;
                        latest = time;
                    }
                }
                if (best != NO_ID) deps.rows.cause.set(row,best+1);
            }
            if (log) log.line(clock.now,"ready",row);
            if (state(row).fetch) state(row).fetch_ready = true;
            else emit("ready", row);
            break;
        case Event::blocked:
            state(row).device_blocked = true;
            if (log) log.blocked(clock.now,row,log.slot(data.admission->resource),*data.admission);
            if (detail || account) emit("blocked", row, *data.admission, current());
            else journal(Kind::blocked,row);
            admitting = NO_ID;
            break;
        case Event::fallback: {
            auto peers = group(row);
            if (peers.empty()) peers = {&row, 1};
            for (Id peer : peers) state(peer).fallback = true;
            emit("fallback", row, *data.admission, available(), current());
            admitting = NO_ID;
            break;
        }
        case Event::reserve: pending_reservation = *data.admission; break;
        case Event::allocate: {
            auto& block = *arbiter.memory.block(*data.allocation);
            if (log) log.allocate(clock.now, block);
            storage[block.storage] = *data.allocation;
            if (block.owner) persistent.insert(block.storage);
            allocations.push_back(block);
            break;
        }
        case Event::release:
            invalidate(*data.allocation);
            break;
        case Event::lease:
            leases.insert(row);
            remember_owner(lease(row));
            emit("lease", row, *data.admission);
            break;
        case Event::release_lease:
            leases.erase(row);
            emit("release_lease", row);
            break;
        case Event::transfer:
            if (log) log.line(clock.now,"transfer",row,input.rank(row),base.peer(input.index(row)),
                              data.message->payload,data.message->wire);
            emit("transfer",row);
            break;
        case Event::residency: {
            auto& task = flights().at(row).task;
            auto it = std::ranges::find(data.admission->placements, task.grid->device, &Placement::device);
            auto& used = used_lanes[it->device];
            if (!task.grid->exclusive) used.insert(it->positions.begin(),it->positions.end());
            emit("residency", row, *it);
            break;
        }
        case Event::start:
            state(row).device_blocked = false;
            if (log) log.line(clock.now,"start",row);
            if (input.meta.recording.journal != JournalMode::none) {
                auto frame = input.sequence.frame(input.frame_of(row));
                totals.first.try_emplace(std::tuple{frame.cycle,frame.attempt,input.rank(row)},clock.now);
                Id wait = clock.now-deps.ready_ns(row);
                if (wait && (gaps.size() < 64 || wait > gaps.top().first)) {
                    gaps.emplace(wait,input.index(row));
                    if (gaps.size() > 64) gaps.pop();
                }
            }
            if (detail || account) {
                const std::vector<MemoryRequest> empty;
                emit("start", row, *data.admission, deps.ready_ns(row), state(row).trial, available(),
                     account ? claims[row].memory : empty);
            } else journal(Kind::start,row);
            break;
        case Event::phase: {
            auto& flight = flights().at(row);
            auto& step = flight.task.steps.at(flight.index);
            if (log) log.stage(clock.now, flight);
            emit("phase", row, static_cast<Id>(step.part), step.duration, step.service.demands);
            // Summary timers with no competing demand are enqueued at stage
            // entry. A later logical budget checkpoint sees that pending due.
            if (account && input.meta.summary && input.meta.local && step.service.demands.empty()
                    && !step.duration.zero()) {
                Rate rate{row,clock.math.make(1),{},clock.math.make(1)};
                if (auto due = clock.price(flight.token,rate.speed)) {
                    if (log) log.price(*due,rate,clock.progress(flight.token));
                    emit("estimate",row,*due,rate.speed);
                }
            }
            if (step.part == Part::body && flight.task.pause && flight.task.pause->at)
                signal_timers[flight.task.pause->signal] = add(clock.now, flight.task.pause->at);
            break;
        }
        case Event::pause:
            emit("pause", row, flights().at(row).paused);
            break;
        case Event::saved: emit("saved", row); break;
        case Event::restore: emit("restore", row); break;
        case Event::resumed:
            emit("resumed", row);
            // A saved stage keeps its previous price until restore. The full
            // journal has no interval sink at this repricing boundary, so the
            // settlement reaches the diagnostic stream before the D08 error.
            if (auto saved = paused_prices.find(row); saved != paused_prices.end()) {
                const auto& [price, demands] = saved->second;
                if (price.origin != clock.now) {
                    auto elapsed = clock.math.make(clock.now - price.origin);
                    auto work = clock.math.mul(price.speed, elapsed);
                    if (clock.math.compare(work, price.remaining) > 0) work = price.remaining;
                    Interval part{price.origin, clock.now, price.speed, work, clock.math.sub(price.remaining, work)};
                    if (log) log.interval(row, part, demands);
                    halt("price", row);
                }
                paused_prices.erase(saved);
            }
            break;
        case Event::receive:
            if (log) log.line(clock.now,"receive",row,input.rank(row),base.peer(input.index(row)),
                              data.message->payload,data.message->wire);
            emit("receive",row);
            break;
        case Event::finish: finish(row); break;
        case Event::publish:
            if (!input.local || count-oldest > 1)
                for (auto& queue : frames[count-1].queues) threads.insert(queue.thread);
            signal_timers.erase(row);
            if (Id producer = input.publication(row); producer != NO_ID) {
                if (log) log.line(clock.now,"publish",producer);
                journal(Kind::publish,producer,row);
                if (detail || account) emit("publish",producer,row);
                if (!detail) {
                    auto& terms = frames[input.frame_of(producer)].terminals;
                    auto term = std::ranges::find(terms,row);
                    if (term != terms.end()) {
                        auto& b = writer.draft();
                        auto update = input.frame(b,input.frame_of(producer));
                        writer.signal(update.terminals.item(term-terms.begin()),clock.now);
                    }
                }
            }
            break;
        case Event::wake:
            if (log) log.line(clock.now,"wake",row);
            emit("wake",row,data.port,data.signal);
            break;
        case Event::estimate:
            if (log) log.price(*data.notice, *data.rate, clock.progress(flights().at(row).token));
            if (detail || account) {
                make_room(estimates, budget, "simulation.estimates");
                estimates.emplace_back(*data.notice, data.rate->speed);
            }
            break;
        case Event::stale: emit("stale", NO_ID, *data.notice); break;
        case Event::interval: {
            auto& flight = flights().at(row);
            auto& part = *data.interval;
            if (!compressed && flight.task.pause && flight.part() == Part::body && !part.remaining.zero())
                paused_prices[row] = {Progress{part.end, part.remaining, part.speed}, flight.demands};
            if (log) log.interval(row, part, flight.demands);
            emit("interval", row, static_cast<Id>(flight.part()), part.start, part.end, part.speed,
                 part.consumed, part.remaining, flight.demands);
            break;
        }
        }
    }

    void estimate() {
        // Settlement events precede all due notices from this repricing pass.
        // Publish only after the pass succeeds, before any clock or limit check.
        Physics::estimate();
        for (const auto& [notice,speed] : estimates)
            emit("estimate", notice.execution, notice, speed);
        estimates.clear();
    }

    bool pause_due(const InFlight& flight) override {
        // Lazy settlement charges a timer only at a declared progress boundary.
        return !compressed || clock.progress(flight.token).origin == clock.now;
    }
    void before_advance(Id due) override {
        if (due > time_limit) halt("time", NO_ID, due);
        checkpoint("advance", due);
    }
    void advance(std::span<const Notice> notices) {
        advancing = true;
        Physics::advance(notices);
        flush_memory();
    }

    void recover_waits(bool stalled) {
        if (detail || account) return;
        for (auto& [row,job] : input.frontier) {
            if (job.registered == NO_ID) continue;
            if (stalled && input.static_edges) input.ports(row,job);
            projection.recover(row,job,deps,leases.contains(row),stalled);
        }
        for (Id row : pending_host) projection.recover_block(row,host_wait.at(row),true);
        for (auto& [row,wait] : waits()) {
            auto it = input.frontier.find(row);
            if (it != input.frontier.end() && it->second.device_blocked)
                projection.recover_block(row,wait,false);
        }
    }
    void stall() override {
        auto owners = current();
        Slots prior;
        Pairs tails;
        for (Id i = oldest; i < count; ++i) {
            auto& frame = frames[i];
            for (auto& queue : frame.queues) {
                Id previous = NO_ID;
                Ids remaining;
                for (Id ordinal : queue.order) {
                    Id row = input.id(i,ordinal);
                    if (issued(row)) continue;
                    if (!edges.contains(row)) {
                        if (prior.contains(queue.thread)) edge(row) = {prior.at(queue.thread)};
                        else if (input.fixed && previous != NO_ID) edge(row) = {previous};
                        else if (input.meta.multi) {
                            auto& wait = edge(row);
                            wait = missing(row);
                            Id slot = state(row).slot;
                            if (wait.empty() && !arbiter.free(slot)) {
                                for (Id owner : owners)
                                    if (owner >= input.size() && owner < 2*input.size()
                                            && input.frontier.at(owner-input.size()).slot == slot)
                                        wait.push_back(owner-input.size());
                            }
                        } else edge(row) = pending(row);
                    }
                    previous = row;
                    remaining.push_back(row);
                }
                if (!remaining.empty() && i+1 < count) {
                    Id key = NO_ID - tails.size();
                    tails.emplace_back(queue.thread,i);
                    edge(key) = std::move(remaining);
                    prior[queue.thread] = key;
                }
            }
        }
        recover_waits(true);
        projection.stall(clock.now,tails,waits_view(),owners);
        throw End{true};
    }
    void checkpoint(const char* kind, Id row) {
        if (!account) return;
        Id total;
        bool exceeded = projection.checkpoint(clock.now,kind,row,clock.heap(),current(),total);
        if (log) {
            log.line(clock.now,"host_bytes",kind,row,total,*input.sequence.limits.host_bytes,exceeded);
            if (exceeded) log.finish();
        }
        if (exceeded) throw End{};
    }
    Snapshot snapshot() {
        Snapshot out;
        if (input.meta.empty_boundary) return out;
        for (Id row : active_rows()) {
            auto& job = state(row);
            auto* flight = flights().contains(row) ? &flights().at(row) : nullptr;
            auto* progress = flight ? &clock.progress(flight->token) : nullptr;
            auto ready = deps.ready(row) ? deps.ready_ns(row) : NO_ID;
            auto& item = out.active.emplace_back(ActiveState{row,job.qualified,job.start,ready,
                                  job.issued,job.bound,job.fallback,job.tail,flight,progress});
            // The subscription count, not the availability of a retired
            // signal, is authoritative once a previous frame was reclaimed.
            if (deps.missing(row)) {
                for (auto& port : job.ports)
                    if (!deps.published(port.signal)) item.missing.push_back(port.id);
            }
        }
        for (auto [loc, limit] : pool_limits)
            out.pools.push_back(arbiter.memory.snapshot(loc.first,loc.second,clock.now));
        out.slots = available();
        for (auto [key,due] : signal_timers) out.timers[key] = due-clock.now;
        for (const auto& [row, flight] : flights())
            if (auto* due = clock.pending(flight.token)) out.timers[row] = due->due-clock.now;
        out.cache = cache;
        for (Id f = oldest; f < count; ++f) {
            auto& frame = frames[f];
            if (frame.remaining) out.queues.push_back({f,frame.positions,frame.cursors,frame.by_thread});
        }
        for (Id owner : current()) {
            Id row = owner%input.size();
            auto& job = state(row);
            auto ready = deps.rows.active[row] && deps.ready(row) ? deps.ready_ns(row) : NO_ID;
            auto* claim = claims.contains(row) && (owner == row || owner == lease(row)) ? &claims.at(row) : nullptr;
            out.held.push_back({owner,job.qualified,ready,job.trial,leases.contains(row),claim});
        }
        out.used = used_lanes;
        for (const auto& [key,used] : used_lanes) {
            auto lanes = arbiter.lanes(key);
            out.sm[key].assign(lanes.begin(),lanes.end());
        }
        return out;
    }
    void path(const Attempt& frame) {
        if (input.meta.recording.journal == JournalMode::none) return;
        auto terminal = *std::ranges::max_element(frame.terminals,{},[&](Id signal){ return deps.finish(signal); });
        Id row = input.publication(terminal);
        totals.path.clear();
        while (row != NO_ID) {
            totals.path.push_back(input.index(row));
            row = deps.rows.cause[row]-1;
        }
        std::reverse(totals.path.begin(),totals.path.end());
    }
    bool boundary() override {
        auto& frame = frames[count-1];
        if (!frame.done && terminal()) {
            estimate();
            Id time = 0;
            Ids times;
            for (Id signal : frame.terminals) {
                times.push_back(deps.finish(signal));
                time = std::max(time,times.back());
            }
            frame.done = true;
            if (log) log.line(clock.now,"boundary");
            path(frame);
            auto point = projection.boundary(clock.now,count-1,time,times,snapshot());
            auto& window = input.window;
            if (window.period) {
                if (input.meta.period != window.period && count > std::min(input.meta.period,window.period))
                    stopped = true;
                else if (!(count%window.period))
                    stopped = window.observe(count,time,normalize(budget,point,count-1));
            } else if (callback) stopped = callback(point);
            if (stopped) return true;
            if (count < frames.size()) {
                checkpoint("boundary",count-1);
                expand();
                return true;
            }
        }
        while (oldest < count && frames[oldest].done && !frames[oldest].remaining) {
            auto& old = frames[oldest++];
            input.retire(oldest-1,deps,tails);
            scalars.erase(scalars.begin(),scalars.lower_bound({oldest*input.n(),0}));
            for (auto& timer : old.timers) if (!user_timers.contains(timer.signal)) deps.forget(timer.signal);
            old = {};
        }
        return oldest == count;
    }

    void initialize() {
        if (input.ideal_versions) arbiter.memory.ideal_versions(*this);
        auto& hw = input.hardware;
        for (auto& [key,spec] : hw.devices) arbiter.device(key,spec);
        for (auto& domain : hw.pools) {
            auto device = domain.device, id = domain.domain;
            pool_limits[{device,id}] = domain.limit;
            arbiter.memory.domain(device,id,domain.capacity,domain.fixed,domain.pinned,domain.fixed_pinned);
            for (auto& [name,policy] : domain.policies) arbiter.memory.pool(device,id,name,policy);
            input.meta.initial.push_back(arbiter.memory.snapshot(device,id));
        }
        if (input.ideal_versions) {
            for (auto& initial : input.meta.initial)
                if (initial.domain == input.memory_domain()) ideal_peaks[initial.device].total = initial.total;
        }
        for (auto& [key,limit] : limits) arbiter.capacity(key,limit);
        for (auto& item : hw.capacities) capacity(item.resource,item.amount);
        for (auto& item : hw.loads) rates.load(item.resource,item.amount);
        for (auto& item : hw.calibrations) rates.calibration(item);
        checkpoint("templates",NO_ID);
        for (const auto& snap : input.meta.initial) emit("memory", NO_ID, snap, current());
        if (input.window_failure) halt("window",NO_ID);
        if (!input.ideal_versions) arbiter.memory.observe([&](auto& snap){ memory_change(snap); });
        expand();
        if (input.sequence.cancel_ns) schedule(input.cancel_signal,*input.sequence.cancel_ns);
    }
    void finish_totals() {
        // In ideal summary mode the consumer retains only strict high-water
        // marks. The allocation path above charges every request immediately.
        if (input.ideal_versions) {
            for (auto& initial : input.meta.initial) {
                if (initial.domain != input.memory_domain()) continue;
                auto& peak = ideal_peaks.at(initial.device);
                if (peak.total <= initial.total) continue;
                auto snap = initial;
                snap.total = peak.total;
                snap.time_ns = peak.time;
                snap.generation = peak.generation;
                snap.in_use = snap.reserved = snap.requested = peak.total-snap.outside;
                snap.pools.at(0).in_use = snap.pools.at(0).reserved = snap.in_use;
                projection.emit(peak.time,"memory",NO_ID,snap,peak.owner == NO_ID ? Ids{} : Ids{peak.owner});
            }
        }
        totals.starts = starts;
        totals.resident = peak;
        totals.tags = input.tags;
        for (const auto& [key,used] : used_lanes) totals.sm[key] = arbiter.sm_time(key,clock.now);
        totals.exposure = std::move(meters);
        // Keep settled work intact. The original stage-total convention
        // includes outstanding service only in the public utilization.
        for (auto& [id,usage] : work)
            if (clock.now && !usage.consumed.zero()) totals.utilization[id] = usage.consumed;
        if (clock.now && input.stage_totals) {
            for (auto& [row,flight] : flights()) {
                if (!flight.active) continue;
                auto left = clock.progress(flight.token).remaining;
                auto& step = flight.task.steps.at(flight.index);
                for (auto& demand : step.service.demands) {
                    auto amount = clock.math.mul(demand.amount,left);
                    if (amount.zero()) continue;
                    auto& used = totals.utilization[demand.resource];
                    used = clock.math.add(used,amount);
                }
            }
        }
        for (auto& [id,value] : totals.utilization) {
            auto& usage = work.at(id);
            usage.flush(clock.math,clock.now);
            value = clock.math.div(value,usage.available);
        }
        while (!gaps.empty()) {
            totals.waits.push_back(gaps.top());
            gaps.pop();
        }
        std::reverse(totals.waits.begin(),totals.waits.end());
    }

public:
    Executor(Budget& b, Input& in, Stop stop)
        : Physics(b,in.size(),!in.sequence.compressed,in.full_rates,
                  in.static_edges ? &in.plan.rows->plan : nullptr,
                  in.ideal_versions ? add(1,in.base().graph.reader_count().view().maximum()) : 0,
                  !in.stage_totals,in.hardware.strict),
          budget(b),input(in),plan(in.plan.rows->plan),base(in.base()),
          writer(b,in.meta.recording),projection(b,writer,in),
          log(in.observation,plan.ranks()),callback(std::move(stop)),
          frames(in.sequence.size()),cache(in.hardware.cache),limits(in.hardware.limits),
          detail(in.meta.recording.detail),account(in.sequence.limits.host_bytes.has_value()),
          compressed(in.sequence.compressed),
          resident_limit(in.sequence.limits.resident.value_or(NO_ID)),
          events_limit(in.sequence.limits.events.value_or(NO_ID)),
          time_limit(in.sequence.limits.time_ns.value_or(NO_ID)) {
        if (in.ideal_versions) {
            generation = columns::Dense(b,in.size(),in.size(),4,"memory.generation");
            registration = columns::Dense(b,in.size(),in.size(),4,"memory.registration");
        }
        if (log && !in.window_failure) log.labels(in.hardware.capacities,in.observation_devices(),in.resource_order);
        if (!in.static_edges) deps.index(*this);
        clock.profile = in.profiling;
    }
    void rollback() {
        if (log) {
            for (Id row : active_rows(true)) log.line(clock.now,"cancel",row);
        }
        for (Id owner : current()) {
            Id key = owner >= 2*input.size() ? owner-2*input.size() : owner;
            if (!arbiter.held(key)) continue;
            arbiter.release(key,clock.now);
            if (log) log.line(clock.now,key >= input.size() ? "host_release" : "release",key%input.size());
        }
        if (log) log.line(clock.now,"rollback");
    }
    records::Handle run(Metrics& metrics) {
        try {
            initialize();
            sim::run(clock,*this);
            check_run_budget(true);
        } catch (const Halt& error) {
            recover_waits(false);
            projection.error(clock.now,error,current());
            rollback();
        } catch (const End& end) {
            if (!end.stalled) recover_waits(false);
            rollback();
        }
        finish_totals();
        log.finish();
        auto result = projection.finish(clock.now,totals,waits_view(),used_lanes);
        metrics = {clock.stats,clock.actions,deps.stats,rates.stats(),clock.math.wide_values,
                   clock.math.max_bits,clock.math.wide_ns,result->size()};
        return result;
    }
};

}  // namespace

records::Handle execute(Budget& budget, Input& input, Metrics& metrics, Stop callback) {
    budget.check("simulation.frames", columns::product(input.sequence.size(),sizeof(Attempt)));
    Executor executor(budget,input,std::move(callback));
    return executor.run(metrics);
}

}  // namespace costmodel::sim
