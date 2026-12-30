#include "simulation/physics.hpp"

namespace costmodel::sim {

void Messages::send(Id row, const Message& channel, Id posted) {
    if (channel.sender != row || posted != channel.receiver || sent_already(channel.key))
        throw Halt{"REJECTED", "match", channel.key};
    Id next_payload = add(payload, channel.payload);
    Id next_wire = add(wire, channel.wire);
    if (channel.key >= state_.size()) state_.resize(add(channel.key, 1));
    pending_.emplace(channel.key, channel);
    state_[channel.key] = 1;
    payload = next_payload;
    wire = next_wire;
    ++sent;
}

const Message& Messages::pending(Id key) const {
    auto it = pending_.find(key);
    if (it == pending_.end()) throw Halt{"REJECTED", "arrival", key};
    return it->second;
}

Message Messages::arrive(Id row, Id key) {
    auto it = pending_.find(key);
    if (it == pending_.end() || it->second.receiver != row)
        throw Halt{"REJECTED", "arrival", key};
    Message result = it->second;
    pending_.erase(it);
    ++received;
    return result;
}

void Meter::flush(Id now) {
    Id elapsed = now-last_;
    if (!elapsed) return;
    last_ = now;
    if (counts_.empty()) return;
    labels_.clear();
    labels_.reserve(counts_.size());
    for (auto [tag, count] : counts_) labels_.push_back(tag);
    partition[labels_] += elapsed;
    if (counts_.contains(comm)) {
        if (!counts_.contains(compute)) exposed += elapsed;
        else {
            if (paired_) fused += elapsed;
            if (counts_.at(comm)+counts_.at(compute)-paired_ > 1) crossed += elapsed;
        }
    }
}

void Meter::change(Id now, std::span<const Id> labels, bool entering) {
    flush(now);
    bool communication = false, arithmetic = false;
    for (Id tag : labels) {
        if (entering) ++counts_[tag];
        else if (!--counts_.at(tag)) counts_.erase(tag);
        communication |= tag == comm;
        arithmetic |= tag == compute;
    }
    if (communication && arithmetic) {
        if (entering) ++paired_;
        else --paired_;
    }
}

void UsageMeter::flush(Arithmetic& math, Id now) {
    if (now != last) available = math.add(available, math.mul(capacity, math.make(now-last)));
    last = now;
}

Physics::Physics(Budget& budget, Id rows, bool intervals, bool full_rates,
                 const columns::Plan* plan, Id max_releases, bool retain_stale, bool strict)
    : budget_(budget), intervals_(intervals), clock(budget, retain_stale),
      deps(budget, rows, max_releases, plan), arbiter(budget, &pool_),
      rates(budget, clock.math, full_rates, strict), messages(budget, &pool_) {}

void Physics::capacity(Id resource, const Exact& amount) {
    rates.capacity(resource, amount);
    auto& meter = work[resource];
    meter.flush(clock.math, clock.now);
    meter.capacity = amount;
}

void Physics::activity(const InFlight& flight, bool entering) {
    auto& meter = meters[flight.task.rank];
    if (flight.part() == Part::body) meter.change(clock.now, flight.task.activity, entering);
    else {
        constexpr Id labels[] = {Meter::wait, Meter::launch, NO_ID, Meter::tail,
                                 Meter::record, Meter::save, Meter::restore};
        meter.change(clock.now, {&labels[static_cast<Id>(flight.part())], 1}, entering);
    }
}

void Physics::flush() {
    settle_active();
    for (auto& [rank, meter] : meters) meter.flush(clock.now);
    for (auto& [resource, meter] : work) meter.flush(clock.math, clock.now);
}

void Physics::apply(Id signal, const Callback& callback) {
    if (callback.action == Action::lease) {
        auto owner = callback.owner;
        if (!--leases_.at(owner).remaining) {
            arbiter.release(owner, clock.now);
            leases_.erase(owner);
            observe(Event::release_lease, owner, {signal});
        }
        return;
    }
    const auto& allocation = callback.allocation;
    bool access = callback.action == Action::access;
    bool freed = arbiter.memory.release(allocation, clock.now, access ? signal : NO_ID, access ? NO_ID : signal);
    retired(allocation, signal, freed);
    if (freed) {
        staged_.erase(allocation);
        observe(Event::release, NO_ID, {.signal = signal, .allocation = &allocation});
    }
}

bool Physics::subscribe(Id signal, Callback callback) {
    if (deps.published(signal)) {
        apply(signal, callback);
        return false;
    }
    auto& queue = callbacks_[signal];
    make_room(queue, budget_, "physics.release");
    queue.push_back(callback);
    return true;
}

void Physics::publish(Id signal) {
    if (!callbacks_.empty()) {
        auto found = callbacks_.find(signal);
        if (found != callbacks_.end()) {
            for (const auto& cb : found->second) apply(signal, cb);
            callbacks_.erase(found);
        }
    }
    released(signal);
}

void Physics::track(const Reservation& reservation, std::span<const MemoryRequest>) {
    for (const auto& allocation : reservation.allocations) {
        const auto& block = *arbiter.memory.block(allocation);
        observe(Event::allocate, NO_ID, {.allocation = &allocation});
        // Immediate release erases the current access and can retire the
        // whole block on the last iteration. Only queued accesses stay put.
        auto capture = block.capture;
        size_t index = 0;
        for (size_t count = block.accesses.size(); count; --count)
            if (subscribe(block.accesses[index], {Action::access, allocation})) ++index;
        if (capture != NO_ID) subscribe(capture, {Action::capture, allocation});
    }
}

Admission Physics::guard(const Request& request, const Guard& checks) {
    Arbiter trial = arbiter;
    for (auto [domain, limit] : checks.limits)
        trial.memory.limit(domain.first, domain.second, limit);
    auto result = trial.admit(request, clock.now);
    if (!result.started()) return result;
    if (checks.staging_bytes != NO_ID && result.reservation) {
        // Reservations are ordered by destination device, then domain and pool.
        Id device = NO_ID, size = 0;
        for (const auto& aid : result.reservation->allocations) {
            if (device != aid.device) {
                device = aid.device;
                size = 0;
                for (auto it = staged_.lower_bound({device}); it != staged_.end() && it->device == device; ++it)
                    if (auto block = arbiter.memory.block(*it)) size = add(size, block->size);
            }
            size = add(size, trial.memory.block(aid)->size);
            if (size > checks.staging_bytes) return {"FALLBACK", "staging_bytes"};
        }
    }
    for (const auto& probe : checks.probes) {
        Admission failure{"FALLBACK", "mandatory"};
        failure.actual = probe.request.key;
        if (!probe.resolved) return failure;
        Arbiter shadow = trial;
        for (Id parent : probe.release)
            if (shadow.held(parent)) shadow.release(parent, clock.now);
        if (!shadow.admit(probe.request, clock.now).started())
            return failure;
    }
    return {};
}

void Physics::block(Id row, Admission decision) {
    if (decision.status == "WAIT" && decision.reservation) {
        const auto& holders = decision.reservation->holders;
        if (std::ranges::all_of(holders, [&](const Allocation& allocation) {
                return arbiter.memory.block(allocation)->owner;
            })) {
            decision.reservation->status = decision.status = "FAILED";
        }
    }
    if (decision.status != "WAIT") {
        auto status = decision.status == "FAILED" ? "REJECTED" : decision.status;
        throw Halt{status, decision.reason, row, std::move(decision)};
    }
    auto& queue = blocked_[decision.resource];
    make_room(queue, budget_, "physics.blocked");
    queue.push_back(row);
    auto previous = waits_.find(row);
    if (previous != waits_.end() && previous->second.resource == decision.resource &&
        previous->second.owners == decision.owners &&
        previous->second.reservation == decision.reservation)
        return;
    waits_[row] = std::move(decision);
    observe(Event::blocked, row, {.admission = &waits_.at(row)});
}

void Physics::retry_released() {
    auto& changed = arbiter.released;
    if (!blocked_.empty()) {
        // Only resources with a queued request participate in retry order.
        std::erase_if(changed, [&](Resource id) { return !blocked_.contains(id); });
        Resource memory{ResourceClass::memory, 0};
        if (blocked_.contains(memory)) changed.push_back(memory);
        std::sort(changed.begin(), changed.end(), [&](Resource a, Resource b) {
            return std::pair(resource_order(a), a) < std::pair(resource_order(b), b);
        });
        for (auto resource : changed) {
            auto it = blocked_.find(resource);
            if (it == blocked_.end()) continue;
            for (Id row : it->second) deps.retry(row);
            blocked_.erase(it);
        }
    }
    changed.clear();
}

void Physics::hold(Candidate& candidate, const Admission& decision) {
    if (decision.reservation) track(*decision.reservation, candidate.request.memory);
    const auto& tasks = candidate.tasks;
    const auto& request = candidate.request;
    if (request.prefetch) {
        if (decision.reservation)
            for (const auto& aid : decision.reservation->allocations)
                if (arbiter.memory.block(aid)) staged_.insert(aid);
        observe(Event::reserve, request.key, {.admission = &decision});
    }
    if (tasks.empty() || (tasks.size() == 1 && tasks.front().lease_until == NO_ID)
        || (request.slots.empty() && request.grids.empty())) return;
    std::set<Id> ends;
    for (const auto& task : tasks)
        ends.insert(task.lease_until == NO_ID ? task.outputs.back() : task.lease_until);
    leases_.emplace(request.key, Lease{ends.size()});
    observe(Event::lease, request.key, {.admission = &decision});
    for (Id signal : ends) subscribe(signal, {Action::lease, {}, request.key});
}

Physics::Mode Physics::mode(Id row) {
    auto peers = members(row);
    bool found = false, trial = true;
    for (Id peer : peers) {
        auto spec = fetch(peer);
        if (!spec) continue;
        found = true;
        if (spec->host || (!spec->idle && std::ranges::all_of(spec->demand,
                [&](Id signal) { return deps.published(signal); }))) return Mode::demand;
        trial &= !fallback_.contains(peer) && deps.published(spec->trigger);
    }
    if (!found) return Mode::demand;
    return trial ? Mode::trial : Mode::wait;
}

void Physics::prepare(Id row) {
    auto ongoing = flights_.find(row);
    if (ongoing != flights_.end()) {
        auto& flight = ongoing->second;
        if (flight.active || (!flight.next_wave && flight.paused.zero())) return;
        const auto& task = flight.task;
        make_room(requests_, budget_, "physics.requests");
        auto& candidate = requests_.emplace_back();
        candidate.retry = true;
        candidate.request = {row, task.slots};
        if (task.grid) {
            auto& grid = candidate.request.grids.emplace_back(*task.grid);
            // Restore the same number of blocks without repricing a partial wave.
            if (!flight.paused.zero()) grid.remaining = grid.grid_peak = flight.issued;
        }
        candidate.order = {task.key, deps.ready_ns(row), task.rank, task.member, task.priority};
        return;
    }
    auto peers = members(row);
    if (peers.size() > 1) {
        if (!seen_.insert(peers.front()).second) return;
        for (Id peer : peers)
            if (!deps.rows.active[peer] || !deps.ready(peer)) return;
    }
    make_room(requests_, budget_, "physics.requests");
    auto& candidate = requests_.emplace_back();
    auto& request = candidate.request;
    auto& order = candidate.order;
    request.key = peers.front();
    request.prefetch = mode(row) == Mode::trial;
    order.rank = order.member = NO_ID;
    order.priority = INT64_MAX;
    order.queued = 0;
    candidate.tasks.reserve(peers.size());
    for (Id peer : peers) {
        auto& task = candidate.tasks.emplace_back(describe(peer));
        require(task.row == peer, "bound row mismatch");
        if (task.outputs.empty()) task.outputs.push_back(peer);
        if (task.activity.size() > 1) {
            auto& tags = task.activity;
            std::sort(tags.begin(), tags.end());
            tags.erase(std::unique(tags.begin(), tags.end()), tags.end());
        }
        order.queued = std::max(order.queued, deps.ready_ns(peer));
        order.rank = std::min(order.rank, task.rank);
        order.member = std::min(order.member, task.member);
        order.priority = std::min(order.priority, task.priority);
        if (peers.size() > 1) candidate.members.push_back(task.member);
        task.contribute(request);
    }
    order.key = candidate.tasks.front().key;
    if (peers.size() > 1) {
        std::sort(candidate.members.begin(), candidate.members.end());
        order.sorted_members = candidate.members;
    }
    configure(request, candidate.tasks);
    order.prefetch = request.prefetch;
}

bool Physics::admit() {
    if (!deps.waiting()) return false;
    requests_.clear();
    seen_.clear();
    deps.dispatch(clock.now, [&](Id row) {
                      return flights_.contains(row) || (bind(row) && mode(row) != Mode::wait);
                  },
                  [&](Id row) { observe(Event::ready, row); },
                  [&](Id row) { prepare(row); });
    if (requests_.size() > 1)
        std::sort(requests_.begin(), requests_.end(), [](const auto& a, const auto& b) {
            return a.order < b.order;
        });
    bool changed = false;
    for (auto& candidate : requests_) {
        auto& request = candidate.request;
        if (!instant_.empty()) {
            deps.retry(request.key);
            continue;
        }
        before_admit(request, candidate.retry && !flights_.at(request.key).paused.zero());
        Admission decision;
        if (request.prefetch) decision = guard(request, prefetch(request));
        if (decision.started()) decision = arbiter.admit(request, clock.now);
        if (decision.status == "FALLBACK") {
            for (const auto& task : candidate.tasks) {
                fallback_.insert(task.row);
                deps.fallback(task.row);
            }
            observe(Event::fallback, request.key, {.admission = &decision});
        } else if (!decision.started()) {
            block(request.key, std::move(decision));
            continue;
        } else {
            waits_.erase(request.key);
            admitted(request, decision);
            hold(candidate, decision);
            start(candidate, decision);
        }
        changed = true;
    }
    return changed;
}

void Physics::start(Candidate& candidate, const Admission& decision) {
    Id leader = candidate.request.key;
    if (candidate.retry) {
        auto& flight = flights_.at(leader);
        if (flight.paused.zero()) stages(flight, decision);
        else restore(flight);
        return;
    }
    Id joint = NO_ID;
    if (candidate.tasks.front().barrier) {
        joint = leader;
        groups_.emplace(leader, Joint{candidate.tasks.size(), {}});
    }
    for (auto& task : candidate.tasks) {
        Id row = task.row;
        require(keys_.insert(task.key).second, "duplicate execution order");
        auto token = clock.open(row, task.key);
        auto& flight = flights_.emplace(row, InFlight{
            std::move(task), token, leader, joint}).first->second;
        const auto& bound = flight.task;
        before_start(row, candidate.request.prefetch && row == leader ? &decision : nullptr);
        if (bound.channel) {
            messages.send(row, *bound.channel, bound.posted);
            observe(Event::transfer, row, {.message = &*bound.channel});
        }
        ++starts;
        stages(flight, decision);
        after_start(row);
    }
}

// Fixed profiles price the entire grid. The arbiter still admits each
// wave independently. Only body work is divisible, in proportion to
// the issued CTA count. Launch and tail remain once per kernel.
void Physics::apportion_grid(Task& task, const Admission& decision) {
    if (!task.grid || !task.grid->whole_work) return;
    const auto& grid = *task.grid;
    const auto& placement = decision.placements.at(task.placement);
    const Id issued = placement.issued;
    if (!grid.first && issued == grid.remaining && !grid.uniform_cta) return;
    auto& math = clock.math;
    const auto fraction = math.make(issued, add(grid.first, grid.remaining));
    for (auto& step : task.steps) {
        if (step.part != Part::body) continue;
        step.duration = math.mul(step.duration, fraction);
        step.service.lower = math.mul(step.service.lower, fraction);
        // Uniform waves cannot inject work faster than their resident
        // CTAs. The next admission rechecks the live SM footprint. Scaling
        // the speed leaves the exact integrated work of every port intact.
        if (grid.uniform_cta && issued < placement.wave_capacity)
            step.service.cap = math.mul(step.service.cap, math.make(issued, placement.wave_capacity));
    }
}

void Physics::stages(InFlight& flight, const Admission& decision) {
    auto& task = flight.task;
    bool first = !task.grid || !task.grid->first;
    flight.next_wave = false;
    if (task.grid) {
        auto& grid = *task.grid;
        flight.issued = decision.placements.at(task.placement).issued;
        flight.next_wave = flight.issued < grid.remaining;
        if (flight.next_wave && leases_.contains(flight.lease))
            throw Halt{"PENDING", "uncompiled_wave", task.row};
        observe(Event::residency, task.row, {.admission = &decision});
    }
    if (!first) task.steps = flight.wave_template;
    if (first && flight.next_wave) flight.wave_template = task.steps;
    lookup(task, decision);
    if (task.steps.empty()) throw Halt{"PENDING", "uncovered", task.row};
    if (!first || flight.next_wave) {
        std::erase_if(task.steps, [&](const Step& step) {
            return (!first && step.part == Part::launch) || (flight.next_wave && step.part == Part::tail);
        });
    }
    if (first && task.wait)
        task.steps.insert(task.steps.begin(), Step{Part::wait, clock.math.make(task.wait)});
    if (!flight.next_wave && (task.record || task.barrier))
        task.steps.push_back({Part::record, clock.math.make(task.record)});
    if (first) observe(Event::start, task.row, {.admission = &decision});
    flight.index = 0;
    phase(flight);
}

void Physics::phase(InFlight& flight) {
    auto launch = [&](InFlight& peer) {
        auto& task = peer.task;
        begin(peer, task.steps.at(peer.index).duration);
        observe(Event::phase, task.row);
        if (peer.part() == Part::body && task.pause && !task.pause->armed) arm_pause(task);
    };
    if (flight.group != NO_ID && (flight.part() == Part::body || flight.part() == Part::record)) {
        auto& joint = groups_.at(flight.group);
        joint.arrivals.push_back(flight.task.row);
        if (joint.arrivals.size() == joint.count) {
            for (Id row : joint.arrivals) launch(flights_.at(row));
            joint.arrivals.clear();
            if (flight.part() == Part::record) groups_.erase(flight.group);
        }
    } else launch(flight);
}

void Physics::begin(InFlight& flight, const Exact& duration) {
    flight.active = true;
    clock.begin(flight.token, duration);
    const auto& step = flight.task.steps.at(flight.index);
    activity(flight, true);
    if (duration.zero()) {
        ++clock.stats.instant;
        if (!flight.switching)
            for (const auto& demand : step.service.demands)
                require(demand.amount.zero(), "zero-time work");
        make_room(instant_, budget_, "physics.instant");
        instant_.push_back(flight.task.row);
    } else {
        // Map nodes survive rehash. Every positive-duration phase leaves
        // Rates before its flight is retired, including pauses and restores.
        if (flight.switching) rates.join(flight.task.key, Service{}, &flight);
        else rates.join(flight.task.key, step.service, &flight);
    }
}

void Physics::end(InFlight& flight) {
    flight.active = false;
    activity(flight, false);
    flight.demands.clear();
}

void Physics::arm_pause(Task& task) {
    auto& plan = *task.pause;
    plan.armed = true;
    if (!plan.at) {
        pause(task.row);
        return;
    }
    if (!pause_timers_.emplace(plan.signal, task.row).second)
        throw Halt{"INVALID_INPUT", "duplicate_timer", plan.signal};
    timer(plan.signal, add(clock.now, plan.at));
}

void Physics::pause(Id row) {
    if (!flights_.contains(row)) return;
    auto& flight = flights_.at(row);
    if (!flight.active || flight.part() != Part::body || flight.switching ||
        (flight.task.grid && flight.task.grid->grid_peak != NO_ID)) return;
    settle(flight);
    auto left = clock.progress(flight.token).remaining;
    auto& plan = *flight.task.pause;
    if (left.zero()) return;
    rates.leave(flight.task.key);
    end(flight);
    flight.paused = left;
    flight.switching = Part::save;
    begin(flight, clock.math.make(plan.save));
    observe(Event::pause, row);
}

void Physics::restore(InFlight& flight) {
    flight.switching = Part::restore;
    begin(flight, clock.math.make(flight.task.pause->restore));
    observe(Event::restore, flight.task.row);
}

void Physics::timer(Id signal, Id due) {
    if (!pending_timers_.insert(signal).second)
        throw Halt{"INVALID_INPUT", "duplicate_timer", signal};
    auto token = clock.open(signal, signal, 1);
    clock.schedule(token, due);
}

void Physics::stale(const Notice& notice) {
    observe(Event::stale, notice.execution, {.notice = &notice});
}

void Physics::settle(InFlight& flight) {
    if (clock.progress(flight.token).origin == clock.now) return;
    auto part = clock.settle(flight.token);
    for (const auto& demand : flight.demands) {
        auto& meter = work.at(demand.resource);
        auto amount = clock.math.mul(demand.amount, part.consumed);
        meter.consumed = clock.math.add(meter.consumed, amount);
    }
    observe(Event::interval, flight.task.row, {.interval = &part});
}

void Physics::estimate() {
    ActionTimer timer(clock.profile, clock.actions.estimate);
    auto& changes = changes_;
    changes = rates.rebalance(std::move(changes));
    if (!changes.reason.empty())
        throw Halt{"PENDING", changes.reason, changes.location, {}, std::move(changes.work)};
    for (const auto& rate : changes.views) {
        require(rate.flight != nullptr, "missing rate owner");
        auto& flight = *rate.flight;
        auto same = [&](const Demand& a, const Demand& b) {
            return a.resource == b.resource && !clock.math.compare(a.amount, b.amount);
        };
        bool changed = !std::ranges::equal(flight.demands, *rate.demands, same);
        if (!changed && !clock.math.compare(clock.progress(flight.token).speed, rate.speed)
                     && clock.pending(flight.token)) continue;
        settle(flight);
        auto notice = clock.price(flight.token, rate.speed, changed);
        auto snapshot = rate.snapshot();
        if (notice)
            observe(Event::estimate, flight.task.row, {.notice = &*notice, .rate = &snapshot});
        flight.demands = std::move(snapshot.demands);
    }
    changes.views.clear();
}

bool Physics::earlier(Id left, Id right) const {
    return flights_.at(left).task.key < flights_.at(right).task.key;
}

bool Physics::instant() {
    if (instant_.empty()) return false;
    finished_.clear();
    finished_.swap(instant_);
    std::sort(finished_.begin(), finished_.end(), [&](Id a, Id b) { return earlier(a, b); });
    signals_.clear();
    timers_.clear();
    complete();
    return true;
}

void Physics::settle_active() {
    ordered_.clear();
    for (const auto& [row, flight] : flights_) {
        if (!flight.active || clock.progress(flight.token).origin == clock.now) continue;
        make_room(ordered_, budget_, "physics.intervals");
        ordered_.push_back(row);
    }
    std::sort(ordered_.begin(), ordered_.end(), [&](Id a, Id b) { return earlier(a, b); });
    for (Id row : ordered_) settle(flights_.at(row));
}

void Physics::signal(Id id) {
    make_room(signals_, budget_, "physics.signals");
    signals_.push_back(id);
}

void Physics::advance(std::span<const Notice> notices) {
    finished_.clear();
    signals_.clear();
    timers_.clear();
    if (intervals_) settle_active();
    for (const auto& notice : notices) {
        if (notice.stage) {
            timers_.insert(pending_timers_.extract(notice.execution));
            signal(notice.execution);
            clock.close(notice.token);
        } else {
            auto& flight = flights_.at(notice.execution);
            if (!intervals_) settle(flight);
            require(clock.progress(notice.token).remaining.zero(), "premature completion");
            rates.leave(flight.task.key);
            make_room(finished_, budget_, "physics.finished");
            finished_.push_back(notice.execution);
        }
    }
    complete();
}

void Physics::complete() {
    for (Id row : finished_) {
        auto& flight = flights_.at(row);
        auto& task = flight.task;
        end(flight);
        if (flight.switching == Part::restore) continue;
        if (!flight.switching && flight.index+1 < task.steps.size()) continue;
        if (arbiter.held(row) && !leases_.contains(row)) {
            arbiter.release(row, clock.now);
            returned(row);
        }
        if (flight.switching || flight.next_wave) continue;
        for (Id id : task.outputs) signal(id);
        if (task.channel && task.channel->safe != NO_ID) signal(task.channel->safe);
        if (task.receive != NO_ID) {
            Id readable = messages.pending(task.receive).readable;
            if (readable != NO_ID) signal(readable);
        }
    }
    deps.publish(clock.now, signals_, [&](Id signal) { publish(signal); });
    settled(finished_);
    for (Id row : finished_) next(flights_.at(row));
    retry_released();
    for (Id signal : deps.fresh) observe(Event::publish, signal);
    deps.wake();
    for (const auto& wake : deps.wakes)
        observe(Event::wake, wake.row, {wake.signal, wake.port});
    for (Id signal : deps.fresh) {
        if (!timers_.contains(signal)) continue;
        if (auto timer = pause_timers_.find(signal); timer != pause_timers_.end()) {
            Id row = timer->second;
            pause_timers_.erase(timer);
            pause(row);
        } else on_timer(signal);
    }
}

void Physics::next(InFlight& flight) {
    auto& task = flight.task;
    Id row = task.row;
    if (flight.switching == Part::save) {
        flight.switching.reset();
        observe(Event::saved, row);
        if (leases_.contains(flight.lease)) restore(flight);
        else deps.retry(row);
    } else if (flight.switching == Part::restore) {
        flight.switching.reset();
        begin(flight, flight.paused);
        flight.paused = {};
        observe(Event::resumed, row);
    } else if (++flight.index < task.steps.size()) {
        phase(flight);
    } else if (flight.next_wave) {
        auto& grid = *task.grid;
        grid.first = add(grid.first, flight.issued);
        grid.remaining -= flight.issued;
        deps.retry(row);
    } else {
        if (task.receive != NO_ID) {
            auto message = messages.arrive(row, task.receive);
            observe(Event::receive, row, {.message = &message});
        }
        observe(Event::finish, row);
        ++finishes;
        fallback_.erase(row);
        keys_.erase(task.key);
        clock.close(flight.token);
        deps.retire(row);
        flights_.erase(row);
    }
}

}  // namespace costmodel::sim
