"""Finite all-rank simulation over a verified executable and one virtual machine."""
from collections.abc import Mapping
from dataclasses import replace

from ..common.contracts import (Failure, Incompatible, InputError, SignalId, count, digest, dumps,
                                freeze, sort_key)
from ..model.workload import Sequence
from ..planning.executable import PlanVerifier
from .arbiter import Member, Request
from .memory import MemoryPool, Reservation
from .run_record import Boundary, Limits, ReplaySequence, StopRun, TraceRecorder, WaitAnalyzer
from .runtime_binding import LineCache, RuntimeBinder
from .simulation_resources import Resources
from .simulation_window import Frame, InstructionState
from .virtual_machine import VirtualMachine


class Simulator:
    """The factory is reusable. No queue, address or mutable cursor crosses runs."""
    def __init__(self, machine=None, performance=None, *, pools=None, slots=None,
                 capacity=None, loads=None, initial_cache=None, catalog=None, domains=None):
        self.machine = machine
        self.performance = performance
        self.pools = freeze(pools or {})
        self.slots = freeze(slots or {})
        self.capacity = freeze(capacity or {})
        self.loads = freeze(loads or {})
        self.initial_cache = freeze(initial_cache or {})
        self.catalog = freeze(catalog or {})
        self.domains = freeze(domains or {})

    def run(self, plan, sequence=None):
        if sequence is None:
            sequence = ReplaySequence()
        elif isinstance(sequence, Sequence):
            sequence = ReplaySequence(tuple(dict(overflow=u.overflow, routes=u.routes,
                                                 tokens=u.tokens) for u in sequence.updates),
                                      weight=sequence.weight, pressure=sequence.pressure,
                                      prefix=sequence.prefix)
        elif isinstance(sequence, Mapping):
            sequence = ReplaySequence(**sequence)
        return SimulationRun(self, plan, sequence).run()


class SimulationRun:
    def __init__(self, simulator, plan, sequence):
        self.simulator = simulator
        self.sequence = sequence
        self.plan = plan
        self.config = digest(plan)
        source = getattr(plan, "source", "synthetic")
        if not simulator.machine or getattr(simulator.performance, "source", "synthetic") == "synthetic":
            source = "synthetic"
        self.trace = TraceRecorder(self.config, sequence.index, source)
        self.frames = []
        self.active = {}
        self.tails = {}
        self.busy = {}
        self.timers = {}
        self.edges = {}
        self.waits = {}
        self.nframes = 0
        self.total = sequence.cycles * len(sequence.updates)
        self.events = self.peak_resident = self.peak_host = 0
        self.host = {}
        self.clock = self.vm = None
        self.deferred_memory = None
        self.cache = LineCache(simulator.initial_cache)
        self.binder = RuntimeBinder(simulator.performance, catalog=simulator.catalog)

    @property
    def now(self):
        return self.clock.now if self.clock else 0

    def record(self, kind, instance=None, **detail):
        return self.trace.record(self.now, kind, instance, **detail)

    def budget(self, category, value, trigger):
        limit = getattr(self.sequence.limits, category)
        if limit is not None and value > limit:
            raise StopRun(Failure("INCOMPLETE", category, str(trigger), actual=value,
                                  required=limit, causes=(trigger,)))

    def account(self, trigger):
        # Deterministic encoded footprint: no process-wide RSS belonging to other runs.
        if self.sequence.limits.host_bytes is None:
            return
        changes = self.trace.changes
        for change in changes[self.accounted:]:
            self.trace.bytes += len(dumps(change).encode())
        self.accounted = len(changes)
        self.host.update(trace=self.trace.bytes,
                         index=len(dumps(self.trace.index).encode()),
                         checkpoints=len(dumps(self.trace.boundaries).encode()),
                         active=len(dumps([(s.instance,s.bound,s.ports) for s in self.active.values()]).encode()),
                         queues=len(dumps((self.clock.queue._heap, self.clock.tracker.waiting,
                                           self.vm.arbiter.held,
                                           {t:s.instance for t,s in self.busy.items()})).encode()))
        size = sum(self.host.values())
        self.budget("host_bytes", size, trigger)
        self.peak_host = max(self.peak_host, size)

    def domain(self, rank, kind):
        return self.simulator.domains.get((rank, kind), (rank, kind))

    def initialize(self):
        checked = PlanVerifier().checkExecutable(self.plan)
        if isinstance(checked, Failure):
            raise StopRun(checked)
        if not self.plan.terminals:
            raise StopRun(Failure("PENDING", "terminals", "plan"))
        self.templates = self.plan.base.instructions
        sim = self.simulator
        domains = {self.domain(s.device, s.domain) for s in self.plan.storage.objects}
        pools = dict(sim.pools)
        slots = {}
        devices = tuple(sim.machine.devices.values()) if sim.machine else ()
        for rank in self.plan.ranks:
            slots["host", rank] = self.plan.schedule.devices[rank].depth
            if rank < len(devices):
                info = devices[rank]
                slots["compute", rank] = info["capabilities"].get("concurrency", 1)
                domains.add(self.domain(rank, "device"))
                name = self.domain(rank, "device")
                if name not in pools and info.get("memory") is not None:
                    pools[name] = dict(capacity=info["memory"])
        for name in domains:
            if name not in pools and not sim.machine:
                pools[name] = dict(capacity=2**63-1)
        slots.update(sim.slots)
        memory = [MemoryPool(device=rank, domain=kind, **pools[rank, kind])
                  for rank, kind in sorted(pools)]
        self.vm = VirtualMachine(sim.machine, sim.performance, pools=memory, slots=slots,
                                 capacity=sim.capacity, loads=sim.loads,
                                 on_stale=lambda token: self.record("stale", notice=token))
        self.clock = self.vm.clock
        self.resources = Resources(self)
        self.accounted = 0
        if self.sequence.limits.host_bytes is not None:
            self.host["templates"] = len(dumps((self.plan,replace(self.sequence,limits=Limits()))).encode())
            self.account("templates")
        for pool in memory:
            pool.on_change = self.resources.snapshot
            self.resources.snapshot(pool.snapshot())
        if self.sequence.cancel_ns is not None:
            self.schedule(("cancel",), self.sequence.cancel_ns, "cancel", None)
        self.expand()

    def schedule(self, token, time, action, arg):
        if token in self.timers:
            raise StopRun(Failure("INVALID_INPUT", "duplicate_timer", str(token)))
        self.timers[token] = action, arg
        if time == self.now:
            self.clock.tracker.publish((token,))
            self._timer(token)
        else:
            self.clock.queue.schedule(token, time)

    def expand(self):
        frame = Frame(self, self.plan, self.nframes, self.templates)
        self.nframes += 1
        self.frames.append(frame)
        self.vm.matcher = frame.matcher
        frame.storage.update(self.resources.persistent)
        self.record("update", number=frame.number, origin=frame.origin, terminals=frame.terminals,
                    overflow=frame.update.get("overflow", False))
        if frame.mesh:
            self.record("grouping", number=frame.number, slots=frame.mesh.slots,
                        migrations=frame.mesh.migrations)
        for key, receive in frame.matcher.posted.items():
            self.record("post", frame.eid(receive), message=key)
        for name, spec in frame.update.get("timers", {}).items():
            offset = spec["ns"] if isinstance(spec, Mapping) else spec
            self.schedule(frame.timer(name), self.now + count(offset), "timer", spec)
        for k in sorted(frame.completed, key=sort_key):
            self.clock.tracker.publish((*frame.outputs(k), ("finished", frame.eid(k))))
        self.account(("update", frame.number))

    def _register(self, frame, key, thread, qualified):
        eid = frame.eid(key)
        self.budget("resident", len(self.active)+1, eid)
        rank = frame.ranks[key.rank]
        state = InstructionState(eid, frame, qualified)
        state.ports = frame.ports(key)
        rank.active[key] = self.active[eid] = state
        self.peak_resident = max(self.peak_resident, len(self.active))
        self.clock.tracker.register(eid, state.ports)
        self.record("register", eid, ports=state.ports, stream=state.launch.stream,
                    priority=state.launch.priority, thread=thread, position=rank.position,
                    phase=state.template.phase, stage=state.template.stage, kind_name=state.template.kind,
                    original=state.template.attrs.get("local"), physical=state.template.cost.accesses)
        cost = self.resources.host_cost(state)
        for port, signal in state.ports.items():
            if signal in self.clock.tracker.published:
                self.record("wake", eid, port=port, signal=signal, immediate=True)
        self.record("submit", eid, thread=thread, qualified=qualified, cost=cost)
        self.busy[thread] = state
        if cost:
            self.schedule(("submitted", eid), self.now + cost, "submit", state)
        else:
            self._submitted(state)
        self.account(("expand", eid))

    def _submitted(self, state):
        thread = state.program.thread
        del self.busy[thread]
        state.submitted = True
        state.frame.append(state.key, thread)
        self.record("submitted", state.instance, thread=thread)

    def submit(self):
        ready = {}
        occupied = set(self.busy)
        for frame in self.frames:
            for thread in self.plan.threads:
                if thread in occupied:
                    continue
                k = frame.select(thread)
                if k is None:
                    continue
                occupied.add(thread)
                eid = frame.eid(k)
                missing = frame.missing_host(k)
                if missing:
                    self.edges[eid] = missing
                    continue
                launch = frame.launches[k]
                qualified = frame.qualified.setdefault(k, self.now)
                resource = frame.options(k).get("host_slot", ("host", k.rank))
                req = Request(("submit",eid), (Member(eid, launch.priority, qualified, k.rank),),
                              {resource: 1})
                ready[req.key] = req, frame, k, thread, qualified
        changed = False
        for req, frame, k, thread, qualified in sorted(ready.values(), key=lambda row: row[0].order()):
            result, = self.vm.admit([req])
            if result.status == "START":
                self._register(frame, k, thread, qualified)
                changed = True
            else:
                self.block(frame.eid(k), result)
        return changed

    def block(self, eid, result):
        if isinstance(result.detail, Reservation) and result.status == "WAIT":
            pinned = all(self.vm.memory.pool(a).blocks[a].owner for a in result.holders)
            if pinned:
                result = replace(result, status="FAILED", detail=result.detail.resolve(False))
        if result.status in ("PENDING","REJECTED","FAILED"):
            status = "REJECTED" if result.status == "FAILED" else result.status
            raise StopRun(Failure(status, result.reason, str(eid), actual=result.detail,
                                  causes=(eid, *result.holders)))
        resource = ("resource", result.reason, eid)
        self.edges[eid] = [resource]
        holders = []
        for owner in result.holders:
            if hasattr(owner, "generation"):
                block = self.vm.memory.pool(owner).blocks[owner]
                self.edges[owner] = [a[1] for a in block.accesses if a[0] == "finished"]
                holders.append(owner)
            elif isinstance(owner, tuple):
                holders.append(owner[1])
            else:
                holders.append(owner)
        self.edges[resource] = holders
        if self.waits.get(eid) != result:
            self.waits[eid] = result
            self.record("blocked", eid, admission=result, holders=holders)

    def resolve(self, state):
        if state.bound is None:
            bindings, missing = state.frame.inputs(state)
            if missing:
                self.edges[state.instance] = missing
                return False
            options = state.options
            if "bitmap" in options:
                group = state.template.attrs["group"], state.template.attrs["serial"]
                flags = []
                for peer in state.frame.groups[group]:
                    for ref, producer in state.frame.options(peer)["bitmap"].items():
                        pair = state.frame.eid(producer), ref
                        if pair not in state.frame.env.values:
                            self.edges[state.instance] = [pair[0]]
                            return False
                        flags.append(bool(state.frame.env.values[pair]))
                options = dict(options, union=any(flags))
            if state.key.purpose in ("send","receive"):
                message = state.frame.plan.messages[state.template.attrs["message"]]
                if state.key.purpose == "receive":
                    message = state.frame.matcher.sent.get(message.key)
                    if message is None:
                        return False
                options = dict({"payload": message.payload}, **options)
            state.bound = self.binder.resolve(state.template, bindings, instance=state.instance,
                options=options, condition=state.program.conditions.get(state.key), mesh=state.frame.mesh)
            self.record("bind", state.instance, instruction=state.bound)
            self.resources.select(state)
        return True

    def _fetch(self, states):
        """Return demand, trial, wait or reserved. A group's earliest real reader wins."""
        if states[0].reservation is not None:
            return "reserved"
        trial = True
        demand = False
        has_reader = False
        for state in states:
            frame = state.frame
            f = frame.ranks[state.key.rank].fetches.get(state.key)
            if f is None:
                continue
            has_reader = True
            needs = [frame.signal(s) for s in f.demand]
            needs.extend(frame.timer(n) for n in state.options.get("demand", ()))
            missing = [s for s in needs if s not in self.clock.tracker.published]
            real = not state.options.get("idle")
            if f.mode == "host" or real and not missing:
                demand = True
            triggered = f.trigger in frame.started
            if "trial" in state.options:
                triggered = frame.timer(state.options["trial"]) in self.clock.tracker.published
            if state.fallback or not triggered:
                trial = False
            if missing:
                self.edges[state.instance] = [s.execution if isinstance(s, SignalId) else s for s in missing]
        if demand or not has_reader:
            return "demand"
        return "trial" if trial else "wait"

    def requests(self):
        seen = set()
        for frame in self.frames:
            for state in frame.pending():
                if state.start_ns is None:
                    self.resolve(state)
            for rank in frame.ranks.values():
                for state in rank.ready(self.clock.tracker):
                    if state.key in rank.fetches or state.bound is None:
                        continue
                    if state.ready_ns is None:
                        state.ready_ns = self.now
                        self.record("ready", state.instance)
            for state in frame.pending():
                if state.instance in seen or state.start_ns is not None:
                    continue
                members = frame.group(state)
                peers = [frame.ranks[k.rank].active.get(k) for k in members]
                seen.update(frame.eid(k) for k in members)
                if any(not s or not s.bound for s in peers):
                    continue
                mode = self._fetch(peers)
                fetch = any(s.key in frame.ranks[s.key.rank].fetches for s in peers)
                if mode == "wait":
                    continue
                if any(s.instance in self.clock.tracker.waiting for s in peers):
                    continue
                if fetch:
                    for peer in peers:
                        if peer.ready_ns is None and peer.submitted:
                            peer.ready_ns = self.now
                            self.record("ready", peer.instance, mode=mode)
                if fetch and mode == "trial" and state.reservation is None:
                    yield self.resources.request(peers, trial=True, reserve=True), peers, "reserve"
                elif all(s.submitted for s in peers):
                    if mode == "reserved":
                        req = Request(state.instance)
                    else:
                        req = self.resources.request(peers)
                    yield req, peers, mode
        for key in self.clock.paused:
            if key not in self.clock.active:
                state = self.active[key]
                yield self.resources.request([state], restore=True), [state], "restore"


    def admit(self):
        rows = sorted(self.requests(), key=lambda row: row[0].order())
        changed = False
        for request, states, mode in rows:
            state = states[0]
            if mode not in ("restore","reserve"):
                self.budget("events", self.events + len(states), state.instance)
            decision, = self.vm.admit([request])
            if decision.status == "FALLBACK":
                for s in states:
                    s.fallback = True
                    s.ready_ns = None
                self.record("fallback", state.instance, decision=decision,
                            members=tuple(s.instance for s in states), slots=self.vm.arbiter.free)
                changed = True
                continue
            if decision.status != "START":
                self.block(state.instance, decision)
                continue
            changed = True
            self.resources.commit(states, decision)
            if mode == "reserve":
                for s in states:
                    s.reservation = request.key
                self.record("reserve", state.instance, admission=decision,
                            members=tuple(s.instance for s in states))
            elif mode == "restore":
                self.clock.restore(state.instance)
                self.record("restore", state.instance)
            else:
                for i, s in enumerate(states):
                    if i:
                        self.vm.admit([Request(s.instance)])
                    self.start(s, decision, mode)
            if any(not s.remaining for s in self.clock.active.values()):
                break
        return changed

    def start(self, state, decision, mode):
        eid = state.instance
        self.vm.arbiter.release(("submit", eid))
        if state.key.purpose == "send":
            message = state.template.attrs["message"]
            c = self.plan.channels[message]
            msg = state.frame.matcher.match((message, state.key, c.receive),
                                            state.bound.payload if "payload" in state.options or
                                            "payload_expr" in state.options else None,
                                            state.options.get("wire"))
            self.record("transfer", eid, message=msg, receive=state.frame.eid(c.receive))
        state.stages.extend(self.resources.stages(state, decision))
        state.start_ns = self.now
        self.events += 1
        state.frame.started.add(state.key)
        self.record("start", eid, admission=decision, qualified=state.ready_ns,
                    mode="trial" if mode == "reserved" else mode, slots=self.vm.arbiter.free)
        self.phase(state)
        self.account(("start", eid))

    def phase(self, state):
        name, stage = state.stages.popleft()
        state.phase = name
        if not state.stages:
            stage.signals = (*state.frame.outputs(state.key), ("finished", state.instance))
        self.clock.start(state.instance, stage)
        self.record("phase", state.instance, name=name, duration=stage.duration,
                    demands=stage.demands)
        if name == "body" and state.options.get("pause"):
            state.pause = state.options["pause"]
            self.schedule(("pause", state.instance), self.now + state.pause["at"], "pause", state)

    def _timer(self, token):
        action, arg = self.timers.pop(token)
        if action == "submit":
            self._submitted(arg)
            self.clock.tracker.published.discard(token)
            self.clock.queue._revisions.pop((token, 0), None)
        elif action == "cancel":
            raise StopRun(Failure("INCOMPLETE", "cancelled", str(self.now), actual=self.now))
        elif action == "pause":
            pause = arg.pause
            if self.clock.pause(arg.instance, pause["save"], pause["restore"]):
                self.record("pause", arg.instance, remaining=self.clock.paused[arg.instance][0].remaining)
        else:
            self.record("timer", signal=token)
            if isinstance(arg, Mapping) and "trim" in arg:
                device, domain, name = arg["trim"]
                pool = self.vm.memory.domains[device,domain]
                self.record("trim", segments=pool.trim(name, self.now, self.vm.arbiter.held))

    def finish(self, state):
        frame = state.frame
        eid = state.instance
        key = state.key
        if state.cache:
            self.cache.complete(*state.cache)
            # A same-tick final reader may already have dropped the last reference.
            expired = [line[0] for _, line in state.cache[1]
                       if line[0] not in self.vm.memory.pool(line[0]).blocks]
            self.cache.invalidate(expired)
        if key.operation == "Invalidate":
            self.cache.invalidate(tuple(self.resources.persistent.values()))
        if "invalidate" in state.options:
            self.cache.invalidate([frame.storage[sid] for sid in state.options["invalidate"]])
        if key.purpose == "receive":
            msg = frame.matcher.arrive(state.template.attrs["message"])
            self.record("receive", eid, message=msg)
        if state.reservation in self.vm.arbiter.held:
            self.vm.arbiter.release(state.reservation)
        symbols = dict(state.options.get("publish", {}))
        for symbol, route in state.options.get("route_counts", {}).items():
            if route not in frame.update.get("routes", {}):
                raise StopRun(Failure("PENDING", "route", str(eid), required=route, causes=(eid,)))
            symbols[symbol] = len(frame.update["routes"][route])
        for symbol, value in symbols.items():
            if isinstance(value, SignalId):
                source = frame.eid(value.instruction)
                value = frame.env.values[source, symbol]
            frame.env.bind(eid, symbol, value, frame.outputs(key)[0])
            self.record("scalar", eid, symbol=symbol, value=value)
        self.record("finish", eid, start_ns=state.start_ns)
        del self.active[eid]
        del frame.ranks[key.rank].active[key]
        frame.completed.add(key)
        self.waits.pop(eid, None)

    def settle(self, finished, wakeups, held, switching):
        for eid in sorted(finished, key=sort_key):
            state = self.active[eid]
            if eid in switching:
                self.record("saved" if switching[eid] == "save" else "resumed", eid)
            elif state.stages:
                result, = self.vm.admit([replace(held[eid][0], memory=())])
                if result.status != "START":
                    self.block(eid, result)
                    raise StopRun(Failure("PENDING", "lease", str(eid)))
                self.phase(state)
            else:
                self.finish(state)
        for signal in wakeups.published:
            if isinstance(signal, SignalId):
                self.record("publish", signal.execution, signal=signal)
        for target, port, signal in wakeups.ports:
            self.record("wake", target, port=port, signal=signal)
        for token in wakeups.published:
            if token in self.timers:
                self._timer(token)

    def instant(self):
        finished = [k for k, s in self.clock.active.items() if not s.remaining]
        if not finished:
            return False
        held = self.vm.arbiter.held.copy()
        switching = self.clock.switching.copy()
        self.settle(finished, self.clock.instant(), held, switching)
        return True

    def estimate(self):
        updates = self.clock.reestimate()
        if isinstance(updates, Failure):
            raise StopRun(updates)
        for notice in updates:
            self.record("estimate", notice.execution, due=notice,
                        speed=self.clock.active[notice.execution].speed)

    def advance(self):
        self.estimate()
        held = self.vm.arbiter.held.copy()
        switching = self.clock.switching.copy()
        pending = self.clock.queue._pending.values()
        if not pending:
            self.stall()
        time = min(t.time_ns for t in pending)
        self.budget("time", time, ("advance", time))
        self.account(("advance", time))
        self.deferred_memory = []
        batch, progress, wakeups = self.clock.advance()
        for interval in progress.intervals:
            self.record("interval", interval.key, part=interval,
                        phase=switching.get(interval.key, self.active[interval.key].phase))
        for snapshot in self.deferred_memory:
            self.record("memory", snapshot=snapshot)
        self.deferred_memory = None
        self.settle(progress.finished, wakeups, held, switching)

    def stall(self):
        for frame in self.frames:
            for thread, queue in self.plan.threads.items():
                remaining = [k for k in queue if k not in frame.submitted]
                if remaining:
                    head = frame.selected.get(thread, remaining[0])
                    for k in remaining:
                        if k != head:
                            self.edges.setdefault(frame.eid(k), [frame.eid(head)])
            for state in frame.pending():
                eid = state.instance
                for signal in self.clock.tracker.waiting.get(eid, {}).values():
                    if isinstance(signal, SignalId):
                        target = signal.execution
                    elif isinstance(signal, tuple) and signal[0] == "finished":
                        target = signal[1]
                    else:
                        target = signal
                    self.edges.setdefault(eid, []).append(target)
                for member in frame.group(state):
                    if member != state.key and member not in frame.started:
                        self.edges.setdefault(eid, []).append(frame.eid(member))
        raise StopRun(WaitAnalyzer.analyze(self.edges))

    def snapshot(self, frame):
        """Record continuation-relevant state before retiring the completed frontier."""
        pending = []
        for eid, state in sorted(self.active.items(), key=lambda pair: sort_key(pair[0])):
            current = self.clock.active.get(eid)
            paused = self.clock.paused.get(eid)
            pending.append(dict(instance=eid, phase=state.phase, host_ns=state.host_ns,
                                ready_ns=state.ready_ns, start_ns=state.start_ns,
                                remaining=current.remaining if current else None,
                                speed=current.speed if current else None,
                                paused=paused[0].remaining if paused else None,
                                stages=tuple((n,s.duration) for n,s in state.stages),
                                waiting=self.clock.tracker.waiting.get(eid, {}),
                                reservation=state.reservation, fallback=state.fallback,
                                submitted=state.submitted, bound=state.bound))
        pools = {k: pool.snapshot(self.now) for k, pool in self.vm.memory.domains.items()}
        cursors = {f.number: {r: (s.position, dict(s.cursors), tuple(s.selected))
                              for r,s in f.ranks.items()} for f in self.frames
                   if len(f.completed) < len(self.templates)}
        return freeze(dict(active=pending, pools=pools, slots=self.vm.arbiter.free,
                           timers={d.execution: d.time_ns-self.now for d in self.clock.queue._pending.values()},
                           cache={k:tuple(v) for k,v in self.cache.partitions.items()},
                           queues=cursors, held=self.vm.arbiter.held, sm=self.vm.arbiter.sm,
                           controls=frame.update.get("controls", {}),
                           lag=frame.update.get("lag", {})))

    def boundary(self):
        frame = self.frames[-1]
        if not frame.done and all(s in self.trace.signals for s in frame.terminals):
            self.estimate()
            terminals = {s:self.trace.signals[s] for s in frame.terminals}
            boundary = Boundary(max(terminals.values()), frame.cycle, frame.attempt,
                                terminals, self.snapshot(frame))
            self.trace.boundaries.append(boundary)
            self.record("boundary", cycle=frame.cycle, attempt=frame.attempt, terminals=terminals)
            frame.done = True
            if self.nframes < self.total:
                self.account(("boundary", frame.number))
                self.expand()
                return True
        return False

    def retire(self):
        while self.frames and self.frames[0].done and len(self.frames[0].completed) == len(self.templates):
            frame = self.frames.pop(0)
            for name in frame.update.get("timers", {}):
                token = frame.timer(name)
                if token not in self.timers:
                    self.clock.tracker.published.discard(token)
                    self.clock.queue._revisions.pop((token, 0), None)
            for k in frame.completed:
                eid = frame.eid(k)
                self.clock.tracker.published.difference_update(frame.outputs(k))
                if eid not in self.tails.values():
                    self.clock.tracker.published.discard(("finished",eid))
                self.clock.queue._revisions.pop((eid,0), None)

    def execute(self):
        self.initialize()
        while self.frames:
            self.edges = {}
            if self.instant():
                continue
            if (not self.sequence.drain and self.nframes == self.total and
                    all(s in self.trace.signals for s in self.frames[-1].terminals)):
                self.boundary()
                break
            if self.submit():
                continue
            if self.admit():
                continue
            if self.boundary():
                self.retire()
                continue
            self.retire()
            if self.frames:
                self.advance()

    def run(self):
        failure = None
        try:
            self.execute()
        except (StopRun, InputError, Incompatible) as exc:
            failure = exc.failure
        except MemoryError:
            failure = Failure("INCOMPLETE", "host_memory", "SimulationRun")
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            failure = Failure("INVALID_INPUT", "simulation", type(exc).__name__, actual=str(exc))
        if failure:
            if failure.work is None and hasattr(self.plan, "base"):
                failure = replace(failure, work=self.plan.base.work)
            self.record("failure", failure=failure, waiting=self.edges)
            for eid in sorted(self.active, key=sort_key):
                self.record("cancel", eid, phase=self.active[eid].phase)
        peaks = {}
        if self.vm:
            for key, pool in self.vm.memory.domains.items():
                peaks[key] = dict(total=pool.peak, live=pool.live_peak, pinned=pool.pinned_peak,
                                  snapshot=pool.peak_snapshot)
        host_peak = self.peak_host if self.sequence.limits.host_bytes is not None else None
        stats = dict(events=self.events, resident=self.peak_resident, host_bytes=host_peak,
                     sequence_key=digest(self.sequence),
                     host=self.host, updates=len(self.trace.boundaries), limits=self.sequence.limits)
        return self.trace.seal(self.now, peaks, stats, failure)
