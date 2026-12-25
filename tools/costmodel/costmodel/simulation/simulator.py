"""Finite all-rank simulation over a verified executable and one virtual machine."""
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
import resource
import sys
from time import monotonic
from dataclasses import replace

from ..common.contracts import (Failure, Incompatible, InputError, SignalId, count, digest, dumps,
                                freeze, sort_key)
from ..model.workload import Sequence
from ..planning.executable import PlanVerifier
from .arbiter import Admission, Member, Request
from .memory import MemoryPool, Reservation
from .run_record import Boundary, Limits, ReplaySequence, StopRun, TraceRecorder, WaitAnalyzer, signal_owner
from .runtime_binding import LineCache, RuntimeBinder
from .simulation_resources import Resources
from .simulation_window import Frame, InstructionState
from .virtual_machine import VirtualMachine


class Simulator:
    """The factory is reusable. No queue, address or mutable cursor crosses runs."""
    def __init__(self, machine=None, performance=None, *, pools=None, slots=None,
                 capacity=None, loads=None, initial_cache=None, catalog=None, domains=None, compact=False,
                 reserve_bytes=0):
        self.reserve_bytes = count(reserve_bytes)
        self.compact = compact
        self.machine = machine
        self.performance = performance
        self.pools = freeze(pools or {})
        self.slots = freeze(slots or {})
        self.capacity = freeze(capacity or {})
        self.loads = freeze(loads or {})
        self.initial_cache = freeze(initial_cache or {})
        self.catalog = freeze(catalog or {})
        self.domains = freeze(domains or {})

    def run(self, plan, sequence=None, *, stop_at=None):
        if sequence is None:
            sequence = ReplaySequence()
        elif isinstance(sequence, Sequence):
            sequence = ReplaySequence(tuple(dict(overflow=u.overflow, routes=u.routes,
                                                 tokens=u.tokens) for u in sequence.updates),
                                      weight=sequence.weight, pressure=sequence.pressure,
                                      prefix=sequence.prefix)
        elif isinstance(sequence, Mapping):
            sequence = ReplaySequence(**sequence)
        return SimulationRun(self, plan, sequence, stop_at).run()


class SimulationRun:
    wall_seconds = 300
    rss_bytes = 8 * 2**30

    def __init__(self, simulator, plan, sequence, stop_at=None):
        self.started_at = monotonic()
        self.next_check = 0
        self.stop_at = stop_at
        self.simulator = simulator
        self.sequence = sequence
        self.plan = plan
        self.config = digest(plan) if isinstance(plan, Failure) else plan.fingerprint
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
        self.staged = set()
        self.nframes = 0
        self.total = sequence.cycles * len(sequence.updates)
        self.events = self.peak_resident = self.peak_host = 0
        self.host = {}
        self.sm_time = Counter()
        self.resource_work = Counter()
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
        pools = dict(sim.pools)
        slots = {}
        devices = tuple(sim.machine.devices.values()) if sim.machine else ()
        for rank in self.plan.ranks:
            slots["host", rank] = self.plan.schedule.devices[rank].depth
            if rank < len(devices):
                info = devices[rank]
                slots["compute", rank] = info["capabilities"].get("concurrency", 1)
                for engine, count in info.get("dma", {}).items():
                    slots[rank, engine] = count
                name = self.domain(rank, "device")
                if name not in pools and info.get("memory") is not None:
                    pools[name] = dict(capacity=info["memory"])
        if not sim.machine:
            for sid in self.plan.storage.objects:
                pools.setdefault(self.domain(sid.device, sid.domain), dict(capacity=2**63-1))
        slots.update(sim.slots)
        memory = [MemoryPool(device=rank, domain=kind, **pools[rank, kind])
                  for rank, kind in sorted(pools)]
        self.vm = VirtualMachine(sim.machine, sim.performance, pools=memory, slots=slots,
                                 capacity=sim.capacity, loads=sim.loads,
                                 on_stale=lambda token: self.record("stale", notice=token))
        self.clock = self.vm.clock
        if sim.compact and self.plan.base.fixed and self.total == 1 and self.sequence.drain:
            self.clock.progress.flush = self._interval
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
        self.scan_host = True
        frame = Frame(self, self.plan, self.nframes)
        self.nframes += 1
        self.frames.append(frame)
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
        ready = []
        occupied = set(self.busy)
        for frame in self.frames:
            for thread in self.plan.threads:
                if thread in occupied:
                    continue
                selection = frame.select(thread)
                if selection is None:
                    continue
                occupied.add(thread)
                k, choice = selection
                eid = frame.eid(k)
                launch = self.plan.ranks[k.rank].launches[k]
                qualified = frame.qualified.setdefault(k, self.now)
                resource = frame.slot(k)
                req = Request(("submit",eid), (Member(eid, launch.priority, qualified, k.rank),),
                              {resource: 1})
                ready.append((req, frame, k, thread, qualified, choice))
        changed = False
        for req, frame, k, thread, qualified, choice in sorted(ready, key=lambda row: row[0].order()):
            if changed and not frame.safe(k, choice):
                continue
            result, = self.vm.admit([req])
            if result.status == "START":
                frame.commit(k, choice)
                self._register(frame, k, thread, qualified)
                changed = True
            else:
                self.block(frame.eid(k), result)
        return changed

    def block(self, eid, result):
        if isinstance(result.detail, Reservation) and result.status == "WAIT":
            pinned = all(self.vm.memory.pool(a).blocks[a].owner for a in result.holders)
            if pinned:
                result = replace(result, status="FAILED", detail=replace(result.detail, status="FAILED"))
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
        """A group's earliest real reader wins."""
        trial = True
        for state in states:
            frame = state.frame
            f = state.fetch
            if f is None:
                continue
            needs = [frame.signal(s) for s in f.demand]
            needs.extend(frame.timer(n) for n in state.options.get("demand", ()))
            missing = [s for s in needs if s not in self.clock.tracker.published]
            real = not state.options.get("idle")
            if f.mode == "host" or real and not missing:
                return "demand"
            triggered = f.trigger in frame.started
            if "trial" in state.options:
                triggered = frame.timer(state.options["trial"]) in self.clock.tracker.published
            if state.fallback or not triggered:
                trial = False
            if missing:
                self.edges[state.instance] = [signal_owner(s, s) for s in missing]
        return "trial" if trial else "wait"

    def requests(self):
        seen = set()
        waiting = self.clock.tracker.waiting
        for frame in self.frames:
            for state in frame.pending():
                if state.start_ns is None:
                    self.resolve(state)
            for state in frame.pending():
                if (state.ready_ns is None and state.submitted and state.bound
                        and state.instance not in waiting and not state.fetch):
                    state.ready_ns = self.now
                    self.record("ready", state.instance)
            for state in frame.pending():
                if state.next_wave and state.instance not in self.clock.active:
                    state.grid = state.next_wave
                    yield self.resources.request([state], restore=True), [state], "wave"
                    continue
                if state.instance in seen or state.start_ns is not None:
                    continue
                members = frame.group(state.key)
                peers = [frame.ranks[k.rank].active.get(k) for k in members]
                seen.update(frame.eid(k) for k in members)
                if any(not s or not s.bound or not s.submitted for s in peers):
                    continue
                fetch = any(s.fetch for s in peers)
                mode = self._fetch(peers) if fetch else "demand"
                if mode == "wait" or any(s.instance in waiting for s in peers):
                    continue
                if fetch:
                    for peer in peers:
                        if peer.ready_ns is None:
                            peer.ready_ns = self.now
                            self.record("ready", peer.instance, mode=mode)
                yield self.resources.request(peers, trial=mode == "trial"), peers, mode
        for key in self.clock.paused:
            if key not in self.clock.active:
                state = self.active[key]
                yield self.resources.request([state], restore=True), [state], "restore"


    def fits(self, frame, keys, arbiter=None):
        """Replay an indivisible mandatory segment on a detached allocator."""
        trial = (arbiter or self.vm.arbiter).shadow(self.simulator.reserve_bytes)
        for k in keys:
            peers = []
            for key in frame.group(k):
                probe = InstructionState(frame.eid(key), frame, self.now)
                counts, missing = frame.inputs(probe)
                if missing or "bitmap" in probe.options:
                    return False
                probe.bound = self.binder.resolve(probe.template, counts, instance=probe.instance,
                    options=probe.options, condition=probe.program.conditions.get(key), mesh=frame.mesh)
                peers.append(probe)
            request = self.resources.request(peers)
            for peer in peers:
                for p in self.plan.predecessors[peer.key]:
                    eid = frame.eid(p)
                    if eid in trial.held and "lease_until" not in frame.options(p):
                        trial.release(eid)
            result, = trial.admit([request])
            if result.status != "START":
                return False
            if not any("lease_until" in peer.options for peer in peers):
                trial.release(request.key)
            for peer in peers:
                for sid in self.plan.storage.release.get(peer.key, ()):
                    pool = trial.memory.domains[self.domain(sid.device, sid.domain)]
                    for aid, block in tuple(pool.blocks.items()):
                        if block.storage == (frame.number, sid):
                            pool.release(aid, access=("finished", peer.instance))
        return True

    def guard(self, request, states):
        trial = self.vm.arbiter.shadow(self.simulator.reserve_bytes)
        result, = trial.admit([request])
        if result.status != "START":
            return result
        limit = self.plan.schedule.policy.get("staging_bytes")
        for peer in states:
            frame = peer.frame
            rank = frame.ranks[peer.key.rank]
            if limit is not None:
                sizes = sum(m.size for m in request.memory if m.device == peer.key.rank)
                sizes += sum(block.size for pool in self.vm.memory.domains.values()
                             for aid, block in pool.blocks.items() if aid in self.staged and aid.device == peer.key.rank)
                if sizes > limit:
                    return Admission(request.key, "FALLBACK", "staging_bytes")
            # Check each possible next segment independently, including joint partners.
            for stream in rank.program.streams.values():
                key = next((k for k in stream if k not in frame.started and k not in frame.completed
                            and k not in rank.fetches and k not in frame.group(peer.key)), None)
                if key is None:
                    continue
                segment = next((s.instructions for s in rank.program.segments if s.instructions[0] == key), (key,))
                if not self.fits(frame, segment, trial):
                    return Admission(request.key, "FALLBACK", "mandatory", detail=segment)

    def admit(self):
        rows = sorted(self.requests(), key=lambda row: row[0].order())
        changed = False
        for request, states, mode in rows:
            state = states[0]
            if mode != "restore":
                self.budget("events", self.events + len(states), state.instance)
            decision = self.guard(request, states) if request.prefetch else None
            if decision is None:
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
            if request.prefetch:
                self.staged.update(decision.allocations)
                self.record("reserve", state.instance, admission=decision,
                            members=tuple(s.instance for s in states))
            if mode == "wave":
                state.next_wave = None
                state.stages.extend(self.resources.stages(state, decision))
                self.phase(state)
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
        self.scan_host = True
        if state.key.purpose == "submit":
            attrs = state.template.attrs
            if (attrs["group"], attrs["serial"]) in state.frame.joins:
                state.frame.ranks[state.key.rank].cursors[attrs["group"]] += 1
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
                    mode=mode, slots=self.vm.arbiter.free)
        self.phase(state)
        self.account(("start", eid))

    def phase(self, state):
        name, stage = state.stages.popleft()
        state.phase = name
        stage.continuing = bool(state.stages)
        if not state.stages and not state.next_wave:
            stage.signals = (*state.frame.outputs(state.key), ("finished", state.instance))
        self.clock.start(state.instance, stage)
        self.record("phase", state.instance, name=name, duration=stage.duration,
                    demands=stage.demands)
        if name == "body" and state.options.get("pause"):
            self.schedule(("pause", state.instance), self.now + state.options["pause"]["at"], "pause", state)

    def _timer(self, token):
        action, arg = self.timers.pop(token)
        if action == "submit":
            self._submitted(arg)
            self.clock.tracker.published.discard(token)
            self.clock.queue._revisions.pop((token, 0), None)
        elif action == "cancel":
            raise StopRun(Failure("INCOMPLETE", "cancelled", str(self.now), actual=self.now))
        elif action == "pause":
            pause = arg.options["pause"]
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
        if state.template.attrs.get("traits", {}).get("invalidate"):
            self.cache.invalidate(tuple(self.resources.persistent.values()))
        if "invalidate" in state.options:
            self.cache.invalidate([frame.storage[sid] for sid in state.options["invalidate"]])
        if key.purpose == "receive":
            msg = frame.matcher.arrive(state.template.attrs["message"])
            self.record("receive", eid, message=msg)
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

    def settle(self, finished, wakeups, switching):
        if wakeups.published:
            self.scan_host = True
        for eid in finished:
            state = self.active[eid]
            if eid in switching:
                self.record("saved" if switching[eid] == "save" else "resumed", eid)
            elif state.stages:
                self.phase(state)
            elif not state.next_wave:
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
        """Flush zero stages as one batch before any new admission."""
        finished = sorted((k for k, s in self.clock.active.items() if not s.remaining), key=sort_key)
        if not finished:
            return False
        switching = self.clock.switching.copy()
        self.settle(finished, self.clock.complete(finished), switching)
        return True

    def estimate(self):
        updates = self.clock.reestimate()
        if isinstance(updates, Failure):
            raise StopRun(updates)
        for notice in updates:
            self.record("estimate", notice.execution, due=notice,
                        speed=self.clock.active[notice.execution].speed)

    def _interval(self, interval, phase=None):
        self.resource_work.update(interval.consumed)
        self.record("interval", interval.key, part=interval, phase=phase or self.active[interval.key].phase)

    def advance(self):
        self.estimate()
        switching = self.clock.switching.copy()
        pending = self.clock.queue._pending.values()
        if not pending:
            self.stall()
        time = min(t.time_ns for t in pending)
        self.budget("time", time, ("advance", time))
        self.account(("advance", time))
        self.deferred_memory = []
        for device, rows in self.vm.arbiter.sm.items():
            busy = sum(bool(row["blocks"]) for row in rows)
            self.sm_time[device] += Fraction((time-self.now) * busy, len(rows))
        batch, progress, wakeups = self.clock.advance()
        for interval in progress.intervals:
            self._interval(interval, switching.get(interval.key))
        for snapshot in self.deferred_memory:
            self.record("memory", snapshot=snapshot)
        self.deferred_memory = None
        self.settle(progress.finished, wakeups, switching)

    def stall(self):
        for frame in self.frames:
            for k in frame.templates:
                if k not in frame.submitted:
                    self.edges.setdefault(frame.eid(k), [
                        frame.eid(p) for p in frame.dependencies(k) if p not in frame.completed])
            for state in frame.pending():
                eid = state.instance
                for signal in self.clock.tracker.waiting.get(eid, {}).values():
                    self.edges.setdefault(eid, []).append(signal_owner(signal, signal))
                for member in frame.group(state.key):
                    if member != state.key and member not in frame.started:
                        self.edges.setdefault(eid, []).append(frame.eid(member))
        failure = WaitAnalyzer.analyze(self.edges)
        self.record("stall", waiting=self.edges, limits=self.vm.arbiter.limits,
                    holders=tuple(self.vm.arbiter.held))
        raise StopRun(failure)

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
                                fallback=state.fallback,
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
            if self.stop_at and self.stop_at(boundary):
                # The checkpoint already retains any legal cross-update state.
                self.frames.clear()
                return True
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
            if self.simulator.compact and len(self.trace.changes) >= self.next_check:
                self.next_check = len(self.trace.changes) + 2048
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
                if rss > self.rss_bytes or monotonic() - self.started_at > self.wall_seconds:
                    raise StopRun(Failure("PENDING", "simulation_budget", "run",
                                          required=(self.wall_seconds, self.rss_bytes)))
            self.edges = {}
            if self.instant():
                continue
            if (not self.sequence.drain and self.nframes == self.total and
                    all(s in self.trace.signals for s in self.frames[-1].terminals)):
                self.boundary()
                break
            # A serial primitive boundary changes rates but cannot release a host slot.
            if self.scan_host or not self.clock.active:
                if self.submit():
                    continue
                self.scan_host = False
            if self.admit():
                continue
            expanded = self.boundary()
            self.retire()
            if self.frames and not expanded:
                self.advance()

    def run(self):
        failure = None
        try:
            self.execute()
            model = self.simulator.performance
            if model and model.isolated:
                used = {p.basis.id for p in self.binder.primitives.values() if p.source == "isolated"}
                unused = set(model.isolated) - used
                if unused:
                    raise InputError("unmatched", "microbenchmarks", sorted(unused))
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
            if self.vm:
                arbiter = self.vm.arbiter
                for owner in tuple(arbiter.held):
                    arbiter.release(owner)
                self.record("rollback", slots=arbiter.free, sm=arbiter.sm)
        peaks = {}
        if self.vm:
            for key, pool in self.vm.memory.domains.items():
                peaks[key] = dict(total=pool.peak, live=pool.live_peak, pinned=pool.pinned_peak,
                                  snapshot=pool.peak_snapshot)
        host_peak = self.peak_host if self.sequence.limits.host_bytes is not None else None
        stats = dict(events=self.events, resident=self.peak_resident, host_bytes=host_peak,
                     sequence_key=digest(self.sequence),
                     host=self.host, updates=len(self.trace.boundaries), limits=self.sequence.limits)
        if self.now:
            capacity = self.vm.arbiter.capacity
            stats["resource_utilization"] = {k: v / (capacity[k]*self.now)
                                             for k,v in self.resource_work.items() if v}
            stats["sm_residency"] = {k: v/self.now for k, v in self.sm_time.items()}
        return self.trace.seal(self.now, peaks, stats, failure)
