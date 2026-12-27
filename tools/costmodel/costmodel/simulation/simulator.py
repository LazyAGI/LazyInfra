"""Finite all-rank simulation over a verified executable and one virtual machine."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from fractions import Fraction
import os
import resource
import sys
from time import monotonic
from dataclasses import replace

from ..common.contracts import (ExecutionId, Failure, Fields, Incompatible, InputError, SignalId, count, digest, dumps,
                                freeze, sort_key)
from ..model.workload import Sequence
from ..planning.executable import PlanVerifier
from .arbiter import Admission, Member, Request
from .memory import MemoryPool, PoolPolicy, Reservation
from .run_record import Boundary, Limits, ReplaySequence, StopRun, TraceRecorder, WaitAnalyzer, signal_owner
from .runtime_binding import LineCache, RuntimeBinder
from .simulation_resources import Resources
from .simulation_window import Frame, InstructionState, JournalSummary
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
        settings = dict(pools=pools, slots=slots, capacity=capacity, loads=loads,
                        initial_cache=initial_cache, catalog=catalog, domains=domains)
        for name,table in settings.items():
            setattr(self,name,freeze(table or {}))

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


def _ordered(requests):
    if len(requests) > 1:
        requests.sort(key=lambda row: row[0].order())
    return requests


def _peak_rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _current_rss():
    """Only needed when an earlier process peak already exceeds the limit."""
    if sys.platform == "linux":
        with open("/proc/self/statm", "rb") as source:
            return int(source.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    if sys.platform == "darwin":
        import ctypes
        # sys/proc_info.h: PROC_PIDTASKINFO (4), struct proc_taskinfo starts
        # with virtual and resident byte counts, followed by 80 bytes of stats.
        info = (ctypes.c_uint64 * 12)()
        size = ctypes.sizeof(info)
        read = ctypes.CDLL(None).proc_pidinfo(os.getpid(), 4, ctypes.c_uint64(0), info, size)
        if read == size:
            return info[1]
    return None


class SimulationRun:
    wall_seconds = 1800
    rss_bytes = 8 * 2**30

    def __init__(self, simulator, plan, sequence, stop_at=None):
        self.started_at = monotonic()
        self.initial_rss_peak = _peak_rss()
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
        self.summary = None
        self.threads = set()
        self.ready = {}
        self.blocked = defaultdict(dict)
        self.profiles = {}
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
        self.resource_work = Counter()
        self.clock = self.vm = None
        self.deferred_memory = None
        self.cache = LineCache(simulator.initial_cache)
        self.binder = RuntimeBinder(simulator.performance, catalog=simulator.catalog)

    @property
    def now(self):
        return self.clock.now if self.clock else 0

    def record(self, kind, instance=None, **detail):
        if self.summary and instance is not None:
            row = instance.instruction.call if isinstance(instance, ExecutionId) else instance
            self.summary.record(self.now, kind, row, self.active.get(instance))
            if self.simulator.compact:
                if kind == "publish" and row in self.frames[0].final:
                    self.trace.signals[self.frames[0].final[row]] = self.now
                return
        if kind == "start" and "slots" in detail:
            detail["slots"] = Fields(detail["slots"])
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
        if self.plan.base.packed and any(u.get("bindings") for u in self.sequence.updates):
            # Runtime overrides address individual instructions, not shared profiles.
            self.plan = self.plan.materialize()
            if isinstance(self.plan, Failure):
                raise StopRun(self.plan)
        if not self.plan.terminals:
            raise StopRun(Failure("PENDING", "terminals", "plan"))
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
        if sim.compact and self.total == 1 and self.sequence.drain:
            self.clock.progress.flush = self._interval
            self.clock.local_rates = bool(sim.performance and sim.performance.mode=="theory")
        self.resources = Resources(self)
        self.accounted = 0
        if self.sequence.limits.host_bytes is not None:
            self.host["templates"] = len(dumps((self.plan,replace(self.sequence,limits=Limits()))).encode())
            self.account("templates")
        for pool in memory:
            pool.on_change = self.resources.snapshot
            self.resources.snapshot(pool.snapshot())
        if self.plan.base.packed is not None:
            if self.total != 1 or not self.sequence.drain:
                raise StopRun(Failure("PENDING","window","column bindings"))
            self.clock.progress.summary = sim.compact
            if sim.compact:
                self.clock.queue.on_stale = None
            self.vm.memory.summary = sim.compact
            for pool in memory:
                pool.summary = sim.compact and pool.pools == {"default":PoolPolicy(ideal=True)}
            self.summary = JournalSummary(self.plan.base.columns)
        self.expand()
        if self.sequence.cancel_ns is not None:
            self.schedule(("cancel",), self.sequence.cancel_ns, "cancel", None)

    def schedule(self, token, time, action, arg):
        if token in self.timers:
            raise StopRun(Failure("INVALID_INPUT", "duplicate_timer", str(token)))
        self.timers[token] = action, arg
        if time == self.now:
            if action != "submit":
                self.clock.tracker.publish((token,))
            self._timer(token)
        else:
            self.clock.queue.schedule(token, time, 1)

    def expand(self):
        self.threads.update(self.plan.threads)
        frame = Frame(self, self.plan, self.nframes)
        self.nframes += 1
        self.frames.append(frame)
        frame.storage.update(self.resources.persistent)
        self.record("update", number=frame.number, origin=self.now, terminals=frame.terminals,
                    overflow=frame.update.get("overflow", False))
        if frame.number == 0:
            self.resources.enter(frame)
        if frame.mesh:
            self.record("grouping", number=frame.number, slots=frame.mesh.slots,
                        migrations=frame.mesh.migrations)
        for key, receive in frame.matcher.posted.items():
            self.record("post", frame.eid(key.call if frame.rows else receive), message=key)
        for name, spec in frame.update.get("timers", {}).items():
            offset = spec["ns"] if isinstance(spec, Mapping) else spec
            self.schedule(frame.timer(name), self.now + count(offset), "timer", spec)
        for k in sorted(frame.completed, key=sort_key):
            self.clock.tracker.publish(frame.outputs(k))
        self.account(("update", frame.number))

    def _register(self, frame, key, thread, eid, qualified):
        self.budget("resident", len(self.active)+1, eid)
        state = InstructionState(eid, frame, qualified, thread=thread, ports=frame.ports(key))
        self.active[eid] = self.ready[eid] = state
        self.peak_resident = max(self.peak_resident, len(self.active))
        self.clock.tracker.register(eid, state.ports)
        self.record("register", eid, ports=state.ports, stream=state.launch.stream,
                    priority=state.launch.priority, thread=thread,
                    position=(frame.queue_position[state.key.rank][thread] if frame.multiqueue
                              else frame.position[state.key.rank]),
                    phase=state.template.phase, stage=state.template.stage, kind_name=state.template.kind,
                    original=state.template.attrs.get("local"), physical=state.template.cost.accesses)
        cost = self.resources.host_cost(state)
        for port, signal in state.ports.items():
            if signal in self.clock.tracker.published:
                self.record("wake", eid, port=port, signal=signal, immediate=True)
        self.record("submit", eid, thread=thread, qualified=qualified, cost=cost)
        self.busy[thread] = state
        self.schedule(("submitted", eid), self.now + cost, "submit", state)
        self.account(("expand", eid))

    def submit(self):
        ready = []
        occupied = set(self.busy)
        threads, self.threads = sorted(self.threads, key=sort_key), set()
        for frame in self.frames:
            for thread in threads if frame.local_host and len(self.frames) == 1 else self.plan.threads:
                if thread in occupied or not frame.pending[thread]:
                    continue
                # Keep each host queue in update order through its last submit.
                occupied.add(thread)
                k = frame.select(thread)
                if k is None:
                    continue
                eid = frame.eid(k)
                qualified = frame.qualified.setdefault(k, self.now)
                resource = frame.slot(k)
                arbiter = self.vm.arbiter
                if (frame.summary and not frame.multiqueue and arbiter.free.get(resource) == 0
                        and arbiter.limits[resource]):
                    # Another rank on the same thread can wake before this slot is released.
                    if eid not in self.waits:
                        self.waits[eid] = resource
                        self.record("blocked", eid)
                    continue
                rank = frame.rows.columns.rank[k] if frame.rows else k.rank
                launch = self.plan.ranks[rank].launches[k]
                key = frame.arbitration_key(k, eid)
                req = Request(("submit",eid), (Member(key, launch.priority, qualified, rank),), {resource: 1})
                ready.append((req, frame, k, thread, eid, qualified))
        changed = False
        for req, frame, k, thread, eid, qualified in _ordered(ready):
            if changed and not frame.safe(k):
                self.threads.add(thread)
                continue
            result, = self.vm.admit([req])
            if result.status == "START":
                self._register(frame, k, thread, eid, qualified)
                changed = True
            else:
                self.block(eid, result)
                if frame.multiqueue:
                    frame.slot_waiters[result.reason].add(thread)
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
        if eid in self.active:
            reason = "memory" if isinstance(result.detail, Reservation) else result.reason
            if reason == "residency":
                reason = "grid", result.detail
            self.blocked[reason][eid] = self.active[eid]
        resource = ("resource", result.reason, eid)
        self.edges[eid] = [resource]
        holders = [owner[1] if isinstance(owner, tuple) else owner for owner in result.holders]
        for owner in result.holders:
            if hasattr(owner, "generation"):
                block = self.vm.memory.pool(owner).blocks[owner]
                self.edges[owner] = [signal_owner(a, a) for a in block.accesses]
        self.edges[resource] = holders
        if self.waits.get(eid) != result:
            self.waits[eid] = result
            self.record("blocked", eid, admission=result, holders=holders)

    def resolve(self, state):
        bindings, missing = state.frame.inputs(state)
        if missing:
            self.edges[state.instance] = missing
            return
        options = state.options
        if "bitmap" in options:
            group = state.template.attrs["group"], state.template.attrs["serial"]
            flags = []
            for peer in state.frame.groups[group]:
                for ref, producer in state.frame.options(peer)["bitmap"].items():
                    pair = state.frame.eid(producer), ref
                    if pair not in state.frame.env.values:
                        self.edges[state.instance] = [pair[0]]
                        return
                    flags.append(bool(state.frame.env.values[pair]))
            options = dict(options, union=any(flags))
        if state.key.purpose in ("send","receive"):
            message = state.frame.plan.messages[state.template.attrs["message"]]
            if state.key.purpose == "receive":
                message = state.frame.matcher.sent.get(message.key)
                if message is None:
                    return
            options = dict({"payload": message.payload}, **options)
        state.bound = self.binder.resolve(state.template, bindings, instance=state.instance,
            options=options, condition=state.program.conditions.get(state.key), mesh=state.frame.mesh)
        if state.profile is not None:
            self.profiles[state.profile] = state.bound
        self.record("bind", state.instance, instruction=state.bound)
        self.resources.select(state)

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
            trial = trial and triggered and not state.fallback
            if missing:
                self.edges[state.instance] = [signal_owner(s, s) for s in missing]
        return "trial" if trial else "wait"

    def requests(self):
        seen = set()
        waiting = self.clock.tracker.waiting
        ready, self.ready = self.ready, {}
        for eid,state in ready.items():
            if state.bound is None:
                self.resolve(state)
                if state.bound is None:
                    self.ready[eid] = state
                    continue
            if state.ready_ns is None and state.submitted and eid not in waiting and not state.fetch:
                state.ready_ns = self.now
                self.record("ready", eid)
        for eid,state in ready.items():
            if state.start_ns is not None:
                state.grid = state.next_wave or state.grid
                mode = "wave" if state.next_wave else "restore"
                yield self.resources.request([state], restore=True), [state], mode
                continue
            if eid in seen or not state.submitted or eid in waiting:
                continue
            frame = state.frame
            peers = ([self.active.get(frame.eid(k)) for k in frame.joint[state.row]]
                     if state.row in frame.joint else [state])
            if any(not s or not s.bound or not s.submitted or s.instance in waiting for s in peers):
                continue
            seen.update(s.instance for s in peers)
            mode = "demand"
            if any(s.fetch for s in peers):
                mode = self._fetch(peers)
                if mode == "wait":
                    self.ready[eid] = state
                    continue
                for peer in peers:
                    if peer.ready_ns is None:
                        peer.ready_ns = self.now
                        self.record("ready", peer.instance, mode=mode)
            yield self.resources.request(peers, trial=mode == "trial"), peers, mode


    def fits(self, frame, candidate, trial):
        """Check the next mandatory group after a proposed prefetch."""
        shadow = trial.shadow(self.simulator.reserve_bytes)
        peers = []
        for key in frame.group(candidate):
            probe = InstructionState(frame.eid(key), frame, self.now)
            counts, missing = frame.inputs(probe)
            if missing or "bitmap" in probe.options:
                return False
            probe.bound = self.binder.resolve(probe.template, counts, instance=probe.instance,
                options=probe.options, condition=probe.program.conditions.get(key), mesh=frame.mesh)
            peers.append(probe)
            for parent in self.plan.predecessors[key]:
                eid = frame.eid(parent)
                if eid in shadow.held and "lease_until" not in frame.options(parent):
                    shadow.release(eid)
        return shadow._admit(self.resources.request(peers), self.now).status == "START"

    def guard(self, request, states):
        trial = self.vm.arbiter.shadow(self.simulator.reserve_bytes)
        result, = trial.admit([request])
        if result.status != "START":
            return result
        limit = self.plan.schedule.policy.get("staging_bytes")
        for peer in states:
            frame = peer.frame
            if limit is not None:
                sizes = sum(m.size for m in request.memory if m.device == peer.key.rank)
                sizes += sum(block.size for pool in self.vm.memory.domains.values()
                             for aid, block in pool.blocks.items() if aid in self.staged and aid.device == peer.key.rank)
                if sizes > limit:
                    return Admission(request.key, "FALLBACK", "staging_bytes")
            # Verify the next mandatory operation of every stream, including joint partners.
            for stream in peer.program.streams.values():
                key = next((k for k in stream if k not in frame.started and k not in frame.completed
                            and k not in frame.fetches and k not in frame.group(peer.key)), None)
                if key is not None and not self.fits(frame, key, trial):
                    return Admission(request.key, "FALLBACK", "mandatory", detail=(key,))

    def admit(self):
        rows = _ordered(list(self.requests()))
        changed = False
        for offset, (request,states,mode) in enumerate(rows):
            state = states[0]
            if mode != "restore":
                self.budget("events", self.events + len(states), state.instance)
            decision = self.guard(request, states) if request.prefetch else None
            if decision is None:
                decision, = self.vm.admit([request])
            if decision.status == "FALLBACK":
                for s in states:
                    self.ready[s.instance] = s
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
            if self.clock.instant:
                for req, peers, _ in rows[offset+1:]:
                    self.ready[req.key] = peers[0]
                break
        return changed

    def start(self, state, decision, mode):
        eid = state.instance
        self.vm.arbiter.release(("submit", eid))
        self.threads.add(state.thread)
        if state.frame.multiqueue:
            self.threads.update(state.frame.slot_waiters.pop(state.frame.slot(state.row), ()))
        state.start_ns = self.now
        self.events += 1
        direct = state.message
        if state.key.purpose == "send" or direct:
            message = direct or state.template.attrs["message"]
            peer = self.plan.channels[message].receive
            dynamic = "payload" in state.options or "payload_expr" in state.options
            msg = state.frame.matcher.match((message, state.key, peer), state.bound.payload if dynamic else None,
                                            state.options.get("wire"))
            self.record("transfer", eid, message=msg, receive=eid if direct else state.frame.eid(peer))
        state.frame.advance_group(state.key, joint=True)
        state.stages.extend(self.resources.stages(state, decision))
        if not state.frame.rows:
            state.frame.started.add(state.key)
        self.record("start", eid, admission=decision, qualified=state.ready_ns,
                    mode=mode, slots=self.vm.arbiter.free)
        self.phase(state)
        self.account(("start", eid))

    def phase(self, state):
        # Network work requires every endpoint's device waits and launch.
        # Record only after the slowest body and protocol tail have drained.
        if state.barrier and state.stages[0][0] in ("body", "record"):
            frame = state.frame
            group = frame.joint[state.row]
            arrived = frame.arrivals[group[0]]
            arrived.append(state)
            if len(arrived) == len(group):
                for peer in frame.arrivals.pop(group[0]):
                    self._phase(peer)
        else:
            self._phase(state)

    def _phase(self, state):
        name, stage = state.stages.popleft()
        state.phase = name
        stage.continuing = bool(state.stages)
        if not state.stages and not state.next_wave:
            stage.signals = state.frame.outputs(state.row)
        self.clock.start(state.instance, stage)
        if self.clock.progress.summary and stage.profile and stage.profile.basis.totals:
            self.resource_work.update(stage.profile.basis.totals)
        self.record("phase", state.instance, name=name, duration=stage.duration,
                    demands=stage.demands)
        if name == "body" and state.options.get("pause"):
            self.schedule(("pause", state.instance), self.now + state.options["pause"]["at"], "pause", state)

    def _timer(self, token):
        action, arg = self.timers.pop(token)
        if action == "submit":
            thread = arg.thread
            del self.busy[thread]
            arg.submitted = True
            arg.frame.append(arg)
            self.threads.add(thread)
            self.ready[arg.instance] = arg
            self.record("submitted", arg.instance, thread=thread)
            self.clock.tracker.published.discard(token)
            self.clock.queue._revisions.pop((token, 1), None)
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
        frame,eid,key = state.frame,state.instance,state.key
        self.waits.pop(eid,None)
        direct = state.message
        if key.purpose == "receive" or direct:
            msg = frame.matcher.arrive(direct or state.template.attrs["message"])
            self.record("receive",eid,message=msg)
        if state.cache:
            self.cache.complete(*state.cache)
            # A same-tick final reader may already have dropped the last reference.
            expired = [line[0] for _, line in state.cache[1]
                       if line[0] not in self.vm.memory.pool(line[0]).blocks]
            self.cache.invalidate(expired)
        if state.template.attrs.get("traits", {}).get("invalidate"):
            self.cache.invalidate(self.resources.persistent.values())
        if "invalidate" in state.options:
            self.cache.invalidate({frame.storage[sid] for sid in state.options["invalidate"]})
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
        if state.template.attrs.get("traits", {}).get("state_commit"):
            attrs = state.template.attrs
            semantics = attrs["semantic"]
            versions = tuple(frame.number * semantics["period"] + n for n in semantics["versions"])
            self.record("state_commit", eid, name=attrs["state"], versions=versions)
        self.record("finish", eid, start_ns=state.start_ns)
        del self.active[eid]
        self.clock.queue._revisions.pop((eid,0), None)
        frame.remaining -= 1
        if not frame.rows:
            frame.completed.add(key)

    def settle(self, finished, wakeups, switching):
        if wakeups.published and (not self.frames[-1].local_host or len(self.frames) > 1):
            self.threads.update(self.plan.threads)
        for eid in finished:
            state = self.active[eid]
            if eid in switching:
                if switching[eid] == "save":
                    self.ready[eid] = state
                self.record("saved" if switching[eid] == "save" else "resumed", eid)
            elif state.stages:
                self.phase(state)
            elif state.next_wave:
                self.ready[eid] = state
            else:
                self.finish(state)
        released = self.vm.arbiter.released
        if self.blocked:
            released.add("memory")
            for resource in sorted(self.blocked.keys() & released, key=sort_key):
                self.ready.update(self.blocked.pop(resource, ()))
        released.clear()
        for signal in wakeups.published:
            if isinstance(signal, SignalId):
                self.record("publish", signal.execution, signal=signal)
            elif type(signal) is int:
                self.record("publish", signal)
        for target, port, signal in wakeups.ports:
            self.ready[target] = self.active[target]
            self.record("wake", target, port=port, signal=signal)
        for token in wakeups.published:
            if token in self.timers:
                self._timer(token)

    def instant(self):
        """Flush zero stages as one batch before any new admission."""
        finished = sorted(self.clock.instant,key=sort_key)
        switching = self.clock.switching.copy()
        self.settle(finished, self.clock.complete(finished), switching)

    def estimate(self):
        updates = self.clock.reestimate()
        if isinstance(updates, Failure):
            raise StopRun(updates)
        for notice in updates or ():
            self.record("estimate", notice.execution, due=notice,
                        speed=self.clock.active[notice.execution].speed)

    def _interval(self, interval, phase=None):
        self.resource_work.update(interval.consumed)
        self.record("interval", interval.key, part=interval, phase=phase or self.active[interval.key].phase)

    def advance(self):
        if not self.clock.local_rates or self.clock.dirty:
            self.estimate()
        switching = self.clock.switching.copy()
        if not self.clock.queue._pending:
            self.stall()
        time = self.clock.queue.next_time()
        self.budget("time", time, ("advance", time))
        self.account(("advance", time))
        self.deferred_memory = []
        batch, progress, wakeups = self.clock.advance()
        for interval in progress.intervals:
            self._interval(interval, switching.get(interval.key))
        for snapshot in self.deferred_memory:
            self.record("memory", snapshot=snapshot)
        self.deferred_memory = None
        self.settle(progress.finished, wakeups, switching)

    def stall(self):
        grouped = defaultdict(list)
        for state in self.active.values():
            grouped[state.frame].append(state)
        prior = {}
        for frame in self.frames:
            for thread, queue in frame.pending.items():
                previous = None
                for k in queue:
                    if thread in prior:
                        deps = prior[thread]
                    elif frame.fixed and previous is not None:
                        deps = [previous]
                    elif frame.multiqueue:
                        deps = frame.missing_host(k)
                        slot = frame.slot(k)
                        if not deps and self.vm.arbiter.free.get(slot) == 0:
                            deps = [owner[1] for owner in self.vm.arbiter.owners[slot]]
                    else:
                        deps = frame.pending_deps(k)
                    previous = frame.eid(k)
                    self.edges.setdefault(previous, deps)
                if queue and frame is not self.frames[-1]:
                    tail = ("queue", thread, frame.number)
                    self.edges[tail] = [frame.eid(k) for k in queue]
                    prior[thread] = [tail]
            for state in grouped[frame]:
                eid = state.instance
                for signal in self.clock.tracker.waiting.get(eid, {}).values():
                    self.edges.setdefault(eid, []).append(signal_owner(signal, signal))
                for member in frame.group(state.row):
                    if member != state.row and member not in frame.started:
                        self.edges.setdefault(eid, []).append(frame.eid(member))
        failure = WaitAnalyzer.analyze(self.edges)
        self.record("stall", waiting=self.edges, limits=self.vm.arbiter.limits,
                    holders=tuple(self.vm.arbiter.held))
        raise StopRun(failure)

    def snapshot(self, frame):
        """Record continuation-relevant state before retiring the completed self."""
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
        cursors = {f.number: {r: (f.position[r], dict(f.cursors[r]), dict(f.queue_position[r]) if f.multiqueue else ())
                              for r in self.plan.ranks}
                   for f in self.frames if f.remaining}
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
                                terminals, {} if self.summary else self.snapshot(frame))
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
        while self.frames and self.frames[0].done and not self.frames[0].remaining:
            frame = self.frames.pop(0)
            for name in frame.update.get("timers", {}):
                token = frame.timer(name)
                if token not in self.timers:
                    self.clock.tracker.published.discard(token)
                    self.clock.queue._revisions.pop((token, 1), None)
            for k in frame.completed:
                eid = frame.eid(k)
                self.clock.tracker.published.difference_update(frame.outputs(k)[:-1])
                if eid not in self.tails.values():
                    self.clock.tracker.published.discard(("finished",eid))

    def check_budget(self):
        rss = _peak_rss()
        if rss > self.rss_bytes and rss == self.initial_rss_peak:
            # A historical high-water mark never decays. Enforce absolute
            # residency instead, retaining the stricter peak on read failure.
            try:
                current = _current_rss()
            except (OSError, ImportError, AttributeError, IndexError, ValueError):
                current = None
            if current and current > 0:
                rss = current
        if rss > self.rss_bytes or monotonic() - self.started_at > self.wall_seconds:
            raise StopRun(Failure("PENDING", "simulation_budget", "run",
                                  required=(self.wall_seconds, self.rss_bytes)))

    def execute(self):
        self.initialize()
        while self.frames:
            if self.simulator.compact and self.events >= self.next_check:
                self.next_check = self.events + 2048
                self.check_budget()
            if not self.blocked:
                self.edges.clear()
            if self.clock.instant:
                self.instant()
                continue
            if (not self.sequence.drain and self.nframes == self.total and
                    all(s in self.trace.signals for s in self.frames[-1].terminals)):
                self.boundary()
                break
            # A serial primitive boundary changes rates but cannot release a host slot.
            if self.threads and self.submit():
                continue
            if self.ready and self.admit():
                continue
            if self.frames[-1].done or len(self.trace.signals) >= len(self.frames[-1].terminals):
                expanded = self.boundary()
                self.retire()
                if expanded or not self.frames:
                    continue
            self.advance()

    def run(self):
        failure = None
        try:
            self.execute()
            if self.simulator.compact:
                self.check_budget()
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
                if pool.summary:
                    self.record("memory", snapshot=pool.peak_snapshot)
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
            arbiter = self.vm.arbiter
            stats["sm_residency"] = {k: Fraction(v + arbiter.occupied[k]*self.now, self.now*len(arbiter.sm[k]))
                                     for k,v in arbiter.sm_time.items()}
        if self.summary and self.trace.boundaries:
            stats.update(self.summary.stats(self.trace.boundaries[-1].terminals))
        return self.trace.seal(self.now, peaks, stats, failure)
