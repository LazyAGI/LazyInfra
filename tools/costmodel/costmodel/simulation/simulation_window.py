"""A finite frontier of per-rank host queues over a shared executable template."""
from array import array
from collections import Counter, defaultdict, deque
from heapq import heappush, heappop
from struct import pack
from dataclasses import dataclass, field, replace

from ..common.contracts import ExecutionId, Failure, InstructionId, SignalId
from ..planning.ir import complete
from .run_record import ActivityMeter, StopRun, activity_tags
from .runtime_binding import MessageMatcher, ShapeEnv


@dataclass
class InstructionState:
    instance: ExecutionId
    frame: object
    host_ns: int
    submitted: bool = False
    ready_ns: object = None
    start_ns: object = None
    bound: object = None
    ports: dict = field(default_factory=dict)
    stages: deque = field(default_factory=deque)
    phase: str = ""
    fallback: bool = False
    cache: tuple = ()
    grid: object = None
    next_wave: object = None
    activity: tuple = ()
    thread: object = None

    def __post_init__(self):
        # One execution belongs to one immutable rank program for its lifetime.
        frame = self.frame
        self.key = frame.rows.key(self.instance) if type(self.instance) is int else self.instance.instruction
        self.row = self.key.call if frame.rows else self.key
        index = frame.rows.columns.profile[self.row] if frame.rows else self.key
        self.template = frame.templates[index]
        self.message = frame.channels.get(self.row) if frame.rows else self.template.attrs.get("direct")
        self.profile = index if frame.summary else None
        self.bound = frame.run.profiles.get(self.profile, self.bound)
        self.program = frame.plan.ranks[self.key.rank]
        self.launch = self.program.launches[self.row]
        self.fetch = frame.fetches.get(self.row)
        self.options = frame.options(self.row)
        self.barrier = self.key.purpose != "submit" and self.row in frame.joint


class JournalSummary:
    """Fold a drain's ordinal event journal without retaining per-launch objects."""
    events = ("register", "submit", "submitted", "ready", "start", "phase", "finish",
              "publish", "blocked", "transfer", "receive")

    def __init__(self, columns):
        from hashlib import sha256
        self.codes = {name:i for i,name in enumerate(self.events)}
        self.finished = array("Q",[0])*len(columns.rank)
        self.cause = array("i",[-1])*len(columns.rank)
        self.counts = [0]*len(self.events)
        self.journal = sha256()
        self.meters = defaultdict(ActivityMeter)
        self.gaps = []
        self.starts = {}

    def record(self, now, kind, i, state):
        code = self.codes.get(kind)
        if code is None:
            return
        self.counts[code] += 1
        self.journal.update(pack("<QIB",now,i,code))
        if kind == "ready" and state.ports:
            parents = state.ports.values() if type(state.instance) is int else state.frame.plan.predecessors[i]
            self.cause[i] = max(parents, key=self.finished.__getitem__)
        elif kind == "start":
            self.starts.setdefault((0, 0, state.key.rank), now)
            gap = now-state.ready_ns
            if gap and (len(self.gaps)<64 or gap > self.gaps[0][0]):
                heappush(self.gaps,(gap,i))
                if len(self.gaps)>64:
                    heappop(self.gaps)
        elif kind in ("phase", "finish"):
            tags = activity_tags(state.template, state.phase) if kind == "phase" else ()
            self.meters[state.key.rank].change(now, i, state.activity, tags)
            state.activity = tags
            if kind == "finish":
                self.finished[i] = now

    def stats(self, terminals):
        path = []
        j = max(terminals,key=terminals.get).instruction.call
        while j>=0:
            path.append(j)
            j = self.cause[j]
        gaps = tuple(sorted(self.gaps,reverse=True))
        return dict(first_starts=self.starts, path=tuple(reversed(path)), critical=tuple(i for _,i in gaps),
                    waits=gaps, exposure={r:m.partition for r,m in self.meters.items()},
                    events_by_kind=dict(zip(self.events,self.counts)),
                    event_digest=self.journal.hexdigest())


class Frame:
    """Templates and queue cursors, with state objects only for expanded instructions."""
    def __init__(self, run, plan, number):
        self.run = run
        self.plan = plan
        self.rows = plan.base.packed
        # A row's identity and dynamic progress are never part of a shared service template.
        self.summary = bool(self.rows and run.simulator.compact)
        self.templates = self.rows.prototypes if self.rows else plan.base.instructions
        self.channels = {m.call:m for m in plan.channels} if self.rows else {}
        self.number = number
        self.cycle, self.attempt = divmod(number, len(run.sequence.updates))
        self.update = run.sequence.updates[self.attempt]
        self.position = Counter()
        self.multiqueue = plan.multiqueue
        self.queue_position = defaultdict(Counter)
        # Submission releases the thread and its dependent heads. Device
        # admission independently returns one slot shared by all issuers.
        self.host_waiters = defaultdict(set)
        self.slot_waiters = defaultdict(set)
        self.cursors = defaultdict(Counter)
        self.fetches = {f.command:f for p in plan.ranks.values() for f in p.fetches}
        self.submitted = set()
        self.completed = set()
        self.started = set()
        self.qualified = {}
        self.env = ShapeEnv(run.clock.tracker)
        self.matcher = MessageMatcher(plan)
        self.mesh = run.binder.grouping(plan.base.training, self.update.get("visible"))
        self.groups = defaultdict(list)
        self.arrivals = defaultdict(list)
        self.producers = {}
        self.decision = {}
        joints = {(f.group,f.serial) for f in self.fetches.values() if f.group is not None}
        self.local_host = bool(plan.schedule.order and not self.fetches and not self.update.get("bindings"))
        for k, t in (() if self.rows else self.templates.items()):
            launch = plan.ranks[k.rank].launches[k]
            options = self.options(k)
            if k.purpose == "submit" or launch.wait_device or options or (launch.host_after and not self.multiqueue):
                self.local_host = False
            joint = t.attrs.get("runtime", {}).get("joint")
            if k.purpose == "submit" or joint:
                token = t.attrs["group"], t.attrs["serial"]
                self.groups[token].append(k)
                if joint or options.get("joint"):
                    joints.add(token)
            self.producers.update(dict.fromkeys(t.writes.values(), k))
            for symbol in (*options.get("publish", {}), *options.get("route_counts", {})):
                self.decision[k.rank, t.wave, symbol] = k
            if number and (t.attrs.get("semantic", {}).get("cold_start_only") or options.get("once")):
                self.completed.add(k)
                self.submitted.add(k)
        self.joint = {k: self.groups[token] for token in joints for k in self.groups[token]}
        self.fixed = plan.schedule.fixed_submit
        queue_type = deque if self.fixed else dict.fromkeys
        self.pending = {t:queue_type(k for k in seq if k not in self.submitted) for t,seq in plan.threads.items()}
        if self.rows and self.multiqueue:
            self.row_submitted = bytearray(len(self.rows.columns.rank))
        self.lane_tail = {}
        self.bridges = {}
        # Skip cold-only launches without dropping FIFO order on either
        # side of a skipped launch, including the next update's first head.
        if self.multiqueue and run.total > 1:
            for rank, program in plan.ranks.items():
                for lane, stream in program.streams.items():
                    last = None
                    skipped = False
                    for key in stream:
                        if key in self.submitted:
                            skipped = True
                            continue
                        if skipped and last is not None:
                            self.bridges[key] = last
                        last = key
                        skipped = False
                    if last is not None:
                        self.lane_tail[rank, lane] = last
        self.remaining = sum(map(len,self.pending.values()))
        # All references to a launch in this attempt share its immutable ID.
        # These indexes live only as long as the frame, never on the plan.
        self._instances = {}
        self._signals = {}
        self.terminals = tuple(self.signal(s) for s in plan.terminals)
        self.final = {s.instruction.call:s for s in self.terminals} if self.rows else {}
        self.storage = {}
        self.done = False

    def options(self, key):
        if self.rows:
            return {}
        runtime = self.templates[key].attrs.get("runtime", {})
        override = self.update.get("bindings", {}).get(key)
        return dict(runtime, **override) if override else runtime

    @staticmethod
    def _shareable(k):
        # Counts are type-checked on construction. Other fields may carry
        # equal but differently encoded values, including nested signed zeros.
        return type(k) is InstructionId and type(k.stage) is type(k.operation) is type(k.purpose) is str

    def eid(self, k):
        if self.rows and type(k) is int:
            if self.summary:
                return k
            k = self.rows.key(k)
        share = self._shareable(k)
        if share and k in self._instances:
            return self._instances[k]
        wave = self.rows.columns.wave[k.call] if self.rows else self.templates[k].wave
        instance = ExecutionId(self.run.config, self.run.sequence.index, self.cycle, self.attempt, wave, k)
        if share:
            self._instances[k] = instance
        return instance

    def signal(self, signal):
        share = (type(signal) is SignalId and type(signal.result) is type(signal.phase) is str
                 and self._shareable(signal.instruction) and signal.execution is None)
        if share and signal in self._signals:
            return self._signals[signal]
        bound = replace(signal, execution=self.eid(signal.instruction))
        if share:
            self._signals[signal] = bound
        return bound

    def outputs(self, key):
        if self.summary:
            return (key,)
        eid = self.eid(key)
        if self.rows:
            return self.final.get(key) or self.signal(complete(eid.instruction)), ("finished", eid)
        signals = [self.signal(s) for s in self.templates[key].provides]
        if key.purpose in ("send", "receive"):
            channel = self.plan.channels[self.templates[key].attrs["message"]]
            signals.append(self.signal(channel.safe if key.purpose == "send" else channel.readable))
        return (*signals, ("finished",eid))

    def arbitration_key(self, key, instance):
        """An explicit replay of a column row retains its ordinal at both admissions."""
        return key if self.rows else self.templates[key].attrs.get("ordinal", instance)

    def prior_lane(self, key, lane):
        """An early update boundary may leave a stream's tail on a different host queue."""
        if not self.multiqueue or not self.number:
            return
        for prior in self.run.frames:
            if prior is self:
                break
            tail = prior.lane_tail.get((key.rank, lane))
            if tail is not None and tail not in prior.submitted:
                yield prior, tail

    def host_parents(self, key, launch):
        yield from launch.host_after
        if key in self.bridges:
            yield self.bridges[key]

    def missing_host(self, k):
        if self.rows:
            launch = self.plan.ranks[self.rows.columns.rank[k]].launches[k]
            return [self.eid(p) for p in launch.host_after if not self.row_submitted[p]]
        launch = self.plan.ranks[k.rank].launches[k]
        missing = [self.eid(p) for p in self.host_parents(k, launch) if p not in self.submitted]
        if self.number and self.multiqueue:
            missing.extend(frame.eid(p) for frame, p in self.prior_lane(k, launch.stream))
        missing.extend(self.eid(s.instruction) for s in launch.wait_device
                       if self.signal(s) not in self.run.clock.tracker.published)
        t = self.templates[k]
        if k.purpose == "submit":
            group = t.attrs["group"]
            cursor = self.cursors[k.rank][group]
            if cursor != t.attrs["serial"]:
                missing.extend(self.eid(p) for p in self.groups[group, cursor] if p.rank == k.rank)
        for ref, producer in self.options(k).get("host_counts", {}).items():
            if getattr(ref, "memory", None) == "device" and not (
                    self.templates[producer].kind == "copy" and
                    self.templates[producer].attrs.get("protocol") == "D2H"):
                raise StopRun(Failure("REJECTED", "host_copy", str(k), actual=producer,
                                      required=ref, causes=(self.eid(producer),self.eid(k))))
            if (self.eid(producer), ref) not in self.env.values:
                missing.append(self.eid(producer))
        timers = (self.timer(name) for _, name in self.options(k).get("host_timers", ()))
        missing.extend(t for t in timers if t not in self.run.clock.tracker.published)
        return missing

    def timer(self, name):
        return "timer", self.number, name

    def slot(self, key):
        rank = self.rows.columns.rank[key] if self.rows else key.rank
        return self.options(key).get("host_slot", ("host", rank))

    def dependencies(self, key):
        yield from self.plan.predecessors[key]
        if self.rows:
            return
        yield from self.options(key).get("wait", ())
        launch = self.plan.ranks[key.rank].launches[key]
        yield from (s.instruction for s in launch.wait_device)
        fetch = self.fetches.get(key)
        if fetch and fetch.trigger is None:
            yield from (s.instruction for s in fetch.demand)

    def safe(self, key):
        """Check queue capacity without changing cursors or leases."""
        if self.fixed:
            # Ordered plans must encounter actual backpressure in locked order.
            return True
        arbiter = self.run.vm.arbiter
        if arbiter.free.get(self.slot(key)) == 0:
            return True
        active = {(s.frame, s.key): s for s in self.run.active.values() if s.start_ns is None}
        held = frozenset((*active, (self, key)))
        work = list(held)
        host, gates, slots = {}, {}, {}
        groups = {}
        while work:
            job = frame, k = work.pop()
            if job in slots:
                continue
            slots[job] = frame.slot(k)
            group = frozenset((frame, p) for p in frame.group(k))
            if group not in groups:
                groups[group] = set()
                work.extend(group - slots.keys())
            deps = {(frame, p) for p in frame.dependencies(k)
                    if p not in frame.started and p not in frame.completed}
            launch = frame.plan.ranks[k.rank].launches[k]
            # The last registered execution on this lane may belong to a
            # different update, even when the template key is identical.
            if self.run.nframes > 1:
                if job in active:
                    previous = active[job].ports.get("stream", (None, None))[1]
                else:
                    previous = self.run.tails.get((k.rank, launch.stream))
                tail = self.run.active.get(previous)
                if tail and tail.start_ns is None and tail.frame is not frame:
                    deps.add((tail.frame, tail.key))
            host[job] = set()
            gates[job] = set()
            if job not in held:
                host[job] = {(frame, p) for p in frame.host_parents(k, launch) if p not in frame.submitted}
                host[job].update(frame.prior_lane(k, launch.stream))
                # A joint cursor advances on start. Device signals and counts
                # require publication; missing_host checks the actual time.
                barriers = {s.instruction for s in launch.wait_device}
                barriers.update(frame.options(k).get("host_counts", {}).values())
                if k.purpose == "submit" and (serial := frame.templates[k].attrs["serial"]):
                    prior = frame.groups[frame.templates[k].attrs["group"], serial - 1]
                    barriers.update(p for p in prior if p.rank == k.rank and p in frame.joint)
                gates[job] = {(frame, p) for p in barriers if p in frame.templates
                              and p not in frame.started and p not in frame.completed}
                deps.update(gates[job])
            groups[group].update(deps)
            work.extend(deps | host[job])
        return self._can_release(held, groups, host, gates, slots, arbiter.limits)

    def _can_release(self, held, groups, host, gates, slots, limits):
        """Check capacity using only the prerequisites of currently occupied slots.

        Before the next joint start only that group and its missing host ancestors
        need to issue. Other speculative submissions can only consume capacity.
        """
        frontier = [(frozenset(), held)]
        seen = set()
        while frontier:
            done, held = frontier.pop()
            if (done, held) in seen:
                continue
            seen.add((done, held))
            if len(seen) % 256 == 0:
                self.run.check_budget()
            used = Counter(slots[j] for j in held)
            while True:
                if len(done) == len(slots):
                    return True
                choices = []
                immediate = set()
                for group, parents in groups.items():
                    if group <= done or not parents <= done:
                        continue
                    required = set()
                    pending = list(group - held)
                    while pending:
                        job = pending.pop()
                        if job not in required and job not in done and job not in held:
                            required.add(job)
                            pending.extend(host[job])
                    if any(not gates[j] <= done for j in required):
                        continue
                    demand = Counter(slots[j] for j in required)
                    if any(used[s] + n > limits.get(s, 1) for s, n in demand.items()):
                        continue
                    if required <= group:
                        # Reuse each released slot before trying speculative work.
                        immediate.update(group)
                    else:
                        choices.append((group, required))
                if not immediate:
                    break
                used.subtract(slots[j] for j in immediate & held)
                done = done | immediate
                held = held - immediate
            for group, required in choices:
                frontier.append((done | group, (held | required) - group))
        return False

    def pending_deps(self, key):
        waiting = []
        for member in self.group(key):
            if member != key and member not in self.submitted and self.missing_host(member):
                waiting.append(self.eid(member))
            waiting.extend(self.eid(p) for p in self.dependencies(member) if p not in self.completed)
        return waiting

    def select(self, thread):
        deferred = None
        arbiter = self.run.vm.arbiter
        for key in self.pending[thread]:
            missing = self.missing_host(key) if self.multiqueue or not self.local_host else ()
            if not missing and self.safe(key):
                # A different queue on the same host thread can still run.
                # Keep the blocked candidate to report the wait if none can.
                if not self.fixed and arbiter.free.get(slot := self.slot(key)) == 0 and arbiter.limits[slot]:
                    if deferred is None:
                        deferred = key
                    continue
                return key
            if self.local_host and missing:
                # The fixed head will recheck all gates at its next wake.
                self.host_waiters[missing[0]].add(thread)
            self.run.edges[self.eid(key)] = missing or self.pending_deps(key)
            if self.fixed:
                break
        return deferred

    def ports(self, key):
        parents = self.plan.predecessors[key]
        if self.summary:
            return {p:p for p in parents}
        if self.rows:
            required = self.rows.columns.deps(key)
            ports = {("dependency", n): self.outputs(p)[0] for n, p in enumerate(required)}
            tail = self.plan.predecessors.tail[key]
            prev = self.eid(tail) if tail >= 0 else None
        else:
            t = self.templates[key]
            required = {s.instruction:s for s in reversed(t.requires)}
            ports = {}
            for name, material in t.reads.items():
                source = self.producers[material]
                signal = required.get(source, self.templates[source].provides[0])
                ports["read", name] = self.signal(signal)
            seen = set(ports.values())
            for n, s in enumerate(t.requires):
                token = self.signal(s)
                if token not in seen:
                    seen.add(token)
                    ports["dependency", n] = token
            prev = self.run.tails.get((key.rank, self.plan.ranks[key.rank].launches[key].stream))
        options = self.options(key)
        ports.update({("order", p): ("finished", self.eid(p)) for p in parents if p not in required})
        ports.update({("runtime", p): ("finished", self.eid(p)) for p in options.get("wait", ())})
        ports.update({("timer", t): self.timer(t) for t in options.get("timers", ())})
        if prev is not None:
            ports["stream"] = ("finished", prev)
        ports.update({("external", s): s for s in options.get("signals", ())})
        return ports

    def append(self, state):
        queue = self.pending[state.thread]
        if self.fixed:
            queue.popleft()
        else:
            del queue[state.row]
        self.qualified.pop(state.row)
        self.position[state.key.rank] += 1
        if self.multiqueue:
            self.queue_position[state.key.rank][state.thread] += 1
            self.run.threads.update(self.host_waiters.pop(state.instance, ()))
        if self.rows:
            if self.multiqueue:
                self.row_submitted[state.row] = 1
            return
        key, lane = state.key, state.launch.stream
        old = self.run.tails.get((key.rank, lane))
        # Active updates can still register late readers on other threads.
        # Retire clears their signals except for the last tail on each lane.
        oldest = self.run.frames[0]
        if old and (old.cycle, old.attempt) < (oldest.cycle, oldest.attempt):
            self.run.clock.tracker.published.discard(("finished", old))
        self.run.tails[key.rank, lane] = state.instance
        self.submitted.add(key)
        self.advance_group(key, joint=False)

    def advance_group(self,key,joint):
        if key.purpose == "submit" and (key in self.joint) == joint:
            self.cursors[key.rank][self.templates[key].attrs["group"]] += 1

    def group(self, k):
        return self.joint.get(k,(k,))

    def inputs(self, state):
        condition = state.program.conditions.get(state.key)
        symbols = condition.symbols if condition else ()
        if "payload_expr" in state.options:
            symbols = (*symbols, *state.options["payload_expr"].symbols)
        counts = {}
        missing = []
        for ref in symbols:
            producer = state.options.get("counts", {}).get(ref)
            if producer is None:
                producer = self.decision.get((state.key.rank, state.template.wave, ref))
            if producer is None and hasattr(ref, "value_id"):
                producer = next((p for p in state.template.predecessors
                                 if self.templates[p].attrs.get("local", (None,))[0] ==
                                 ref.value_id.node.index), None)
            source = self.eid(producer) if producer is not None else ("scalar", ref)
            if producer is not None and (source, ref) in self.env.values:
                counts[ref] = self.env.values[source, ref]
            else:
                missing.append(source)
        return counts, tuple(missing)
