"""A finite frontier of per-rank host queues over a shared executable template."""
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace

from ..common.contracts import ExecutionId, Failure
from ..planning.pipeline import delayable
from .run_record import StopRun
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

    def __post_init__(self):
        # One execution belongs to one immutable rank program for its lifetime.
        self.key = self.instance.instruction
        rank = self.frame.ranks[self.key.rank]
        self.template = self.frame.templates[self.key]
        self.program = rank.program
        self.launch = self.program.launches[self.key]
        self.fetch = rank.fetches.get(self.key)
        self.options = self.frame.options(self.key)


class RankState:
    def __init__(self, program, templates):
        self.program = program
        self.active = {}
        self.tails = {}
        self.position = 0
        self.cursors = defaultdict(int)
        self.selected = deque()
        self.age = {}
        self.dispatched = 0
        self.dynamic = {k for segment in program.segments for k in segment.instructions}
        self.delayable = {k for k in self.dynamic if delayable(templates[k])}
        self.fetches = {f.command: f for f in program.fetches}


class Frame:
    """Templates and queue cursors, with state objects only for expanded instructions."""
    def __init__(self, run, plan, number):
        self.run = run
        self.plan = plan
        self.templates = plan.base.instructions
        self.number = number
        self.cycle, self.attempt = divmod(number, len(run.sequence.updates))
        self.update = run.sequence.updates[self.attempt]
        self.origin = run.now
        self.ranks = {r: RankState(p, self.templates) for r,p in plan.ranks.items()}
        self.submitted = set()
        self.completed = set()
        self.started = set()
        self.qualified = {}
        self.heads = defaultdict(int)
        self.locked = {}
        self.env = ShapeEnv(run.clock.tracker)
        self.matcher = MessageMatcher(plan)
        self.mesh = run.binder.grouping(plan.base.training, self.update.get("visible"))
        self.groups = defaultdict(list)
        self.producers = {}
        self.decision = {}
        self.joins = set()
        for rank, state in self.ranks.items():
            for k in state.program.queue:
                t = self.templates[k]
                if k.purpose == "submit":
                    token = t.attrs["group"], t.attrs["serial"]
                    self.groups[token].append(k)
                    if self.options(k).get("joint"):
                        self.joins.add(token)
                for material in t.writes.values():
                    self.producers[material] = k
                for symbol in (*self.options(k).get("publish", {}), *self.options(k).get("route_counts", {})):
                    self.decision[rank, t.wave, symbol] = k
                if number and self.once(k):
                    self.completed.add(k)
                    self.submitted.add(k)
            self.joins.update((f.group, f.serial) for f in state.fetches.values() if f.group is not None)
        self.ordered = self._ordered()
        self.terminals = tuple(self.signal(s) for s in plan.terminals)
        self.storage = {}
        self.done = False

    def _ordered(self):
        """Every wait decreases this global order, including waits for a full queue."""
        policy = self.plan.schedule.policy
        if (not policy.get("fixed_submit") or not policy.get("topological_submit")
                or self.joins or self.update.get("bindings")
                or any(r.dynamic or r.fetches for r in self.ranks.values())):
            return False
        position = {k: i for i, k in enumerate(self.plan.base.order)}
        return (all(position[a] < position[b] for q in self.plan.threads.values()
                    for a, b in zip(q, q[1:])) and
                all(not self.options(k) and all(position[p] < position[k] for p in self.dependencies(k))
                    for k in position))

    def options(self, key):
        runtime = self.templates[key].attrs.get("runtime", {})
        override = self.update.get("bindings", {}).get(key)
        return dict(runtime, **override) if override else runtime

    def once(self, k):
        return self.templates[k].attrs.get("semantic", {}).get("cold_start_only") or self.options(k).get("once")

    def eid(self, k):
        return ExecutionId(self.run.config, self.run.sequence.index, self.cycle, self.attempt,
                           self.templates[k].wave, k)

    def signal(self, signal):
        return replace(signal, execution=self.eid(signal.instruction))

    def outputs(self, key):
        signals = [self.signal(s) for s in self.templates[key].provides]
        if key.purpose in ("send", "receive"):
            channel = self.plan.channels[self.templates[key].attrs["message"]]
            signals.append(self.signal(channel.safe if key.purpose == "send" else channel.readable))
        return tuple(signals)

    def missing_host(self, k):
        launch = self.plan.ranks[k.rank].launches[k]
        missing = [self.eid(p) for p in launch.host_after if p not in self.submitted]
        missing.extend(self.eid(s.instruction) for s in launch.wait_device
                       if self.signal(s) not in self.run.clock.tracker.published)
        t = self.templates[k]
        if k.purpose == "submit":
            group = t.attrs["group"]
            cursor = self.ranks[k.rank].cursors[group]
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
        for _, action in self.options(k).get("host_timers", ()):
            if self.timer(action) not in self.run.clock.tracker.published:
                missing.append(self.timer(action))
        return missing

    def timer(self, name):
        return "timer", self.number, name

    def slot(self, key):
        return self.options(key).get("host_slot", ("host", key.rank))

    def dependencies(self, key):
        yield from self.plan.predecessors[key]
        yield from self.options(key).get("wait", ())
        launch = self.plan.ranks[key.rank].launches[key]
        yield from (p for p in launch.host_after if p not in self.submitted)
        yield from (s.instruction for s in launch.wait_device)
        if key in self.ranks[key.rank].fetches:
            yield from (s.instruction for s in self.ranks[key.rank].fetches[key].demand)

    def safe(self, key, choice=None):
        """Try the whole atomic segment without changing cursors or leases.
        Commands need every predecessor. A full queue needs one releasable holder.
        """
        if self.ordered and len(self.run.frames) == 1:
            return True
        segment = choice.segment.instructions if choice else (key,)
        roots = {(self, p) for item in segment for p in self.dependencies(item)
                 if p not in self.started and p not in self.completed and p not in segment}
        if not roots:
            return True
        holder = (self, key)
        trial = self.slot(key)
        held = defaultdict(set)
        held[trial].add(holder)
        for state in self.run.active.values():
            if state.start_ns is None:
                held[state.frame.slot(state.key)].add((state.frame, state.key))
        blocked = {holder: roots}
        work = list(roots)
        while work:
            job = work.pop()
            if job in blocked:
                continue
            frame, k = job
            parents = {(frame, p) for p in frame.dependencies(k)
                       if p not in frame.completed and p not in frame.started}
            blocked[job] = parents
            work.extend(parents)
            slot = frame.slot(k)
            if job not in held[slot] and k not in frame.submitted:
                # A later command in this segment cannot bypass a local producer.
                if frame is self and job in roots and slot == trial:
                    return False
                if len(held[slot]) >= self.run.vm.arbiter.limits.get(slot, 1):
                    parents.add(slot)
                    work.extend(held[slot])
        available = set()
        while True:
            prior = len(available)
            available.update(k for k, parents in blocked.items() if parents <= available)
            if holder in available:
                return True
            available.update(slot for slot, owners in held.items() if available.intersection(owners))
            if len(available) == prior:
                return False

    def prioritize(self, choices):
        rank = self.ranks[choices[0].instructions[0].rank]
        limit = self.plan.schedule.policy.get("max_delay", 2)

        def order(segment):
            key = segment.instructions[0]
            since = rank.age.setdefault(key, rank.dispatched)
            delayed = key in rank.delayable
            urgent = delayed and (rank.dispatched - since >= limit or any(
                key in self.plan.predecessors[k] for k in rank.active))
            return (not urgent, delayed, -(segment.path or 0), since, segment.key)

        ready = sorted(choices, key=order)
        first = ready[0]
        pending = next((s for s in ready if s.instructions[0] in rank.delayable), None)
        if pending and pending != first and not self.run.fits(self, first.instructions):
            return pending
        return first

    def select(self, thread):
        """Only commit a dynamic segment after the first admission succeeds."""
        queue = self.plan.threads[thread]
        while self.heads[thread] < len(queue) and queue[self.heads[thread]] in self.submitted:
            self.heads[thread] += 1
        seen = set()
        locked = self.locked.get(thread)
        fixed = self.plan.schedule.policy.get("fixed_submit")
        candidates = (locked[0],) if locked else (queue[i] for i in range(self.heads[thread], len(queue)))
        for k in candidates:
            if k in self.submitted:
                continue
            state = self.ranks[k.rank]
            choice = None
            if not locked and k in state.dynamic:
                if k.rank in seen:
                    continue
                seen.add(k.rank)
                published = {sig for item in self.completed for sig in self.templates[item].provides}
                choice = state.program.dispatch(self.submitted, published, state.cursors,
                                                state.position, state.tails, k if fixed else None,
                                                self.prioritize if self.plan.schedule.policy.get("delay_dw") else None)
                if not choice:
                    if fixed:
                        break
                    continue
                k = choice.segment.instructions[0]
            missing = self.missing_host(k)
            if not missing and self.safe(k, choice):
                return k, choice
            self.run.edges[self.eid(k)] = missing or [
                self.eid(p) for p in self.dependencies(k) if p not in self.completed]
            if fixed:
                break
        return None

    def commit(self, key, choice):
        if choice:
            state = self.ranks[key.rank]
            state.dispatched += 1
            state.selected.extend(choice.segment.instructions)
            self.locked[state.program.thread] = state.selected
            self.run.record("dispatch", self.eid(key), choice=choice)

    def ports(self, key):
        t = self.templates[key]
        ports = {}
        for name, material in t.reads.items():
            source = self.producers[material]
            signal = next((s for s in t.requires if s.instruction == source),
                          self.templates[source].provides[0])
            ports["read", name] = self.signal(signal)
        for n, s in enumerate(t.requires):
            token = self.signal(s)
            if token not in ports.values():
                ports["dependency", n] = token
        for p in self.plan.predecessors[key]:
            if p not in t.predecessors:
                ports["order", p] = ("finished", self.eid(p))
        for p in self.options(key).get("wait", ()):
            ports["runtime", p] = ("finished", self.eid(p))
        for timer in self.options(key).get("timers", ()):
            ports["timer", timer] = self.timer(timer)
        prev = self.run.tails.get((key.rank, self.plan.ranks[key.rank].launches[key].stream))
        if prev is not None:
            ports["stream"] = ("finished", prev)
        for s in self.options(key).get("signals", ()):
            ports["external", s] = s
        return ports

    def append(self, key, thread):
        rank = self.ranks[key.rank]
        if rank.selected and key == rank.selected[0]:
            rank.selected.popleft()
            if not rank.selected:
                del self.locked[thread]
        lane = self.plan.ranks[key.rank].launches[key].stream
        rank.tails[lane] = key
        old = self.run.tails.get((key.rank, lane))
        if old and (old.cycle, old.attempt) != (self.cycle, self.attempt):
            self.run.clock.tracker.published.discard(("finished", old))
        self.run.tails[key.rank, lane] = self.eid(key)
        rank.position += 1
        self.submitted.add(key)
        if key.purpose == "submit" and (self.templates[key].attrs["group"],
                                        self.templates[key].attrs["serial"]) not in self.joins:
            rank.cursors[self.templates[key].attrs["group"]] += 1

    def group(self, k):
        if k.purpose == "submit":
            attrs = self.templates[k].attrs
            index = attrs["group"], attrs["serial"]
            if index in self.joins:
                return self.groups[index]
        return (k,)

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
            if producer is None:
                missing.append(("scalar", ref))
            else:
                pair = self.eid(producer), ref
                if pair in self.env.values:
                    counts[ref] = self.env.values[pair]
                else:
                    missing.append(pair[0])
        return counts, tuple(missing)

    def pending(self):
        for rank in self.ranks.values():
            yield from rank.active.values()
