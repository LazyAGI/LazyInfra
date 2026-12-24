"""A finite frontier of per-rank host queues over a shared executable template."""
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace

from ..common.contracts import ExecutionId, Failure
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
    reservation: object = None
    fallback: bool = False
    cache: tuple = ()
    pause: object = None

    @property
    def key(self):
        return self.instance.instruction

    @property
    def template(self):
        return self.frame.templates[self.key]

    @property
    def program(self):
        return self.frame.ranks[self.key.rank].program

    @property
    def launch(self):
        return self.program.launches[self.key]

    @property
    def options(self):
        return self.frame.options(self.key)


class RankState:
    def __init__(self, program):
        self.program = program
        self.active = {}
        self.tails = {}
        self.position = 0
        self.cursors = defaultdict(int)
        self.selected = deque()
        self.dynamic = {k for segment in program.segments for k in segment.instructions}
        self.fetches = {f.command: f for f in program.fetches}

    def ready(self, tracker):
        for state in self.active.values():
            if state.submitted and state.start_ns is None and state.instance not in tracker.waiting:
                yield state


class Frame:
    """Templates and queue cursors, with state objects only for expanded instructions."""
    def __init__(self, run, plan, number, templates):
        self.run = run
        self.plan = plan
        self.templates = templates
        self.number = number
        self.cycle, self.attempt = divmod(number, len(run.sequence.updates))
        self.update = run.sequence.updates[self.attempt]
        self.origin = run.now
        self.ranks = {r: RankState(p) for r,p in plan.ranks.items()}
        self.submitted = set()
        self.completed = set()
        self.started = set()
        self.qualified = {}
        self.selected = {}
        self.heads = defaultdict(int)
        self.env = ShapeEnv(run.clock.tracker)
        self.matcher = MessageMatcher(plan)
        self.mesh = run.binder.grouping(plan.base.training, self.update.get("visible"))
        self.groups = defaultdict(list)
        self.producers = {}
        self.launches = {}
        self.decision = {}
        self.joins = set()
        for rank, state in self.ranks.items():
            for k in state.program.queue:
                t = templates[k]
                self.launches[k] = state.program.launches[k]
                if k.purpose == "submit":
                    self.groups[t.attrs["group"], t.attrs["serial"]].append(k)
                for material in t.writes.values():
                    self.producers[material] = k
                for symbol in (*self.options(k).get("publish", {}), *self.options(k).get("route_counts", {})):
                    self.decision[rank, t.wave, symbol] = k
                if number and self.once(k):
                    self.completed.add(k)
                    self.submitted.add(k)
                if k in state.fetches:
                    f = state.fetches[k]
                    if f.group is not None:
                        self.joins.add((f.group, f.serial))
        self.terminals = tuple(self.signal(s) for s in plan.terminals)
        self.storage = {}
        self.done = False

    def options(self, key):
        runtime = self.templates[key].attrs.get("runtime", {})
        override = self.update.get("bindings", {}).get(key)
        if override:
            return dict(runtime, **override)
        return runtime

    def once(self, k):
        return k.operation == "Initialize" or self.options(k).get("once")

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
        launch = self.launches[k]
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
                    self.templates[producer].id.operation == "D2H"):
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

    def select(self, thread):
        """Keep a selected segment intact. Skip unavailable dynamic segments."""
        if thread in self.selected:
            return self.selected[thread]
        queue = self.plan.threads[thread]
        candidates = []
        seen = set()
        while self.heads[thread] < len(queue) and queue[self.heads[thread]] in self.submitted:
            self.heads[thread] += 1
        for index in range(self.heads[thread], len(queue)):
            k = queue[index]
            if k in self.submitted:
                continue
            state = self.ranks[k.rank]
            if k not in state.dynamic:
                if not candidates:
                    self.selected[thread] = k
                    return k
                break
            if k.rank in seen:
                continue
            seen.add(k.rank)
            if state.selected:
                self.selected[thread] = state.selected[0]
                return state.selected[0]
            published = {sig for item in self.completed for sig in self.templates[item].provides}
            choice = state.program.dispatch(self.submitted, published, state.cursors,
                                            state.position, state.tails)
            if choice:
                candidates.append((choice.segment.key, k.rank, choice))
        if candidates:
            _, rank, chosen = min(candidates)
            state = self.ranks[rank]
            state.selected.extend(chosen.segment.instructions)
            self.run.record("dispatch", self.eid(state.selected[0]), choice=chosen)
            self.selected[thread] = state.selected[0]
            return state.selected[0]
        return None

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
        prev = self.run.tails.get((key.rank, self.launches[key].stream))
        if prev is not None:
            ports["stream"] = ("finished", prev)
        for s in self.options(key).get("signals", ()):
            ports["external", s] = s
        return ports

    def append(self, key, thread):
        rank = self.ranks[key.rank]
        if rank.selected and key == rank.selected[0]:
            rank.selected.popleft()
        lane = self.launches[key].stream
        rank.tails[lane] = key
        old = self.run.tails.get((key.rank, lane))
        if old and (old.cycle, old.attempt) != (self.cycle, self.attempt):
            self.run.clock.tracker.published.discard(("finished", old))
        self.run.tails[key.rank, lane] = self.eid(key)
        rank.position += 1
        self.selected.pop(thread, None)
        self.submitted.add(key)
        if key.purpose == "submit":
            rank.cursors[self.templates[key].attrs["group"]] += 1

    def group(self, state):
        k = state.key
        if k.purpose != "submit":
            return (k,)
        index = state.template.attrs["group"], state.template.attrs["serial"]
        if state.options.get("joint") or index in self.joins:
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
