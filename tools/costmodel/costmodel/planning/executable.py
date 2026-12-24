"""Immutable stream binding and static validation. All clocks belong to the simulator."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..common.contracts import Failure, Incompatible, Record, SignalId, digest, require, sort_key
from .compiler import PlanCompiler as BaseCompiler
from .ir import PlanVerifier as BaseVerifier
from .pipeline import select_segment
from .schedule import Device, Domain, topology


@dataclass(frozen=True)
class Sync(Record):
    signal: SignalId
    command: object
    stream: int
    host_ns: int
    device_ns: int
    kind: str

    def at(self, producer_execution):
        """Signal generation always follows the producer, including remote waits."""
        return replace(self, signal=replace(self.signal, execution=producer_execution))


@dataclass(frozen=True)
class Launch(Record):
    stream: int
    priority: object
    submit_ns: int
    host_after: tuple
    wait_device: tuple
    queue_depth: int


@dataclass(frozen=True)
class Channel(Record):
    message: object
    send: object
    receive: object
    safe: SignalId
    readable: SignalId


@dataclass(frozen=True)
class Condition(Record):
    instruction: object
    symbols: tuple
    alternatives: tuple
    inputs: tuple
    join: tuple
    successors: tuple
    stream: int
    reserved: tuple
    selector: str


@dataclass(frozen=True)
class Dispatch(Record):
    segment: object
    positions: Mapping
    previous: Mapping


@dataclass(frozen=True)
class RankProgram(Record):
    rank: int
    thread: object
    queue: tuple
    streams: Mapping
    priorities: Mapping
    launches: Mapping
    records: tuple
    waits: tuple
    receives: Mapping
    warmup: int
    units: tuple
    segments: tuple
    fetches: tuple
    conditions: Mapping
    services: Mapping

    def next_segment(self, submitted, published, cursors):
        return select_segment(self.segments, submitted, published, cursors)

    def dispatch(self, submitted, published, cursors, next_position, tails):
        """Emit a delta against a runtime snapshot. Previously issued positions are fixed."""
        chosen = self.next_segment(submitted, published, cursors)
        if chosen is None:
            return None
        previous = {}
        ends = dict(tails)
        for key in chosen.instructions:
            lane = self.launches[key].stream
            if lane in ends:
                previous[key] = ends[lane]
            ends[lane] = key
        positions = {key: i for i, key in enumerate(chosen.instructions, next_position)}
        return Dispatch(chosen, positions, previous)


@dataclass(frozen=True)
class ExecutablePlan(Record):
    base: object
    schedule: object
    ranks: Mapping
    threads: Mapping
    channels: Mapping
    predecessors: Mapping
    storage: object
    terminals: tuple
    source: str = "synthetic"
    schema: str = "D06.v1"

    @property
    def fingerprint(self):
        return digest(self)

    @property
    def messages(self):
        return self.base.messages


def _fail(exc, base):
    item = exc.failure
    chain = item.actual if isinstance(item.actual, tuple) else (item.actual,)
    return replace(item, work=base.work, causes=tuple(x for x in chain if x is not None)
                   or (item.location,), actual=item.actual if item.actual is not None else item.location)


def _schema(exc, base):
    return Failure("REJECTED", "schema", "bind", work=base.work, actual=str(exc),
                   causes=(type(exc).__name__,))


def _coverage(expected, actual, where):
    seen = set(actual)
    require(expected == seen and len(actual) == len(seen), "coverage", where,
            (len(actual), tuple(sorted(expected ^ seen, key=sort_key))), len(expected))


def _ordered(edges, queues, where):
    indices = {k: i for seq in queues.values() for i, k in enumerate(seq)}
    for a, b, reason in edges:
        require(indices[a] < indices[b], reason, where, (b, a), (a, b))


def _schedule(domain, schedule):
    """Reject incomplete or externally supplied invalid combinations before binding."""
    ts = domain.instructions
    streams, queues = schedule.streams, schedule.queues
    _coverage(set(ts), [k for seq in streams.values() for k in seq], "streams")
    _coverage(set(ts), [k for seq in queues.values() for k in seq], "queues")
    require(set(schedule.priorities) == set(streams), "priority", "streams")
    lanes = schedule.placement
    host = {k: (thread, i) for thread, seq in queues.items() for i, k in enumerate(seq)}
    for k in ts:
        require(host[k][0] == domain.threads[k.rank], "thread", k, host[k][0])
    _ordered(domain.calls, queues, "communication")
    for r, dev in schedule.devices.items():
        occupied = {lane for rank, lane in streams if rank == r}
        require(len(occupied) == domain.counts.get(r, len(occupied)), "lock", r, len(occupied))
        require(domain.pinned[r] <= occupied, "lock", r, tuple(sorted(occupied)))
        for unit in domain.units[r]:
            rank, lane = lanes[unit[0]]
            require(r == rank and lane in domain.allowed[unit] and
                    all(lanes[k] == (r, lane) for k in unit), "stream", unit, (rank, lane))
            level = schedule.priorities[r, lane]
            require(level in domain.allowed[unit][lane], "priority", unit, level)
    require(set(queues) <= set(domain.threads.values()) and all(queues.values()), "thread", "queues")
    for lane, seq in streams.items():
        require(seq, "stream", lane)
        for a, b in zip(seq, seq[1:]):
            require(a not in domain.atomic or domain.atomic[a] == b, "atomic", lane, (a, b))
        require(seq[-1] not in domain.atomic, "atomic", lane, (seq[-1],))
    if domain.fixed_submit:
        canonical = domain._host_order(streams, schedule.priorities)
        require(queues == {k: tuple(v) for k, v in canonical.items()}, "lock", "submit", tuple(queues))
    return lanes


def _channels(base, ts):
    sources, destinations = {}, {}
    for k, t in ts.items():
        if k.purpose == "send":
            sources[t.attrs["message"]] = k
        if k.purpose == "receive":
            destinations[t.attrs["message"]] = k
    channels = {}
    for key, msg in base.messages.items():
        require(key == msg.key and key in sources and key in destinations, "message", key, key)
        src, dst = sources[key], destinations[key]
        require(src in ts[dst].predecessors, "message", key, (src, dst))
        if msg.credit is not None:
            require(msg.credit in destinations and destinations[msg.credit] in ts[src].predecessors,
                    "credit", key, (msg.credit, src))
        for prev in msg.after:
            require(prev in destinations and destinations[prev] in ts[src].predecessors,
                    "message", key, (prev, src))
        channels[key] = Channel(key, src, dst, SignalId(src, "safe", key.block, "complete"),
                                SignalId(dst, "readable", key.block, "complete"))
    return channels


def _sync(ts, lanes, devices):
    records, waits, seen = defaultdict(list), defaultdict(list), set()
    for k, t in ts.items():
        for signal in dict.fromkeys(t.requires):
            producer = signal.instruction
            if lanes[k] == lanes[producer]:
                continue
            if signal not in seen:
                dev = devices[producer.rank]
                records[producer.rank].append(Sync(signal, producer, lanes[producer][1],
                                                  dev.host_record_ns, dev.record_ns, "record"))
                seen.add(signal)
            dev = devices[k.rank]
            waits[k.rank].append(Sync(signal, k, lanes[k][1], dev.host_wait_ns, dev.wait_ns, "wait"))
    return records, waits


def _conditional(t, lane, successors, spec, base):
    expr = t.cost.expression or t.attrs.get("expr")
    symbols = getattr(expr, "symbols", ())
    choices = getattr(expr, "branches", ())
    selector = "shape"
    args = spec.get("condition")
    if args:
        symbols = args.get("symbols", symbols)
        choices = args.get("branches", choices)
        selector = args.get("selector", selector)
    elif "migration" in t.attrs:
        selector = "wave"
        choices = (t.attrs["migration"],)
    elif t.id.purpose == "submit" and t.attrs.get("bitmap"):
        selector = "union"
        choices = ("execute", "skip") if t.attrs.get("skipped") else ("execute",)
    if not (args or choices or symbols):
        return None
    if args:
        require(choices, "condition", t.id)
        ids = tuple(v["id"] for v in choices)
        require(len(set(ids)) == len(ids), "condition", t.id, ids)
    held = list(spec.get("retain", ()))
    for m in t.reads.values():
        if m in base.storage.bindings:
            held.append(base.storage.bindings[m])
    if args:
        for branch in choices:
            held.extend(branch.get("retain", ()))
    require(t.provides, "condition", t.id)
    return Condition(t.id, symbols, choices, t.requires, t.provides, successors,
                     lane, tuple(dict.fromkeys(held)), selector)


def _storage(base, programs, spec):
    """Lift reservation to the fetch, extend use to actual readers and unresolved joins."""
    objects = dict(base.storage.objects)
    extra = defaultdict(list)
    for rank, program in programs.items():
        for fetch in program.fetches:
            for sid in fetch.target:
                require(sid in objects and sid.device == rank, "storage", fetch.command, sid)
                item = objects[sid]
                objects[sid] = replace(item, acquire=fetch.command)
                extra[sid].extend((fetch.command, fetch.reader))
        for k, condition in program.conditions.items():
            for sid in condition.reserved:
                extra[sid].append(k)
        for k in program.queue:
            for sid in spec[k].get("retain", ()):
                extra[sid].append(k)
    for sid, readers in extra.items():
        require(sid in objects, "storage", sid, tuple(readers))
        item = objects[sid]
        uses = tuple(dict.fromkeys((*item.release, *readers)))
        objects[sid] = replace(item, release=uses)
    acquire, release = defaultdict(list), defaultdict(list)
    for sid, item in objects.items():
        acquire[item.acquire].append(sid)
        for k in item.release:
            release[k].append(sid)
    return replace(base.storage, objects=objects, acquire=acquire, release=release)


def _dependencies(domain, programs, schedule):
    """Separate host and device nodes. A device wait alone permits early submission."""
    ts = domain.instructions
    nodes = {(i, k): set() for k in ts for i in (0, 1)}
    device = {k: set(t.predecessors) for k, t in ts.items()}
    for k in ts:
        nodes[1, k].add((0, k))
        nodes[0, k].update((0, p) for p in domain.host[k])
        for signal in programs[k.rank].launches[k].wait_device:
            p = signal.instruction
            require(p in ts and signal in ts[p].provides, "host_wait", k, (signal, k))
            nodes[0, k].add((1, p))
    for thread, seq in schedule.queues.items():
        for a, b in zip(seq, seq[1:]):
            nodes[0, b].add((0, a))
    for program in programs.values():
        dynamic = {k: i for i, segment in enumerate(program.segments) for k in segment.instructions}
        for seq in program.streams.values():
            for a, b in zip(seq, seq[1:]):
                # Interleaved cross-unit edges are appended when the unit is selected.
                if dynamic.get(a) == dynamic.get(b):
                    device[b].add(a)
        for a, b in domain.locks.get("order", ()):
            if a.rank == program.rank:
                require(schedule.placement[a] == schedule.placement[b], "lock", "order", (a, b))
                device[b].add(a)
    for k, parents in device.items():
        nodes[1, k].update((1, p) for p in parents)
    topology(nodes, location="host/device")
    for lane, seq in schedule.streams.items():
        seq_set = set(seq)
        host_seq = schedule.queues[domain.threads[lane[0]]]
        require(tuple(k for k in host_seq if k in seq_set) == seq, "stream_order", lane, seq)
    return {k: tuple(sorted(parents, key=sort_key)) for k, parents in device.items()}


def _build(base, schedule):
    require(schedule.schema == "D06.v1" and base.schema == "D05.v1", "schema", "version",
            (schedule.schema, base.schema))
    domain = Domain(base, schedule.devices, schedule.policy)
    require(schedule.base == domain.key, "base", "schedule", (schedule.base, domain.key))
    lanes = _schedule(domain, schedule)
    ts, pipe = domain.instructions, domain.pipeline
    records, waits = _sync(ts, lanes, schedule.devices)
    channels = _channels(base, ts)
    successors = defaultdict(list)
    for k, t in ts.items():
        for parent in t.predecessors:
            successors[parent].append(k)
    programs = {}
    for rank, dev in schedule.devices.items():
        thread = domain.threads[rank]
        queue = tuple(k for k in schedule.queues.get(thread, ()) if k.rank == rank)
        streams = {n: seq for (r, n), seq in schedule.streams.items() if r == rank}
        priorities = {n: schedule.priorities[rank, n] for n in streams}
        launches, conditions, services = {}, {}, {}
        for k in queue:
            spec = domain.spec[k]
            lane = lanes[k][1]
            launches[k] = Launch(lane, priorities[lane], spec.get("submit_ns", 0),
                                 tuple(sorted(domain.host[k], key=sort_key)), spec.get("wait_device", ()),
                                 dev.depth)
            condition = _conditional(ts[k], lane, successors[k], spec, base)
            if condition is not None:
                conditions[k] = condition
            if ts[k].stages:
                services[k] = ts[k].stages
        receive = {key: c.receive for key, c in channels.items() if key.destination == rank}
        fetches = {f.command: f for f in pipe.fetches[rank]}
        ordered_fetches = tuple(fetches[k] for k in queue if k in fetches)
        programs[rank] = RankProgram(rank, thread, queue, streams, priorities, launches,
                                     records[rank], waits[rank], receive, pipe.warm.get(rank, 0),
                                     pipe.orders.get(rank, ()), pipe.segments(queue, ts),
                                     ordered_fetches, conditions, services)
    predecessors = _dependencies(domain, programs, schedule)
    storage = _storage(base, programs, domain.spec)
    publications = tuple(s for k, t in ts.items() if k.operation == "Publish" for s in t.provides)
    terminals = base.training.get("terminals", publications)
    for s in terminals:
        require(s.instruction in ts and s in ts[s.instruction].provides, "terminal", "end", s)
    require(set(publications) <= set(terminals), "terminal", "publish", terminals, publications)
    return ExecutablePlan(base, schedule, programs, schedule.queues, channels, predecessors,
                          storage, terminals, base.source)


class StreamBinder:
    def bind(self, base, schedule):
        try:
            checked = BaseVerifier().checkBase(base)
            if isinstance(checked, Failure):
                return replace(checked, causes=(checked.location, checked.actual))
            return _build(base, schedule)
        except Incompatible as exc:
            return _fail(exc, base)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            return _schema(exc, base)


class PlanVerifier(BaseVerifier):
    def checkExecutable(self, plan, base=None):
        if isinstance(plan, Failure):
            return plan
        actual = plan.base
        try:
            if base is not None and base is not actual:
                require(actual.fingerprint == base.fingerprint, "base", "executable",
                        (actual.fingerprint, base.fingerprint))
            # A supplied executable can differ from the plan implied by its IR.
            expected = StreamBinder().bind(actual, plan.schedule)
            if isinstance(expected, Failure):
                return expected
            require(set(plan.ranks) == set(expected.ranks), "coverage", "ranks", tuple(plan.ranks))
            for rank, program in plan.ranks.items():
                ref = expected.ranks[rank]
                for name, reason in (("waits", "missing_wait"), ("records", "missing_record")):
                    events = set(getattr(program, name))
                    for op in getattr(ref, name):
                        require(op in events, reason, op.command, (op.signal, op.command))
                require(program.conditions == ref.conditions, "condition", rank, tuple(ref.conditions))
                require(program == ref, "program", rank, program.queue)
            require(plan.channels == expected.channels, "message", "matching", tuple(expected.channels))
            require(plan.terminals == expected.terminals, "terminal", "end", expected.terminals)
            require(plan.storage == expected.storage, "storage", "references",
                    tuple(s for s, obj in expected.storage.objects.items()
                          if plan.storage.objects.get(s) != obj))
            require(plan == expected, "executable", "derived", plan.schema)
            return plan
        except Incompatible as exc:
            return _fail(exc, actual)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            return _schema(exc, actual)


class PlanCompiler(BaseCompiler):
    def bind(self, base, schedule):
        if isinstance(base, Failure):
            return base
        if isinstance(schedule, Failure):
            return schedule
        try:
            if self.prepared:
                sequence = base.training.get("sequence", 0)
                attempt = base.training.get("attempt", 0)
                graph = self.prepared.graph.at(sequence, attempt)
                task = digest((self.prepared.keys.prediction, graph.metadata.get("sequence", 0),
                               graph.metadata.get("attempt", 0), digest(graph)))
                require(base.task == task, "base", "prepared", (base.task, task))
                for rank, caps in schedule.devices.items():
                    actual = Device.from_machine(self.prepared.machine, rank)
                    require(caps == actual, "capabilities", rank, caps, actual)
            return StreamBinder().bind(base, schedule)
        except Incompatible as exc:
            return _fail(exc, base)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            return _schema(exc, base)
