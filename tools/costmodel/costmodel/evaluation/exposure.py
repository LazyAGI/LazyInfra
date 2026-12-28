"""Exclusive activity partitions and latest-release attribution on detached journals."""
from collections import Counter, defaultdict
from fractions import Fraction

from ..common.contracts import AllocationId, ExecutionId, FrozenRecord, freeze, sort_key
from ..planning.lowering import total
from ..simulation.run_record import ActivityMeter, activity_tags, signal_owner
from .steady import divided
from .facts import projected, template


class Activity(FrozenRecord):
    event: object
    start_ns: int
    end_ns: int
    tags: tuple
    lane: str = "device"


class Exposure(FrozenRecord):
    partition: object
    overlap_ns: int
    fused_ns: int

    @property
    def union_ns(self):
        return sum(self.partition.values())

    def duration(self, *tags):
        return sum(t for labels, t in self.partition.items() if set(tags).issubset(labels))

    @property
    def uncovered_ns(self):
        return self.duration("comm") - self.overlap_ns

    @property
    def ratio(self):
        return divided(self.overlap_ns, self.duration("comm"))


def overlap(segments, start_ns, end_ns, lane="device"):
    """Sweep half-open fragments of a single rank, avoiding self-overlap."""
    edges = defaultdict(list)
    for s in segments:
        a, b = max(s.start_ns, start_ns), min(s.end_ns, end_ns)
        if a < b and s.lane == lane and s.tags:
            edges[a].append((s.event, (), s.tags))
            edges[b].append((s.event, s.tags, ()))
    meter = ActivityMeter()
    for t in sorted(edges):
        for change in edges[t]:
            meter.change(t, *change)
    return Exposure(meter.partition, meter.crossed, meter.fused)


def weighted_overlap(rows):
    partition = Counter()
    crossed = fused = 0
    for weight, result in rows:
        for k, v in result.partition.items():
            partition[k] += weight * v
        crossed += weight * result.overlap_ns
        fused += weight * result.fused_ns
    return Exposure(partition, crossed, fused)


def intensities(flops, actual, logical, intra, inter):
    return tuple(divided(flops, n) for n in (actual, logical, intra, inter))


def union_ns(intervals):
    total = end = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def composition(prediction, path, *, sequence=0, attempt=0, cycle=0, rank=None, wave=None):
    """Attribute completed launches once. A cross-boundary fusion belongs to its enclosing group."""
    graph = prediction.prepared.graph.at(sequence, attempt)
    members = set(graph.metadata["compositions"][path]["nodes"])
    members.update(n.id.index for n in graph.calls if n.forward and n.forward.index in members)
    record = next((r for r in prediction.evaluation.records if r.sequence == sequence), None)
    if record is None:
        return None
    instructions = prediction.plan.base.instructions
    ends = {c.instance: c.time_ns for c in projected(record, finish=())}
    intervals, shared = {}, []
    for c in projected(record, start=()):
        event = c.instance
        key = event.instruction
        if ((event.cycle, event.attempt) != (cycle, attempt) or rank is not None and key.rank != rank
                or wave is not None and event.microbatch != wave):
            continue
        covered = {k[0] if isinstance(k, tuple) else k.index
                   for k in instructions[key].attrs.get("covered", ())}
        if covered and covered <= members:
            if event not in ends:
                return None
            intervals[event] = c.time_ns, ends[event]
        elif covered & members:
            shared.append(event)
    if not intervals:
        return freeze(dict(events={}, shared=shared)) if shared else None
    span = max(b for _, b in intervals.values()) - min(a for a, _ in intervals.values())
    work = total(instructions[e.instruction].cost.executedWork for e in intervals)
    return freeze(dict(events=intervals, shared=shared, work=work, elapsed_ns=span,
                       work_ns=sum(b - a for a, b in intervals.values()), union_ns=union_ns(intervals.values())))


def segments(plan, record):
    for c in projected(record, interval=("part", "phase")):
        part = c.detail["part"]
        if part.speed:
            yield Activity(c.instance, part.start_ns, part.end_ns,
                           activity_tags(template(plan.base, c.instance.instruction), c.detail["phase"]))


class Attribution(FrozenRecord):
    terminal: tuple
    chain: tuple
    latest: object
    causes: object
    waits: object
    slowdown: object
    peers: object
    rate_changes: object
    contributions: object
    blocked_ns: int


def _critical(record, start_ns=0, end_ns=None):
    """Wait and slowdown are diagnostics, never additional terms in the step time."""
    if end_ns is None:
        end_ns = record.boundaries[-1].time_ns if record.boundaries else record.time_ns
    finished, submitted = {}, {}
    for c in projected(record, finish=(), submitted=()):
        if c.kind == "finish":
            finished[c.instance] = c
        else:
            submitted[c.instance] = c.time_ns
    releases = defaultdict(list)
    prior, memory, last_thread = {}, {}, {}
    latest, causes, waits = {}, {}, {}
    previous = ()
    for c in projected(record, boundary=("terminals",), register=(), allocate=("allocation", "accesses"),
                       submit=("thread",), wake=("signal", "port"), blocked=("holders", "admission"),
                       start=("qualified",)):
        eid, d = c.instance, c.detail
        if c.kind == "boundary":
            previous = tuple(k.execution for k,t in d["terminals"].items() if t == c.time_ns)
        elif c.kind == "register":
            prior[eid] = previous
        elif c.kind == "allocate":
            memory[d["allocation"]] = tuple(signal_owner(s) for s in d["accesses"])
        elif c.kind == "submit":
            prior_submit = last_thread.get(d["thread"])
            if prior_submit is not None and submitted.get(prior_submit) == c.time_ns:
                releases[eid].append((c.time_ns, "thread", prior_submit))
            last_thread[d["thread"]] = eid
        elif c.kind == "wake":
            owner = signal_owner(d["signal"])
            t = finished[owner].time_ns if owner in finished else record.signals.get(d["signal"], c.time_ns)
            releases[eid].append((t, d["port"], owner))
        elif c.kind == "blocked":
            for holder in d["holders"]:
                owners = memory.get(holder, ()) if isinstance(holder, AllocationId) else (holder,)
                releases[eid].extend((finished[p].time_ns, d["admission"].reason, p) for p in owners if p in finished)
        if c.kind != "start":
            continue
        stop = c.time_ns
        rows = releases.pop(eid, [])
        rows.extend((finished[p].time_ns, "update", p) for p in prior.pop(eid, ()) if p in finished)
        for label, time in (("ready", d["qualified"]), ("submission", submitted.get(eid)), ("admission", stop)):
            if time is not None:
                rows.append((time, label, None))
        rows = causes[eid] = tuple(row for row in rows if row[0] <= stop)
        owners = {p for t, _, p in rows if t == stop and isinstance(p, ExecutionId)
                  and p in finished and finished[p].time_ns <= stop}
        latest[eid] = tuple(sorted(owners, key=sort_key))
        # Equal independent releases do not each expose the full preceding interval.
        left = stop if len(owners) > 1 else max((t for t, _, _ in rows if t < stop), default=stop)
        waits[eid] = (max(start_ns, left), stop) if start_ns < stop <= end_ns else (0, 0)
    end = next((b for b in reversed(record.boundaries) if b.time_ns <= end_ns), None)
    last = {s.execution for s, t in end.terminals.items() if t == end.time_ns and s.execution} if end else set()
    terminal = tuple(sorted(last, key=sort_key))
    chain = {}
    node = next(iter(terminal), None)
    while node in finished and node not in chain and finished[node].time_ns > start_ns:
        chain[node] = finished[node]
        node = next(iter(latest.get(node, ())), None)
    return terminal, chain, latest, causes, waits, end_ns


def critical_path(record, start_ns=0, end_ns=None):
    chain = _critical(record, start_ns, end_ns)[1]
    return tuple(record.changes[row.ordinal] for row in reversed(chain.values()))


def attribution(record, start_ns=0, end_ns=None):
    terminal, chain, latest, causes, waits, end_ns = _critical(record, start_ns, end_ns)
    # Recover actual exclusive progress from simulation interval demand and rate changes.
    windows = []
    users = defaultdict(list)
    slowdown, contributions = Counter(), Counter()
    occupied = []
    for c in projected(record, interval=("part",)):
        part = c.detail["part"]
        a, b = max(start_ns, part.start_ns), min(end_ns, part.end_ns)
        if a >= b:
            continue
        windows.append((c, part, a, b))
        if not part.speed:
            continue
        if c.instance in chain:
            contributions[c.instance] += b - a
            occupied.append((a,b))
        slowdown[c.instance] += (b - a) * max(Fraction(0), 1 - part.speed)
        for resource, rate in part.rates.items():
            if rate:
                users[a, b, resource].append(c.instance)
    # Peer attribution and rate changes use the same interval/resource index.
    peers = defaultdict(set)
    changes, before = {}, {}
    for c, part, a, b in windows:
        eid = c.instance
        sharing = {}
        for resource, rate in part.rates.items():
            sharing[resource] = tuple(other for other in users[a, b, resource] if other != eid)
            if part.speed and rate:
                peers[eid].update(sharing[resource])
        previous = before.get(eid)
        before[eid] = part.speed, part.rates, sharing
        if previous != before[eid]:
            changes[c.ordinal] = dict(at_ns=a, event=eid, previous=previous,
                                      speed=part.speed, rates=part.rates, sharing=sharing)
    waits_on_chain = [waits[e] for e in chain if e in waits and latest.get(e)]
    blocked = union_ns(occupied + waits_on_chain) - union_ns(occupied)
    return Attribution(terminal, tuple(chain), latest, causes, waits, slowdown,
                       {e: tuple(sorted(p, key=sort_key)) for e, p in peers.items()},
                       changes, contributions, blocked)


def step_delta(baseline, variant):
    first, second = baseline.boundaries, variant.boundaries
    if baseline.failure or variant.failure or not first or not second:
        return None
    if len(first) != len(second):
        raise ValueError("unequal attempt counts")
    return Fraction(first[-1].time_ns - second[-1].time_ns, len(first))
