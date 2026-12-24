"""Exclusive activity partitions and latest-release attribution on detached journals."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

from ..common.contracts import AllocationId, ExecutionId, Record, SignalId, sort_key
from .steady import divided


@dataclass(frozen=True)
class Activity(Record):
    event: object
    start_ns: int
    end_ns: int
    tags: tuple
    lane: str = "device"


@dataclass(frozen=True)
class Exposure(Record):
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
            edges[a].append((1, s))
            edges[b].append((-1, s))
    active = defaultdict(Counter)
    partition = Counter()
    previous = start_ns
    crossed = fused = 0
    for t in sorted(edges):
        elapsed = t - previous
        labels = tuple(sorted(tag for tag, events in active.items() if events))
        if labels and elapsed:
            partition[labels] += elapsed
            if "comm" in labels and "compute" in labels:
                comm = set(active["comm"])
                comp = set(active["compute"])
                if len(comp | comm) > 1:
                    crossed += elapsed
                if comp & comm:
                    fused += elapsed
        for delta, s in edges[t]:
            for tag in s.tags:
                events = active[tag]
                events[s.event] += delta
                if not events[s.event]:
                    del events[s.event]
        previous = t
    return Exposure(partition, crossed, fused)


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


def activity_tags(template, part):
    if part in ("save", "restore", "wait", "record", "launch", "tail"):
        return (part,)
    tags = template.attrs.get("activity", template.attrs.get("runtime", {}).get("activity"))
    if tags:
        return tuple(tags)
    if template.kind in ("collective", "p2p", "communication", "exchange"):
        return ("comm",)
    if template.kind in ("copy", "H2D", "D2H") or template.id.operation in ("H2D", "D2H"):
        return ("copy",)
    if template.kind == "control":
        return ()
    return ("compute",)


def segments(plan, record):
    templates = plan.base.instructions
    for c in record.select("interval"):
        part = c.detail["part"]
        if part.speed:
            yield Activity(c.instance, part.start_ns, part.end_ns,
                           activity_tags(templates[c.instance.instruction], c.detail["phase"]))


@dataclass(frozen=True)
class Attribution(Record):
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


def _source(signal):
    if isinstance(signal, SignalId):
        return signal.execution
    if isinstance(signal, tuple) and signal[0] == "finished":
        return signal[1]


def _constraints(record):
    finished = {c.instance: c.time_ns for c in record.select("finish")}
    submitted = {c.instance: c.time_ns for c in record.select("submitted")}
    releases = defaultdict(list)
    prior, memory = {}, {}
    previous = ()
    last_thread = {}
    for c in record.changes:
        eid, d = c.instance, c.detail
        if c.kind == "boundary":
            previous = tuple(k.execution for k,t in d["terminals"].items() if t == c.time_ns)
        elif c.kind == "register":
            prior[eid] = previous
        elif c.kind == "allocate":
            memory[d["allocation"]] = tuple(_source(s) for s in d["accesses"])
        elif c.kind == "submit":
            prior_submit = last_thread.get(d["thread"])
            if prior_submit is not None and submitted.get(prior_submit) == c.time_ns:
                releases[eid].append((c.time_ns, "thread", prior_submit))
            last_thread[d["thread"]] = eid
        elif c.kind == "wake":
            owner = _source(d["signal"])
            t = finished.get(owner, record.signals.get(d["signal"], c.time_ns))
            label = d["port"]
            releases[eid].append((t, label, owner))
        elif c.kind == "blocked":
            for holder in d["holders"]:
                owners = memory.get(holder, ()) if isinstance(holder, AllocationId) else (holder,)
                for owner in owners:
                    if owner in finished:
                        releases[eid].append((finished[owner], d["admission"].reason, owner))
        elif c.kind == "start":
            for source in prior.get(eid, ()):
                if source in finished:
                    releases[eid].append((finished[source], "update", source))
            if d["qualified"] is not None:
                releases[eid].append((d["qualified"], "ready", None))
            if eid in submitted:
                releases[eid].append((submitted[eid], "submission", None))
            releases[eid].append((c.time_ns, "admission", None))
    return releases, finished


def attribution(record, start_ns=0, end_ns=None):
    """Wait and slowdown are diagnostics, never additional terms in the step time."""
    end_ns = record.endpoints[-1] if end_ns is None and record.endpoints else end_ns
    end_ns = record.time_ns if end_ns is None else end_ns
    releases, finished = _constraints(record)
    starts = {c.instance: c.time_ns for c in record.select("start")}
    latest, causes, waits = {}, {}, {}
    for eid, stop in starts.items():
        rows = tuple(row for row in releases[eid] if row[0] <= stop)
        causes[eid] = rows
        owners = {p for t, label, p in rows if t == stop and isinstance(p, ExecutionId)
                  and finished.get(p, stop + 1) <= stop}
        latest[eid] = tuple(sorted(owners, key=sort_key))
        earlier = [t for t, label, p in rows if t < stop and label != "admission"]
        left = max(earlier, default=stop)
        # Equal independent releases do not each expose the full preceding interval.
        if len(owners) > 1:
            left = stop
        waits[eid] = (max(start_ns, left), min(end_ns, stop)) if start_ns < stop <= end_ns else (0, 0)
    ends = [b for b in record.boundaries if b.time_ns <= end_ns]
    terminal = ()
    if ends:
        terminal = tuple(sorted({s.execution for s, t in ends[-1].terminals.items()
                                 if t == ends[-1].time_ns and s.execution}, key=sort_key))
    chain, seen = [], set()
    node = terminal[0] if terminal else None
    while node and node not in seen and finished.get(node, 0) > start_ns:
        seen.add(node)
        chain.append(node)
        prior = latest.get(node)
        node = prior[0] if prior else None
    # Recover actual exclusive progress from simulation interval demand and rate changes.
    slices = defaultdict(list)
    slowdown = Counter()
    contributions = Counter()
    occupied = []
    for c in record.select("interval"):
        part = c.detail["part"]
        a, b = max(start_ns, part.start_ns), min(end_ns, part.end_ns)
        if a >= b or not part.speed:
            continue
        eid = c.instance
        if eid in seen:
            contributions[eid] += b - a
            occupied.append((a,b))
        slowdown[eid] += (b - a) * max(Fraction(0), 1 - part.speed)
        if part.rates:
            slices[a, b].append((eid, {k for k, v in part.rates.items() if v}))
    peers = defaultdict(set)
    for concurrent in slices.values():
        resources = defaultdict(list)
        for eid, names in concurrent:
            for key in names:
                resources[key].append(eid)
        for members in resources.values():
            for eid in members:
                peers[eid].update(other for other in members if other != eid)
    # Rate changes are keyed by raw interval ordinal. The event journal advances
    # every in-flight stage together, so adjacent frames have the same cut times.
    changes = {}
    before = {}
    for c in record.select("interval"):
        p = c.detail["part"]
        if p.end_ns <= start_ns or p.start_ns >= end_ns:
            continue
        left = max(start_ns,p.start_ns)
        right = min(end_ns,p.end_ns)
        group = slices[left,right]
        sharing = {k:tuple(e for e,names in group if e != c.instance and k in names) for k in p.rates}
        previous = before.get(c.instance)
        if previous is None or previous != (p.speed,p.rates,sharing):
            changes[c.ordinal] = dict(at_ns=left, event=c.instance, previous=previous,
                                      speed=p.speed, rates=p.rates, sharing=sharing)
        before[c.instance] = p.speed,p.rates,sharing
    waits_on_chain = [waits[e] for e in chain if e in waits and latest.get(e)]
    blocked = union_ns(occupied + waits_on_chain) - union_ns(occupied)
    return Attribution(terminal, chain, latest, causes, waits, slowdown,
                       {e: tuple(sorted(p, key=sort_key)) for e, p in peers.items()},
                       changes, contributions, blocked)


def step_delta(baseline, variant):
    if baseline.failure or variant.failure or not baseline.endpoints or not variant.endpoints:
        return None
    if len(baseline.endpoints) != len(variant.endpoints):
        raise ValueError("unequal attempt counts")
    return Fraction(baseline.endpoints[-1] - variant.endpoints[-1], len(baseline.endpoints))
