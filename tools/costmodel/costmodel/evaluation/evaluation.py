"""Immutable candidate evaluation, with provenance-gated ranking."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..common.contracts import Failure, Record, digest, sort_key
from ..hardware.performance import lower_bound
from .capacity import assess_capacity, failed_resource
from .exposure import overlap, segments, weighted_overlap
from .steady import WindowTracker, metrics, steps


@dataclass(frozen=True)
class Reference(Record):
    sequences: tuple
    devices: int
    peaks: tuple = ()
    budgets: object = field(default_factory=dict)
    reserve: object = 0
    corrections: object = field(default_factory=dict)
    version: object = None
    correction_version: object = None
    unknown_timing: tuple = ()
    simulation: object = field(default_factory=dict)
    issues: tuple = ()
    choices: tuple = ()
    interval: object = None
    source: str = "synthetic"
    qualification: object = None
    task: object = None
    requested_ranks: tuple = ()
    nodes: object = field(default_factory=dict)
    expert_rows: object = field(default_factory=dict)

    def check(self):
        if type(self.reserve) is not int or self.reserve < 0:
            return Failure("INVALID_INPUT", "reserve", "reserve", actual=self.reserve, required="bytes >=0")
        if any(type(k) is not tuple or len(k) < 2 for k in (*self.budgets,*self.corrections)):
            return Failure("INVALID_INPUT", "resource", "key", required="(device, domain, ...)")
        for key, physical in self.budgets.items():
            if key[1:] == ("device",) and isinstance(physical,int) and physical < self.reserve:
                return Failure("INVALID_INPUT", "reserve", str(key), actual=self.reserve,
                               required=physical)
        ids = set()
        for seq in self.sequences:
            if seq.index in ids or seq.prefix >= len(seq.updates) or (seq.prefix and not seq.pressure):
                return Failure("INVALID_INPUT", "sequence", str(seq.index), actual=seq.prefix,
                               required="unique id and valid pressure prefix")
            ids.add(seq.index)
            if seq.pressure and (not seq.drain or seq.cycles != 1):
                return Failure("INVALID_INPUT", "pressure", str(seq.index), required="one drained sequence")
        for table in (self.budgets, self.corrections):
            for k, v in table.items():
                if (len(k) != 2 and k[2:] != ("pinned",) and not (len(k) == 4 and k[2] == "pool")):
                    return Failure("INVALID_INPUT", "resource", str(k), actual=k)
                if v is not None and (type(v) is not int or v < 0):
                    return Failure("INVALID_INPUT", "bytes", str(k), actual=v, required="bytes >=0")
        try:
            WindowTracker(**self.simulation)
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            return Failure("INVALID_INPUT", "simulation", "simulation", actual=str(exc))


@dataclass(frozen=True)
class Evaluation(Record):
    status: str
    reasons: tuple
    plan: object
    source: str
    records: tuple
    reference: Reference
    work: object
    capacity: object
    windows: object
    steps: object
    metrics: object
    overlap: object
    schedule: object
    schema: str = "D09.v1"

    @property
    def step_ns(self):
        return self.metrics.step_ns if self.metrics else None

    @property
    def formal(self):
        return self.status == "FEASIBLE" and self.source != "synthetic"

    @property
    def fingerprint(self):
        return digest(self)

    @property
    def summary(self):
        return digest((self.schema, self.plan, self.source, self.status, self.reasons,
                       self.reference, self.work, self.capacity, self.metrics, self.windows,
                       self.steps, self.overlap, tuple(r.fingerprint for r in self.records)))

    def timeline(self, plan):
        from .timeline import Timeline
        return Timeline(plan, self)


def classify(reasons):
    states = {f.status for f in reasons}
    for status in ("INVALID_INPUT", "REJECTED", "INCOMPLETE", "PENDING"):
        if status in states:
            return status
    return "FEASIBLE"


def ordering(rows):
    """Order qualified (point_ns, choice_ordinals, interval_ns, item) tuples."""
    ordered = sorted(rows, key=lambda row: (row[0], sort_key(row[1])))
    result = []
    for i, (_, _, interval, item) in enumerate(ordered):
        overlap = bool(interval) and any(
            j != i and other and interval[0] <= other[1] and other[0] <= interval[1]
            for j, (_, _, other, _) in enumerate(ordered))
        result.append((item, overlap))
    return tuple(result)


def ranking(evaluations):
    return ordering((e.step_ns, e.reference.choices, e.reference.interval, e)
                    for e in evaluations if e.formal and e.step_ns is not None)


def work_snapshot(plan):
    """Static totals and individual service bounds, without any branch proof."""
    sent = Counter()
    received = Counter()
    lower = {}
    executed = Counter()
    for message in plan.messages.values():
        sent[message.key.source] += message.wire
        received[message.key.destination] += message.wire
    for eid, t in plan.base.instructions.items():
        executed[eid.rank] += t.cost.executedWork.flops
        for i, spec in enumerate(t.stages):
            if spec.get("essential"):
                lower[eid, i] = lower_bound(spec["essential"], spec.get("peaks", {}))
    return dict(plan.base.work, sent=sent, received=received, event_lower_ns=lower,
                static_execution=executed)


def _sum_work(sequence, key, cycles):
    values = [update.get(key) for update in sequence.updates]
    if all(v is not None for v in values):
        return sum(values)*cycles


def _match(reference, records, key):
    expected = {seq.index: seq for seq in reference.sequences}
    seen = set()
    for r in records:
        if r.sequence not in expected or r.sequence in seen:
            return Failure("INVALID_INPUT", "record_sequence", str(r.sequence),
                           actual=r.sequence, required=tuple(expected))
        seen.add(r.sequence)
        if r.plan != key or r.stats.get("sequence_key") != digest(expected[r.sequence]):
            return Failure("INVALID_INPUT", "record_version", str(r.sequence),
                           actual=(r.plan, r.stats.get("sequence_key")),
                           required=(key, digest(expected[r.sequence])))


def _terminals(plan, record, seq):
    expected = set(plan.terminals)
    required = {(s.instruction,s.result,s.block,s.phase) for s in expected}
    if (record.stats.get("updates") != len(record.boundaries) or not record.boundaries or
            len(record.boundaries) % len(seq.updates)):
        return Failure("PENDING","partial_cycle",str(seq.index))
    if seq.pressure and len(record.boundaries) != len(seq.updates):
        return Failure("PENDING","pressure_incomplete",str(seq.index))
    for n, point in enumerate(record.boundaries):
        if (point.cycle,point.attempt) != divmod(n,len(seq.updates)):
            return Failure("PENDING","partial_cycle",str(n))
        observed = {(s.instruction,s.result,s.block,s.phase) for s in point.terminals}

        if observed != required:
            return Failure("PENDING","missing_terminal",str(n),actual=len(observed),required=len(required))
        for s,t in point.terminals.items():
            e = s.execution
            if (not e or e.config != record.plan or e.sequence != seq.index or
                    (e.cycle,e.attempt) != (point.cycle,point.attempt) or record.signals.get(s) != t):
                return Failure("PENDING","terminal_version",str(n),actual=s)


def _qualification(plan, reference, source):
    q = reference.qualification
    if source == "synthetic":
        return Failure("PENDING", "synthetic", "qualification")
    if (not q or reference.version is None or q.get("version") != reference.version
            or q.get("plan") != plan.fingerprint or not q.get("scope")
            or q.get("source") != "measured" or not all(q.get(k) == "PASS" for k in
                                                        ("Q1", "Q2", "Q3", "Q4", "Q5"))):
        return Failure("PENDING", "qualification", "version", required=reference.version)


class Evaluator:
    def evaluate(self, plan, records, reference):
        records = tuple(records)
        synthetic = (reference.source == "synthetic" or getattr(plan, "source", "synthetic") == "synthetic"
                     or any(r.source == "synthetic" for r in records))
        source = "synthetic" if synthetic else reference.source
        failed = isinstance(plan, Failure)
        key = None if failed else plan.fingerprint
        invalid = reference.check() or _match(reference, records, key)
        if failed or invalid:
            reason = invalid or plan
            return Evaluation(reason.status, (reason,), key, source, records, reference,
                              reason.work, {}, {}, {}, None, {}, None)
        issues = list(reference.issues)
        sequences = {s.index:s for s in reference.sequences}
        partial = {r.sequence: _terminals(plan,r,sequences[r.sequence]) for r in records if not r.failure}
        capacity = assess_capacity(records, reference, complete=not any(partial.values()))
        for k, cap in capacity.items():
            if cap.status != "PASS":
                issues.append(cap.failure or Failure(cap.status, cap.reason, str(k),
                                                      actual=cap.peak, required=cap.budget))
        if not capacity:
            issues.append(Failure("PENDING", "missing_resources", "capacity"))
        runs = {r.sequence:r for r in records}
        windows, attempts, rows = {}, {}, []
        rank_exposures = defaultdict(list)
        speed_count = 0
        for seq in reference.sequences:
            i = seq.index
            if not seq.pressure:
                speed_count += 1
            r = runs.get(i)
            if r is None:
                issues.append(Failure("PENDING", "missing_record", str(i)))
                continue
            if r.failure:
                if failed_resource(r.failure) is None:
                    issues.append(r.failure)
                continue
            terminal_gap = partial[i]
            if terminal_gap:
                issues.append(terminal_gap)
                continue
            progress = steps(r)
            if isinstance(progress, Failure):
                issues.append(progress)
                continue
            attempts[i] = progress
            if seq.pressure:
                continue
            window = WindowTracker(len(seq.updates), **reference.simulation).select(r)
            windows[i] = window
            if isinstance(window, Failure):
                issues.append(window)
                continue
            rows.append((seq.weight, window.end_ns - window.start_ns, window.attempts,
                         _sum_work(seq, "tokens", window.cycles),
                         _sum_work(seq, "effective_flops", window.cycles)))
            parts = defaultdict(list)
            for s in segments(plan,r):
                parts[s.event.instruction.rank].append(s)
            for rank in plan.ranks:
                result = overlap(parts[rank], window.start_ns, window.end_ns)
                rank_exposures[rank].append((seq.weight, result))
        speed = None
        exposures = {}
        if rows and speed_count == len(rows):
            speed = metrics(rows, reference.devices, reference.peaks)
            exposures = {rank:weighted_overlap(group) for rank,group in rank_exposures.items()}
        if not speed or not speed.step_ns:
            issues.append(Failure("PENDING", "missing_speed", "windows"))
        gap = _qualification(plan, reference, source)
        if gap:
            issues.append(gap)
        status = classify(issues)
        issues.sort(key=lambda reason: reason.status != status)
        return Evaluation(status, issues, key, source, records, reference,
                          work_snapshot(plan), capacity, windows, attempts, speed, exposures, plan.schedule)
