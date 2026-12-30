"""Conservative branch proofs. Units are bytes, FLOP, ns and actual update counts."""
from collections import Counter
from dataclasses import field, replace
from fractions import Fraction

from ..common.contracts import Failure, FrozenRecord, check, freeze
from ..common.units import ratio
from ..hardware.performance import lower_bound, primitive_duration
from ..planning.columns import native
from ..planning.ir import DirectMessages
from ..planning.projection import Items, row_ids

# Shared with native/bindings/proofs.cpp. Conditions affect capacities differently
# from expression costs and bitmap work.
_DYNAMIC, _CONDITIONAL, _INITIALIZE, _TRAINING = 1, 2, 4, 8


def coexist(cuts):
    """cuts[(device, point)] contains (physical owner, guaranteed size, obligatory)."""
    sizes, peak = {}, Counter()
    for (device, point), objects in cuts.items():
        owners = Counter()
        for key, amount, required in objects:
            if required:
                owners[key] = max(amount, owners[key])
        total = sum(owners.values())
        sizes[device,point] = (owners,total)
        peak[device] = max(peak[device],total)
    return freeze(sizes),freeze(peak)


class Demand(FrozenRecord):
    kind: str
    resource: object
    amount: object
    capacities: tuple
    required: bool = True

    def time(self, updates):
        if (not self.required or not self.amount or not self.capacities
                or any(not v or v < 0 for v in self.capacities)):
            return Fraction(0)
        check(self.amount >= 0 and updates > 0, "invalid period demand")
        return ratio(self.amount)/(sum(ratio(v) for v in self.capacities)*updates)


class Period(FrozenRecord):
    index: int
    updates: int
    weight: object
    cycles: int
    tokens: object
    mandatory: tuple = ()
    loops: tuple = ()

    @property
    def count(self):
        return self.updates*self.cycles*ratio(self.weight)

    def evidence(self):
        check(self.updates >= 1 and self.count > 0, "positive timed updates required")
        terms = tuple((d,d.time(self.updates)) for d in (*self.mandatory,*self.loops))
        return terms, max((value for _,value in terms),default=Fraction(0))


class Bound(FrozenRecord):
    lower: object = 0
    tokens: object = None
    periods: tuple = ()
    inherited: object = 0
    cuts: object = field(default_factory=dict)
    peaks: object = field(default_factory=dict)
    failures: tuple = ()

    def estimate(self, periods):
        evidence = tuple((p, *p.evidence()) for p in periods)
        attempts = sum(p.count for p, _, _ in evidence)
        elapsed = sum(lower * p.count for p, _, lower in evidence)
        average = None
        if attempts and all(p.tokens is not None for p, _, _ in evidence):
            average = sum(p.tokens * p.count / p.updates for p, _, _ in evidence) / attempts
        mean = elapsed / attempts if attempts else Fraction(0)
        return replace(self, lower=max(mean, self.lower), tokens=average, periods=evidence, inherited=self.lower)

    def prune(self, threshold=None, *, full=False):
        return bool(self.failures or
                    not full and threshold is not None and self.lower > threshold)


def _cuts(base):
    """Keep a strongest simultaneous witness per device, plus terminal residents."""
    resident = {(r, "resident"): [] for r in base.ranks}
    peak = {}
    def witness(rank, key, items):
        here = tuple(items)
        size = sum(n for _, n, required in here if required)
        if size > peak.get(rank, (0,))[0]:
            peak[rank] = size, key, here

    c = base.columns
    # Persistent outputs of later launches cannot raise an earlier cut.
    # Entry is a separate cut. A trainable source can retire before a
    # later launch, so only permanent owners belong in every witness.
    initial = set()
    for sid in base.storage.initial:
        if sid.domain != "device":
            continue
        obj = base.storage.objects[sid]
        if obj.persistent:
            initial.add(sid)
        else:
            key = sid.ordinal if base.packed else sid
            resident.setdefault((sid.device, "entry"), []).append((key, obj.size, True))
    if base.packed:
        initial = {sid.ordinal for sid in initial}
        for i, rank in enumerate(c.peer):
            if c.persistent[i]:
                resident[rank, "resident"].append((i, c.slots[i], True))
            used = {i, *c.parents[c.offset[i]:c.offset[i]+c.reads[i]]} - initial
            for r in {rank, c.rank[i]}:
                witness(r, i, ((j, c.slots[j], True) for j in used if c.peer[j] == r))
    else:
        objects = base.storage.objects
        flags = native.proof_flags(c.handle)
        for sid, item in objects.items():
            if (sid.domain == "device" and item.persistent and item.expression is None
                    and (sid in initial or not flags[c.profile[c.index[item.acquire]]] & _CONDITIONAL)):
                resident[sid.device, "resident"].append((sid, item.size, True))
        if any(f & _DYNAMIC for f in flags):
            return resident
        order = c.ordered.rows
        for start in range(0, len(order), 256):
            rows = [i for i in order[start:start+256] if not flags[c.profile[i]] & (_INITIALIZE | _CONDITIONAL)]
            for i, (allocate, release, accesses) in zip(rows, native.storage_uses(c.handle, rows), strict=True):
                used = set(allocate).union(release, accesses) - initial
                for r in {s.device for s in used if s.domain == "device"}:
                    witness(r, i, ((s, objects[s].size, objects[s].expression is None) for s in used
                                   if s.device == r and s.domain == "device"))
    for rank in base.ranks:
        states = tuple(row for row in resident[rank, "resident"] if row[0] in initial)
        if (rank, "entry") in resident:
            resident[rank, "entry"].extend(states)
        if rank in peak:
            _, key, here = peak[rank]
            resident[rank, key if base.packed else c.keys[key]] = (*states, *here)
    return resident


def _fixed_requirements(base, machine, updates):
    """Use mandatory serial-stage quantities only. Dynamic/optional work stays zero."""
    if base.packed:
        if any(t.expression or t.attrs.get("bitmap") or
               t.attrs.get("schedule",{}).get("condition") for t in base.instructions.values()):
            return ()
    else:
        c = base.columns
        flags = native.proof_flags(c.handle)
        if any(f & (_DYNAMIC | _CONDITIONAL) for f in flags):
            return ()
    devices = tuple(machine.devices.values())
    demands, traffic = [], Counter()
    for rank, ir in base.ranks.items():
        amounts = Counter(FP32=base.work.get("static_execution", {}).get(rank, 0))
        if base.packed:
            stages = (t.stages for t in ir.instructions if t.phase in ("forward", "backward"))
        else:
            rows = ir.instructions.rows if isinstance(ir.instructions, Items) and ir.instructions.owner is c.handle else (
                c.index[t.id] for t in ir.instructions)
            stages = (native.stage_demands(c.handle, c.profile[i], False)
                      for i in rows if flags[c.profile[i]] & _TRAINING)
        for batch in stages:
            for stage in batch:
                for part in stage.get("essential", ()):
                    amounts.update(part)
        hbm = devices[rank].get("hbm", {})
        peaks = dict(devices[rank].get("peaks", {}))
        peaks["HBM"] = hbm["read"] + hbm["write"] if hbm.get("read") and hbm.get("write") else None
        for kind, amount in amounts.items():
            label = "HBM" if kind == "HBM" else "compute"
            demands.append(Demand(label, (rank, kind), amount * updates, (peaks.get(kind),)))
    if not isinstance(base.messages, DirectMessages):
        for message in base.messages.values():
            if message.route:
                traffic.update(message.route.totals)
    demands.extend(Demand("egress", key, n * updates, (machine.capacities.get(key),)) for key, n in traffic.items())
    return tuple(demands)


def stream_loops(plan, machine, updates):
    """Each real stream is serialized across frames, including its wrap edge."""
    devices = tuple(machine.devices.values())
    base = plan.base
    def floor(stages, peaks=None):
        return sum(primitive_duration(s["totals"], s["peaks"], estimate=True) if "primitive" in s.get("key", {})
                   else lower_bound(s.get("essential", ()), peaks or {}) for s in stages)
    if base.packed:
        profiles = [floor(p["stages"]) for p in base.packed.profiles]
    else:
        c = base.columns
        flags = native.proof_flags(c.handle)
        floors = {}
    for rank, program in plan.ranks.items():
        peaks = devices[rank].get("peaks", {})
        for lane, instructions in program.streams.items():
            if base.packed:
                duration = sum(profiles[base.columns.profile[i]] for i in instructions)
            else:
                duration = 0
                rows = row_ids(c, instructions)
                for i in rows:
                    p = c.profile[i]
                    if flags[p] & (_DYNAMIC | _INITIALIZE | _CONDITIONAL) or (
                            program.conditions and c.keys[i] in program.conditions):
                        continue
                    if p not in floors:
                        peaks_for_row = peaks if flags[p] & _TRAINING else {}
                        floors[p] = floor(native.stage_demands(c.handle, p, True), peaks_for_row)
                    duration += floors[p]
            if duration:
                yield Demand("stream", (rank, lane), duration * updates, (1,))


class BoundEstimator:
    """Build once per request. Unknown terms contribute zero and retain their witnesses."""
    def __init__(self, prepared):
        self.machine = prepared.machine
        self.bindings = prepared.snapshot.conditions.get("bindings")
        devices = tuple(self.machine.devices.values())
        reserve = prepared.snapshot.constraints["reserve_bytes"]
        self.limits = {r: d["memory"] - reserve for r, d in enumerate(devices) if d.get("memory") is not None}
        # A conversion may use the fastest allowed precision. Take a physical ceiling.
        rates = tuple(max(d.get("peaks",{}).values(),default=None) for d in devices)
        periods = []
        cycles = prepared.snapshot.conditions["simulation"]["timed_cycles"]
        for i, sequence in enumerate(prepared.workload.sequences):
            if sequence.pressure:
                continue
            updates = len(sequence.updates)
            tokens = sum(u.tokens for u in sequence.updates)
            work = sum(t.work.flops for j in range(updates) for t in prepared.graph.at(i, j).calls
                       if {"m", "k", "n"} <= t.domain.dims.keys() and t.phase in ("forward", "backward"))
            essential = Demand("compute", ("linear", tuple(range(len(devices)))), work, rates)
            periods.append(Period(i, updates, sequence.weight, cycles, tokens, (essential,)))
        self.root = Bound().estimate(periods)

    def compiled(self, base, inherited):
        # A fixed candidate needs its complete trace, including counterfactual overflow.
        sizes, peaks = coexist(_cuts(base))
        failures = tuple(Failure("REJECTED", "necessary_capacity", str(r), actual=n, required=self.limits[r])
                         for r, n in peaks.items() if r in self.limits and n > self.limits[r])
        bound = replace(inherited, cuts=sizes, peaks=peaks, failures=failures)
        if self.bindings:
            return bound
        counts = {p.updates for p, _, _ in self.root.periods}
        demands = {n: _fixed_requirements(base, self.machine, n) for n in counts}
        return bound.estimate(replace(p, mandatory=p.mandatory + demands[p.updates])
                              for p, _, _ in self.root.periods)

    def scheduled(self, plan, inherited):
        if self.bindings:
            return inherited
        counts = {p.updates for p, _, _ in inherited.periods}
        loops = {n: tuple(stream_loops(plan, self.machine, n)) for n in counts}
        return inherited.estimate(replace(p, loops=loops[p.updates]) for p, _, _ in inherited.periods)
