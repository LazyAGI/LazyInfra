"""Conservative branch proofs. Units are bytes, FLOP, ns and actual update counts."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil

from ..common.contracts import Failure, Record, freeze
from ..common.units import ratio
from ..hardware.performance import lower_bound


def minimum_f(fixed, states, budget, legal, *, uniform=True):
    if not uniform:
        return "per_device"
    if budget < fixed or budget == fixed and states:
        return None
    minimum = ceil(Fraction(states, budget-fixed)) if states else 1
    return min((i for i in legal if i >= minimum), default=None)


def cp_bytes(fixed, row_bytes, b, slots, c, *, aligned=False, simultaneous=True,
             uniform=True, proven_rows=0):
    if not uniform:
        return "per_device"
    rows = proven_rows
    if simultaneous:
        rows = b*((slots+c-1)//c) if aligned else (b*slots+c-1)//c
    return fixed + row_bytes*rows


def expert_bytes(e, u, j, elements, bits, temporary=0, *, experts=384,
                 balanced=True, simultaneous=False, guaranteed_local=0):
    local = experts//e if balanced and experts%e == 0 else guaranteed_local
    state = ceil(Fraction(local*elements*bits,8*u*j))
    return state+temporary if simultaneous else max(state,temporary)


def segment_bytes(layer_states, workspaces, start, stop, *, simultaneous=False, skip=0):
    """Prefix-sum independent states. Count shared owners only once per segment."""
    owners = Counter(k for values in layer_states for k in values)
    sums = [0]
    shared = {}
    for layer, values in enumerate(layer_states):
        singles = 0
        for key,size in values.items():
            if owners[key] == 1:
                singles += size
            elif start <= layer < stop:
                shared[key] = max(size,shared.get(key,0))
        sums.append(sums[-1]+singles)
    resident = sums[stop]-sums[start]+sum(shared.values())
    temp = max(workspaces[start:stop], default=0)
    if simultaneous:
        return resident+temp+skip
    return max(resident,temp,skip)


def coexist(cuts):
    """cuts[(device, point)] contains (physical owner, guaranteed size, obligatory)."""
    sizes, peak = {}, Counter()
    for (device, point), objects in cuts.items():
        owners = {}
        for key, amount, required in objects:
            if required:
                owners[key] = max(owners.get(key,0), amount)
        total = sum(owners.values())
        sizes[device,point] = (owners,total)
        peak[device] = max(peak[device],total)
    return freeze(sizes),freeze(peak)


@dataclass(frozen=True)
class Demand(Record):
    kind: str
    resource: object
    amount: object
    capacities: tuple
    required: bool = True

    def time(self, updates):
        if (not self.required or not self.amount or not self.capacities
                or any(not v or v < 0 for v in self.capacities)):
            return Fraction(0)
        if self.amount < 0 or updates <= 0:
            raise ValueError("invalid period demand")
        return ratio(self.amount)/(sum(ratio(v) for v in self.capacities)*updates)


@dataclass(frozen=True)
class Loop(Record):
    # Each edge: source, destination, guaranteed serial service ns, update distance.
    edges: tuple
    required: bool = True
    period_distance: bool = False

    def time(self, updates):
        if not self.required or not self.edges:
            return Fraction(0)
        total = distance = 0
        for i, (start,end,service,q) in enumerate(self.edges):
            if start != self.edges[i-1][1] or service is None or service < 0 or q < 0:
                return Fraction(0)
            distance += q * (updates if self.period_distance else 1)
            total += ratio(service)
        return total/distance if distance > 0 else Fraction(0)


@dataclass(frozen=True)
class Period(Record):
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
        if self.updates < 1 or self.count <= 0:
            raise ValueError("positive timed updates required")
        terms = tuple((d,d.time(self.updates)) for d in (*self.mandatory,*self.loops))
        return terms, max((value for _,value in terms),default=Fraction(0))


@dataclass(frozen=True)
class Facts(Record):
    periods: tuple
    cuts: object = field(default_factory=dict)
    limits: object = field(default_factory=dict)
    inherited: object = 0


@dataclass(frozen=True)
class Bound(Record):
    lower: object = 0
    tokens: object = None
    periods: tuple = ()
    inherited: object = 0
    cuts: object = field(default_factory=dict)
    peaks: object = field(default_factory=dict)
    failures: tuple = ()

    def prune(self, threshold=None, *, full=False):
        return bool(self.failures or
                    not full and threshold is not None and self.lower > threshold)


def _cuts(base):
    """Conservative instruction cuts for every possible schedule of this BasePlan."""
    live = defaultdict(list)
    cuts = {}
    for sid, item in base.storage.objects.items():
        if sid.domain == "device" and item.persistent and item.expression is None:
            live[sid.device].append((sid,item.size,True))
    for rank in base.ranks:
        cuts[rank,"resident"] = live[rank]
    if any(t.cost.expression or t.attrs.get("bitmap") for t in base.instructions.values()):
        return cuts
    for key, t in base.instructions.items():
        if t.phase == "initialize" or t.attrs.get("schedule",{}).get("condition"):
            continue
        # Instructions require direct reads and acquired storage simultaneously.
        used = set(t.allocate)
        used.update(a.storage for a in t.cost.accesses)
        here = list(live[key.rank])
        for sid in used:
            item = base.storage.objects[sid]
            if sid.device == key.rank and sid.domain == "device" and not item.persistent:
                here.append((sid,item.size,item.expression is None))
        cuts[key.rank,key] = here
    return cuts


def _fixed_requirements(base, machine, updates):
    """Use mandatory serial-stage quantities only. Dynamic/optional work stays zero."""
    if any(t.cost.expression or t.attrs.get("bitmap") or
           t.attrs.get("schedule",{}).get("condition") for t in base.instructions.values()):
        return ()
    devices = tuple(machine.devices.values())
    amounts, rates, traffic = Counter(), {}, Counter()
    for key,t in base.instructions.items():
        if t.phase not in ("forward","backward"):
            continue
        for stage in t.stages:
            for part in stage.get("essential", ()):
                for kind, work in part.items():
                    ident = key.rank, kind
                    quota = devices[key.rank].get("peaks",{}).get(kind)
                    if kind == "HBM":
                        hbm = devices[key.rank].get("hbm",{})
                        quota = (hbm.get("read",0)+hbm.get("write",0)
                                 if hbm.get("read") and hbm.get("write") else None)
                    rates[ident] = quota
                    amounts[ident] += work*updates
    for message in base.messages.values():
        if not message.route:
            continue
        for resource,amount in message.route.totals.items():
            traffic[resource] += amount*updates
    return tuple(Demand("HBM" if k[1]=="HBM" else "compute",k,n,(rates[k],))
                 for k,n in amounts.items()) + tuple(
                     Demand("egress",resource,n,(machine.capacities.get(resource),))
                     for resource,n in traffic.items())


def stream_loops(plan, machine, updates):
    """Each real stream is serialized across frames, including its wrap edge."""
    devices = tuple(machine.devices.values())
    templates = plan.base.instructions
    loops = []
    for (rank,lane), instructions in plan.schedule.streams.items():
        ordered = []
        for key in instructions:
            t = templates[key]
            if (t.phase not in ("forward","backward") or key in plan.ranks[rank].conditions
                    or t.cost.expression or t.attrs.get("bitmap")):
                continue
            amount = sum(lower_bound(stage.get("essential",()),devices[rank].get("peaks",{}))
                         for stage in t.stages)
            if amount:
                ordered.append((key,amount))
        if ordered:
            edges = tuple((key,ordered[(i+1)%len(ordered)][0],duration*updates,
                           int(i==len(ordered)-1)) for i,(key,duration) in enumerate(ordered))
            loops.append(Loop(edges,period_distance=True))
    return tuple(loops)


class BoundEstimator:
    """Build once per request. Unknown terms contribute zero and retain their witnesses."""
    def __init__(self, prepared=None):
        self.prepared = prepared
        self.root = self.facts() if prepared is not None else Facts(())

    def facts(self, base=None, inherited=0):
        p = self.prepared
        reserve = p.snapshot.constraints["reserve_bytes"]
        devices = tuple(p.machine.devices.values())
        limits = {rank:d["memory"]-reserve for rank,d in enumerate(devices)
                  if d.get("memory") is not None}
        # A conversion may use the fastest allowed precision. Take a physical ceiling.
        rates = tuple(max(d.get("peaks",{}).values(),default=None) for d in devices)
        periods = []
        cycles = p.snapshot.conditions["simulation"]["timed_cycles"]
        for i,seq in enumerate(p.workload.sequences):
            if seq.pressure:
                continue
            updates = len(seq.updates)
            tokens = sum(u.tokens for u in seq.updates)
            work = 0
            for j in range(updates):
                graph = p.graph.at(i,j)
                work += sum(t.work.flops for t in graph.calls
                            if t.op in ("Linear","LinearDX","LinearDW")
                            and t.phase in ("forward","backward"))
            essential = [Demand("compute",("linear",tuple(range(len(devices)))),work,rates)]
            if base is not None and not p.snapshot.conditions.get("bindings"):
                essential.extend(_fixed_requirements(base,p.machine,updates))
            periods.append(Period(i,updates,seq.weight,cycles,tokens,essential))
        cuts = _cuts(base) if base is not None else {}
        return Facts(periods,cuts,limits,inherited)

    def scheduled(self, plan, inherited):
        if self.prepared.snapshot.conditions.get("bindings"):
            return inherited
        periods = tuple(Period(p.index,p.updates,p.weight,p.cycles,p.tokens,p.mandatory,
                               stream_loops(plan,self.prepared.machine,p.updates))
                        for p,_,_ in inherited.periods)
        refined = self.bounds(Facts(periods,inherited=inherited.lower))
        return Bound(refined.lower,refined.tokens,refined.periods,inherited.lower,
                     inherited.cuts,inherited.peaks,inherited.failures)

    def bounds(self, branch):
        """branch is a Facts snapshot or a prefix exposing one via .facts."""
        facts = branch if isinstance(branch,Facts) else branch.facts
        sizes, peaks = coexist(facts.cuts)
        failures = tuple(Failure("REJECTED","necessary_capacity",str(rank),
                                 actual=n,required=facts.limits[rank])
                         for rank,n in peaks.items()
                         if facts.limits.get(rank) is not None and n > facts.limits[rank])
        evidence = []
        elapsed = attempts = tokens = 0
        for period in facts.periods:
            terms, lower = period.evidence()
            evidence.append((period,terms,lower))
            elapsed += lower*period.count
            attempts += period.count
            if period.tokens is None:
                tokens = None
            elif tokens is not None:
                tokens += period.tokens*period.count/period.updates
        mean = elapsed/attempts if attempts else Fraction(0)
        average = tokens/attempts if attempts and tokens is not None else None
        return Bound(max(mean,facts.inherited),average,evidence,facts.inherited,
                     sizes,peaks,failures)
