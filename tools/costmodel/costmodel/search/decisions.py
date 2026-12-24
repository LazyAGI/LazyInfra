"""Finite ordered domains, actual choices and traffic-based placement."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

from ..common.contracts import Failure, Incompatible, InputError, Record, digest, freeze, sort_key
from ..common.units import ratio


FAMILIES = ("device", "ordinary", "expert", "table", "placement",
            "communication", "storage", "stream")
STREAM_ORDER = ("count", "assign", "order", "submit", "priority")


def factors(n):
    small = [x for x in range(1, isqrt(n)+1) if n % x == 0]
    return tuple(small + [n//x for x in reversed(small) if n//x != x])


def finite(values):
    """Integer ranges are inclusive. Catalog order is significant."""
    if isinstance(values, Mapping):
        start, stop, step = (values[k] for k in ("start", "stop", "step"))
        if type(step) is not int or step <= 0:
            raise InputError("step", "range", step, "positive integer")
        values = range(start, stop+1, step)
    if isinstance(values, (set,frozenset)):
        values = sorted(values,key=sort_key)
    if isinstance(values, str):
        raise InputError("domain", "values", values, "finite array")
    return tuple(dict.fromkeys(freeze(v) for v in values))


@dataclass(frozen=True)
class Column(Record):
    family: str
    key: object
    values: tuple
    default: object = None
    condition: object = True
    allowed: object = None
    scores: tuple = ()

    @property
    def options(self):
        return self.values if self.allowed is None else self.allowed

    def resolve(self, supplied):
        if self.condition is False:
            return "NA", None
        if self.condition is None:
            return "OPEN", None
        if self.key in supplied:
            value = supplied[self.key]
            if value not in self.options:
                raise InputError("conflict", str(self.key), value, self.options)
            return "FIXED", value
        if self.default is not None and self.default in self.options:
            return "DEFAULT", self.default
        return "OPEN", None

    def choose(self, value):
        if value not in self.options:
            raise InputError("conflict", str(self.key), value, self.options)
        return Choice(self.family, self.key, value, self.values.index(value))


@dataclass(frozen=True)
class Choice(Record):
    family: str
    key: object
    value: object
    ordinal: int


def decision_key(choices):
    # Within each family keep generation order. A preview may revisit communication.
    return tuple((i, choice.ordinal) for i, family in enumerate(FAMILIES)
                 for choice in choices if choice.family == family)


def preferred(key, options, hints):
    """Keep the canonical seed. Rank remaining trials by explicitly known pressure."""
    if len(options)<3 or not hints:
        return options
    reverse = False
    if key in ("T","U"):
        reverse = hints.get("fast_domain") and not any(hints.get(k) for k in
                  ("small_matrix","reduction_tail","kv_replication"))
    elif key == "D":
        reverse = hints.get("batch_spare") and not any(hints.get(k) for k in
                  ("few_microbatches","bubbles","gradient_tail"))
    elif key in ("F","J"):
        if hints.get("state_pressure") and not hints.get("gather_tail"):
            width = hints.get("domain_size",1)
            return (options[0],*sorted(options[1:],key=lambda n:(n>width, -n if n<=width else n)))
    elif key == "C":
        if hints.get("activation_pressure") and not hints.get("kv_replication"):
            need = hints.get("resident_cp",1)
            return (options[0],*sorted(options[1:],key=lambda n:(n<need,n)))
    elif key == "E":
        if hints.get("expert_skew"):
            width = hints.get("domain_size",1)
            if not hints.get("hotspot_pressure"):
                return (options[0],*sorted(options[1:],key=lambda n:(n>width,-n)))
            reverse = True
    elif key == "P":
        reverse = hints.get("balanced_stages") and not any(hints.get(k) for k in
                  ("shared_crossings","few_microbatches","stage_imbalance"))
    if reverse:
        return (options[0],*reversed(options[1:]))
    return options


class DecisionTable:
    def __init__(self, *restrictions):
        self.domains = {}
        self.locks = {}
        for limits in restrictions:
            for key, values in limits.get("domains", {}).items():
                allowed = finite(values)
                if key in self.domains:
                    allowed = tuple(v for v in self.domains[key] if v in allowed)
                self.domains[key] = allowed
            for key, value in limits.get("locks", {}).items():
                value = freeze(value)
                if key in self.locks and self.locks[key] != value:
                    raise InputError("conflict", str(key), value, self.locks[key])
                self.locks[key] = value
        for key, allowed in self.domains.items():
            if not allowed or key in self.locks and self.locks[key] not in allowed:
                raise InputError("conflict", str(key), self.locks.get(key), allowed)
        self.hints = freeze({k:v for limits in restrictions
                             for k,v in limits.get("hints",{}).items()})
        self.columns = {}

    def column(self, family, key, values, *, condition=True, default=None, scores=()):
        values = finite(values)
        allowed = tuple(x for x in values if x in self.domains.get(key, values)
                        and (key not in self.locks or x == self.locks[key]))
        if not allowed and condition is True:
            raise Incompatible("empty_domain", key, self.locks.get(key), values)
        allowed = preferred(key,allowed,self.hints)
        if default is None and len(values)==1 and family!="stream":
            default = values[0]
        col = Column(family, key, values, default, condition, allowed, scores)
        self.columns[col] = col
        return col


def restore_choices(common, rows):
    """Rows are (source columns, source ordinals). Keep repeats as measurements."""
    groups, pending = {}, []
    for source, indices in rows:
        try:
            actual = {}
            for col in source:
                if col.condition is False:
                    continue
                if col.condition is None:
                    raise ValueError(col.key)
                if col.key in indices:
                    n = indices[col.key]
                    if type(n) is not int or not 0 <= n < len(col.options):
                        raise ValueError(col.key)
                    actual[col.key] = col.options[n]
                else:
                    state, value = col.resolve({})
                    if state != "DEFAULT":
                        raise ValueError(col.key)
                    actual[col.key] = value
            restored = []
            for col in common:
                state, value = col.resolve(actual)
                if state == "NA":
                    continue
                if state == "OPEN":
                    raise ValueError(col.key)
                restored.append(col.choose(value))
            if set(actual) - {item.key for item in restored}:
                raise ValueError("extra column")
            groups.setdefault(tuple(restored), []).append(indices)
        except (ValueError, IndexError, KeyError) as exc:
            pending.append(Failure("PENDING", "unresolved_choice", str(exc), actual=indices))
    return tuple((k, tuple(groups[k])) for k in sorted(groups, key=decision_key)), tuple(pending)


def average_traffic(sequences):
    """(weight, timed cycles, updates per cycle, group -> directed bytes)."""
    totals = {}
    count = 0
    for weight, cycles, updates, groups in sequences:
        mult = ratio(weight) * cycles
        count += mult * updates
        for group, edges in groups.items():
            bucket = totals.setdefault(group, Counter())
            for edge, amount in edges.items():
                bucket[edge] += mult * amount
    return freeze({g: {edge: n / count for edge, n in edges.items()}
                   for g, edges in totals.items()})


def member_order(size, groups):
    ordered = {}
    for group in sorted(groups, key=lambda g: (-sum(groups[g].values()), sort_key(g))):
        for m in sorted({i for pair in groups[group] for i in pair}):
            ordered[m] = None
    return tuple(dict.fromkeys((*ordered, *range(size))))


class Placement:
    """Directional scores are hints. Only a proved disconnection is fatal."""
    def __init__(self, size, groups, machine=None, *, paths=None, capacities=None):
        self.size = size
        self.order = member_order(size, groups)
        self.edges = Counter()
        for values in groups.values():
            self.edges.update(values)
        self.machine = machine
        self.paths = paths or {}
        self.capacities = capacities if machine is None else machine.capacities
        self.cache = {}

    def path(self, a, b, amount):
        if self.machine is None:
            return self.paths.get((a, b))
        key = a, b, amount
        if key not in self.cache:
            devices = tuple(self.machine.devices)
            result = self.machine.paths(devices[a], devices[b], max(1, int(amount)))
            if isinstance(result, Failure):
                self.cache[key] = False if result.reason == "unreachable" else None
            else:
                self.cache[key] = tuple(resource for hop in result[0].hops for link in hop.edges
                                        for resource in self.machine.links[link]["resources"])
        return self.cache[key]

    def score(self, assigned):
        loads = Counter()
        unknown = False
        for (src, dst), amount in self.edges.items():
            if not amount or src not in assigned or dst not in assigned or src == dst:
                continue
            resources = self.path(assigned[src], assigned[dst], amount)
            if resources is False:
                raise Incompatible("unreachable", (src, dst), (assigned[src], assigned[dst]))
            if not resources:
                unknown = True
                continue
            for resource in resources:
                loads[resource] += amount
        if unknown or any(not (self.capacities or {}).get(k) for k in loads):
            return None
        return max((Fraction(n)/ratio(self.capacities[k]) for k,n in loads.items()),
                   default=Fraction(0))

    def candidates(self, assigned, domains=()):
        member = self.order[len(assigned)]
        scores = {}
        for device in range(self.size):
            if device in assigned.values():
                continue
            mapping = dict(assigned)
            mapping[member] = device
            if any(member in group and len(group) > 1 and
                   not any({mapping[i] for i in group if i in mapping} <= set(pool)
                           for pool in pools) for group, pools in domains):
                continue
            try:
                scores[device] = self.score(mapping)
            except Incompatible:
                continue
        return tuple(sorted(scores, key=lambda d: (scores[d] is None, scores[d], d))), scores


def schedule_identity(schedule, split, *, sync=(), buffers=()):
    """Rename only physically identical streams by first use in instruction order."""
    stream_map = {}
    streams = []
    for lane, seq in sorted(schedule.streams.items(),
                            key=lambda pair: (pair[0][0], min(map(sort_key, pair[1])))):
        rank, number = lane
        device = schedule.devices[rank]
        spec = device.streams[number]
        stream_map[lane] = len(streams)
        streams.append((rank, spec, schedule.priorities[lane], seq))
    # Sync records may refer to actual lane labels. Retain full signal identities.
    signals = tuple((rank, stream_map[rank, item.stream], item.kind, item.signal,
                     item.command, item.host_ns, item.device_ns) for rank, item in sync)
    policy = {k:v for k,v in schedule.policy.items() if k not in ("locks", "fixed_submit")}
    capacities = {r:(d.depth,d.record_ns,d.wait_ns,d.host_record_ns,d.host_wait_ns)
                  for r,d in schedule.devices.items()}
    return digest((split, streams, capacities, policy, schedule.queues,
                   tuple(sorted(signals, key=sort_key)), buffers))


def plan_identity(plan, split):
    sync = ((rank, item) for rank, program in plan.ranks.items()
            for item in (*program.records, *program.waits))
    return schedule_identity(plan.schedule, split, sync=sync, buffers=plan.storage)
