"""Finite ordered domains, actual choices and traffic-based placement."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from fractions import Fraction
from functools import cache
from itertools import chain
from math import isqrt

from ..common.contracts import (Failure, Incompatible, FrozenRecord, freeze, sort_key, validate,
                                validate_fields, value_key)
from ..common.units import ratio


FAMILIES = ("device", "ordinary", "expert", "table", "placement",
            "communication", "storage", "stream")


def factors(n):
    small = [x for x in range(1, isqrt(n)+1) if n % x == 0]
    return tuple(small + [n//x for x in reversed(small) if n//x != x])


def _domain(values):
    """Integer ranges are inclusive. Catalog order is significant."""
    if isinstance(values, Mapping):
        validate_fields(values, "range", ("start", "stop", "step"))
        start, stop, step = (values[k] for k in ("start", "stop", "step"))
        validate(all(type(n) is int for n in (start, stop, step)) and step > 0, "range", "domain", values)
        values = range(start, stop+1, step)
    if isinstance(values, (set,frozenset)):
        values = sorted(values,key=sort_key)
    validate(not isinstance(values, (str, bytes, bytearray)), "domain", "values", values, "finite array")
    return {value_key(v): v for v in map(freeze, values)}


def finite(values):
    return tuple(_domain(values).values())


class Column(FrozenRecord):
    family: str
    key: object
    values: tuple
    allowed: object = None
    scores: tuple = ()

    @property
    def options(self):
        return self.values if self.allowed is None else self.allowed

    def choose(self, value):
        key = value_key(value)
        ordinal = next((i for i, v in enumerate(self.values) if value_key(v) == key), None)
        validate(ordinal is not None and (self.allowed is None or key in map(value_key, self.allowed)),
                 "conflict", str(self.key), value, self.options)
        return Choice(self.family, self.key, value, ordinal)


class Choice(FrozenRecord):
    family: str
    key: object
    value: object
    ordinal: int


def decision_key(choices):
    # Within each family keep generation order. A preview may revisit communication.
    groups = defaultdict(list)
    for choice in choices:
        groups[choice.family].append(choice.ordinal)
    return tuple((i, ordinal) for i, family in enumerate(FAMILIES) for ordinal in groups.get(family, ()))


def preferred(key, options, hints):
    """Keep the canonical seed. Rank remaining trials by explicitly known pressure."""
    if len(options)<3 or not hints:
        return options
    width = hints.get("domain_size", 1)
    if key in ("F", "J") and hints.get("state_pressure") and not hints.get("gather_tail"):
        return (options[0], *sorted(options[1:], key=lambda n: (n > width, -n if n <= width else n)))
    if key == "C" and hints.get("activation_pressure") and not hints.get("kv_replication"):
        need = hints.get("resident_cp", 1)
        return (options[0], *sorted(options[1:], key=lambda n: (n < need, n)))
    if key == "E" and hints.get("expert_skew") and not hints.get("hotspot_pressure"):
        return (options[0], *sorted(options[1:], key=lambda n: (n > width, -n)))
    for fields, hint, blockers in (
            (("T", "U"), "fast_domain", ("small_matrix", "reduction_tail", "kv_replication")),
            (("D",), "batch_spare", ("few_microbatches", "bubbles", "gradient_tail")),
            (("P",), "balanced_stages", ("shared_crossings", "few_microbatches", "stage_imbalance"))):
        if key in fields and hints.get(hint) and not any(hints.get(k) for k in blockers):
            return (options[0], *reversed(options[1:]))
    return options


class DecisionTable:
    def __init__(self, *restrictions):
        domains = {}
        self.locks = {}
        for limits in restrictions:
            for key, values in limits.get("domains", {}).items():
                allowed = _domain(values)
                if key in domains:
                    allowed = {k: v for k, v in domains[key].items() if k in allowed}
                domains[key] = allowed
            for key, value in limits.get("locks", {}).items():
                value = freeze(value)
                if key in self.locks:
                    validate(value_key(self.locks[key]) == value_key(value), "conflict", str(key), value, self.locks[key])
                self.locks[key] = value
        self.domains = {k: tuple(values.values()) for k, values in domains.items()}
        for key, allowed in self.domains.items():
            validate(allowed and (key not in self.locks or value_key(self.locks[key]) in domains[key]),
                     "conflict", str(key), self.locks.get(key), allowed)
        domains.update((key, {value_key(v): v}) for key, v in self.locks.items())
        self._allowed = domains
        self.hints = freeze({k:v for limits in restrictions
                             for k,v in limits.get("hints",{}).items()})
        self.columns = {}

    def restricted(self, key):
        locked = (self.locks[key],) if key in self.locks else None
        return self.domains.get(key, locked)

    def permits(self, key, value):
        return key not in self._allowed or value_key(value) in self._allowed[key]

    def column(self, family, key, values, *, scores=()):
        domain = _domain(values)
        values = tuple(domain.values())
        limits = self._allowed.get(key)
        allowed = values if limits is None else tuple(v for k, v in domain.items() if k in limits)
        if not allowed:
            raise Incompatible("empty_domain", key, self.locks.get(key), values)
        col = Column(family, key, values, preferred(key, allowed, self.hints), scores)
        self.columns[col] = None
        return col

    def pick(self, family, key, values, *, scores=()):
        column = self.column(family, key, values, scores=scores)
        if len(column.options) == 1:
            return column.options[0]
        return (yield column)


def average_traffic(sequences):
    """(weight, timed cycles, updates per cycle, group -> directed bytes)."""
    totals = defaultdict(Counter)
    count = 0
    for weight, cycles, updates, groups in sequences:
        mult = ratio(weight) * cycles
        count += mult * updates
        for group, edges in groups.items():
            bucket = totals[group]
            for edge, amount in edges.items():
                bucket[edge] += mult * amount
    return freeze({g: {edge: n / count for edge, n in edges.items()}
                   for g, edges in totals.items()})


def member_order(size, groups):
    priority = sorted(groups, key=lambda g: (-sum(groups[g].values()), sort_key(g)))
    members = (rank for g in priority for rank in sorted(set(chain.from_iterable(groups[g]))))
    order = tuple(dict.fromkeys(chain(members, range(size))))
    validate(len(order) == size and all(type(i) is int for i in order), "rank", "traffic", order)
    return order


class Placement:
    """Directional scores are hints. Only a proved disconnection is fatal."""
    def __init__(self, size, groups, machine):
        self.size = size
        self.order = member_order(size, groups)
        self.edges = Counter()
        for values in groups.values():
            self.edges.update(values)
        self.machine = machine
        self.devices = tuple(machine.devices)
        self.path = cache(self.path)

    def path(self, a, b, amount):
        result = self.machine.paths(self.devices[a], self.devices[b], max(1, int(amount)))
        if isinstance(result, Failure):
            return False if result.reason == "unreachable" else None
        return tuple(resource for hop in result[0].hops for link in hop.edges
                     for resource in self.machine.links[link]["resources"])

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
        capacities = self.machine.capacities
        if unknown or any(not capacities.get(k) for k in loads):
            return None
        return max((Fraction(n)/ratio(capacities[k]) for k,n in loads.items()),
                   default=Fraction(0))

    def candidates(self, assigned, domains=()):
        member = self.order[len(assigned)]
        scores = {}
        for device in sorted(set(range(self.size)).difference(assigned.values())):
            mapping = {**assigned, member: device}
            if any(member in group and len(group) > 1 and
                   not any({mapping[i] for i in group if i in mapping} <= set(pool)
                           for pool in pools) for group, pools in domains):
                continue
            try:
                scores[device] = self.score(mapping)
            except Incompatible:
                continue
        return tuple(sorted(scores, key=lambda d: (scores[d] is None, scores[d], d))), scores
