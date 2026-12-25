"""Exact ranking and coverage proofs, independent of the simulation backend."""
from dataclasses import dataclass, replace
from fractions import Fraction

from ..common.contracts import Record, sort_key
from ..common.units import NS_PER_SECOND
from ..evaluation.evaluation import ordering
from .bounds import Bound


@dataclass(frozen=True)
class Outcome(Record):
    key: object
    split: object
    order: tuple
    status: str
    bound: Bound
    step_ns: object = None
    qualified: bool = False
    interval: object = None
    evidence: object = None
    necessary: bool = False

    @property
    def contradiction(self):
        return self.step_ns is not None and self.step_ns < self.bound.lower

    @property
    def eligible(self):
        return (self.qualified and self.status == "FEASIBLE" and self.step_ns is not None
                and self.step_ns > 0 and not self.contradiction)


@dataclass(frozen=True)
class Region(Record):
    status: str
    bound: Bound
    split: object = None
    entry: object = None
    threshold: object = None
    basis: tuple = ()


@dataclass(frozen=True)
class Ranked(Record):
    outcome: Outcome
    indistinguishable: bool
    schedule_optimal: bool


@dataclass(frozen=True)
class Assessment(Record):
    status: str
    ranking: tuple
    selected: tuple
    threshold: object
    optimal: bool
    unresolved: tuple
    lowest_ns: object
    improvement: object
    theoretical_ns: object
    tgs_ceiling: object
    contradictions: tuple
    reopened: tuple

    @property
    def fastest(self):
        return self.ranking[0].outcome if self.ranking else None


def finalists(outcomes):
    """Only one actual complete schedule represents each outer split."""
    winners = {}
    for item in outcomes:
        if item.eligible:
            previous = winners.get(item.split)
            if previous is None or (item.step_ns,sort_key(item.order)) < (previous.step_ns,sort_key(previous.order)):
                winners[item.split] = item
    return ordering((v.step_ns,v.order,v.interval,v) for v in winners.values())


def cutoff(ordered, k):
    if k is None or len(ordered)<k:
        return None
    return ordered[k-1][0].step_ns


def assess(outcomes, regions=(), *, devices=1, tokens=None, k=1):
    """k=None means full listing. A failed proof reopens exactly its dependent regions."""
    if k is not None and (type(k) is not int or k < 1):
        raise ValueError("k must be positive")
    outcomes = tuple(outcomes)
    regions = tuple(regions)
    invalid = tuple(o for o in outcomes if o.contradiction)
    ordered = finalists(outcomes)
    threshold = cutoff(ordered,k)
    basis = {o.key for o in outcomes if o.eligible}
    reopened = tuple(r for r in regions if r.status == "PRUNED" and
                     (not set(r.basis) <= basis or not r.bound.prune(threshold)))
    coverage = [replace(r,status="FRONTIER",basis=(),threshold=None)
                if r in reopened else r for r in regions]
    for o in outcomes:
        if o.contradiction or not o.eligible and o.status != "REJECTED":
            status = "PENDING" if o.contradiction or o.status=="FEASIBLE" else o.status
            coverage.append(Region(status,o.bound,o.split,o.key))
    pending = tuple(r for r in coverage if not r.bound.failures)
    remaining = tuple(r for r in pending if not r.bound.prune(threshold))
    ranking = []
    for o, overlap in ordered:
        still_possible = any(r.split in (o.split,None) and r.bound.lower <= o.step_ns for r in pending)
        ranking.append(Ranked(o,overlap,not still_possible))
    fastest = ranking[0].outcome.step_ns if ranking else None
    lowest = min((r.bound.lower for r in pending),default=None)
    gap = None
    if fastest is not None:
        best = min(fastest,lowest) if lowest is not None else fastest
        gap = 1 - Fraction(best)/Fraction(fastest)
    physical = [o.bound.lower for o in outcomes if not o.necessary and not o.bound.failures]
    physical.extend(r.bound.lower for r in regions if not r.bound.failures)
    minimum = min(physical,default=None)
    upper = None
    if minimum and tokens is not None and devices > 0:
        upper = Fraction(tokens)*NS_PER_SECOND/(devices*Fraction(minimum))
    if invalid:
        status = "CONTRADICTION"
    elif any(r.status != "PENDING" for r in remaining):
        status = "INCOMPLETE"
    elif remaining:
        status = "PENDING"
    elif ranking:
        status = "OPTIMAL"
    else:
        status = "EXCLUDED"
    return Assessment(status,ranking,ranking[:k],threshold,status=="OPTIMAL",
                      pending,lowest,gap,minimum,upper,invalid,reopened)
