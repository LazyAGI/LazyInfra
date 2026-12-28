"""Exact ranking and coverage proofs, independent of the simulation backend."""
from dataclasses import replace
from fractions import Fraction

from ..common.contracts import FrozenRecord, sort_key
from ..common.units import NS_PER_SECOND
from ..evaluation.evaluation import ordering
from .bounds import Bound


class Outcome(FrozenRecord):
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


class Region(FrozenRecord):
    status: str
    bound: Bound
    split: object = None
    entry: object = None
    threshold: object = None
    basis: tuple = ()


class Ranked(FrozenRecord):
    outcome: Outcome
    indistinguishable: bool
    schedule_optimal: bool


class Assessment(FrozenRecord):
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
    if k is not None and (type(k) is not int or k < 1):
        raise ValueError("k must be positive")
    if k is not None and len(ordered) >= k:
        return ordered[k-1][0].step_ns


def ranking_cutoff(outcomes, k):
    ordered = finalists(outcomes)
    return ordered, cutoff(ordered, k)


def assess(outcomes, regions=(), *, devices=1, tokens=None, k=1):
    """k=None means full listing. A failed proof reopens exactly its dependent regions."""
    outcomes = tuple(outcomes)
    regions = tuple(regions)
    invalid = tuple(o for o in outcomes if o.contradiction)
    ordered, threshold = ranking_cutoff(outcomes, k)
    basis = {o.key for o in outcomes if o.eligible}
    reopened, coverage = [], []
    for r in regions:
        if r.status == "PRUNED" and (not set(r.basis) <= basis or not r.bound.prune(threshold)):
            reopened.append(r)
            r = replace(r, status="FRONTIER", basis=(), threshold=None)
        coverage.append(r)
    for o in outcomes:
        if o.contradiction or not o.eligible and o.status != "REJECTED":
            status = "PENDING" if o.contradiction or o.status=="FEASIBLE" else o.status
            coverage.append(Region(status,o.bound,o.split,o.key))
    pending = tuple(r for r in coverage if not r.bound.failures)
    remaining = tuple(r for r in pending if not r.bound.prune(threshold))
    floors = {}
    for r in pending:
        floors[r.split] = min(floors.get(r.split, r.bound.lower), r.bound.lower)
    ranking = []
    for o, overlap in ordered:
        still_possible = any(k in floors and floors[k] <= o.step_ns for k in (o.split, None))
        ranking.append(Ranked(o,overlap,not still_possible))
    fastest = ranking[0].outcome.step_ns if ranking else None
    lowest = min(floors.values(), default=None)
    gap = None
    if fastest is not None:
        best = fastest if lowest is None else min(fastest, lowest)
        gap = 1 - Fraction(best) / Fraction(fastest)
    physical = [o.bound.lower for o in outcomes if not o.necessary and not o.bound.failures]
    physical.extend(r.bound.lower for r in regions if not r.bound.failures)
    minimum = min(physical,default=None)
    upper = None
    if minimum and tokens is not None and devices > 0:
        upper = Fraction(tokens)*NS_PER_SECOND/(devices*Fraction(minimum))
    if invalid:
        status = "CONTRADICTION"
    elif remaining:
        status = "PENDING" if all(r.status == "PENDING" for r in remaining) else "INCOMPLETE"
    else:
        status = "OPTIMAL" if ranking else "EXCLUDED"
    return Assessment(status,ranking,ranking[:k],threshold,status=="OPTIMAL",
                      pending,lowest,gap,minimum,upper,invalid,reopened)
