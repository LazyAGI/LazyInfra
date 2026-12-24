"""Screen committed memory peaks separately from simulated physical allocation."""
from dataclasses import dataclass

from ..common.contracts import Record
from ..simulation.memory import Reservation


@dataclass(frozen=True)
class Capacity(Record):
    key: tuple
    peak: object
    correction: object
    corrected: object
    budget: object
    status: str
    reason: str
    sequence: object
    snapshot: object
    failure: object


def amount(snapshot, key):
    if (snapshot.device, snapshot.domain) != key[:2]:
        return None
    if len(key) == 2:
        return snapshot.total
    if key[2] == "pinned":
        return snapshot.pinned
    if key[2] == "pool" and key[3] in snapshot.pools:
        return snapshot.pools[key[3]]["reserved"]


def failed_resource(failure):
    if not failure or failure.status != "REJECTED":
        return None
    request = failure.actual
    if not isinstance(request, Reservation) or request.status != "FAILED":
        return None
    device, domain, pool, _ = request.location
    if request.reason == "pinned":
        return device, domain, "pinned"
    if request.reason == "quota":
        return device, domain, "pool", pool
    return device, domain


def assess_capacity(records, reference, *, complete=True):
    """A resource key is (id,domain) optionally extended by 'pinned' or 'pool',name."""
    expected = {s.index for s in reference.sequences}
    complete = complete and expected == {r.sequence for r in records if not r.failure}
    resources = dict(reference.budgets)
    failed = {}
    peaks = {}
    observed = {}
    for r in records:
        refused = failed_resource(r.failure)
        if refused:
            resources.setdefault(refused, None)
            failed.setdefault(refused, (r.sequence, r.failure))
        for location in r.peaks:
            resources.setdefault(location, None)
        for change in r.select("memory"):
            snap = change.detail["snapshot"]
            key = snap.device, snap.domain
            resources.setdefault(key, None)
            if snap.pinned:
                resources.setdefault((*key, "pinned"), None)
            for k in (key, (*key, "pinned"), *((*key, "pool", p) for p in snap.pools)):
                value = amount(snap, k)
                observed.setdefault(k, set()).add(r.sequence)
                if k not in peaks or peaks[k][0] < value:
                    peaks[k] = value, r.sequence, snap
    results = {}
    for key, limit in resources.items():
        reserve = reference.reserve if key[1:] == ("device",) else 0
        budget = limit - reserve if limit is not None else None
        peak, sequence, snap = peaks.get(key, (None, None, None))
        uncertainty = reference.unknown_timing
        correction = reference.corrections.get(key)
        if reference.correction_version != reference.version or reference.version is None:
            correction = None
        corrected = peak + correction if peak is not None and correction is not None else None
        failure = None
        if key in uncertainty:
            status, reason = "PENDING", "unknown_timing"
        elif key in failed:
            sequence, failure = failed[key]
            status, reason = "REJECTED", failure.reason
        elif budget is None:
            status, reason = "PENDING", "missing_budget"
        elif peak is not None and peak > budget:
            status, reason = "REJECTED", "raw_excess"
        elif peak is None or observed.get(key) != expected:
            status, reason = "PENDING", "missing_peak"
        elif not complete:
            status, reason = "PENDING", "partial_trace"
        elif correction is None:
            status, reason = "PENDING", "missing_correction"
        elif corrected > budget:
            status, reason = "PENDING", "correction_excess"
        else:
            status, reason = "PASS", "covered"
        results[key] = Capacity(key, peak, correction, corrected, budget, status, reason,
                                sequence, snap, failure)
    return results
