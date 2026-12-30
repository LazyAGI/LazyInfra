"""Screen committed memory peaks separately from simulated physical allocation."""

from ..common.contracts import FrozenRecord
from ..simulation.memory import Reservation
from ..simulation.native_records import is_native
from ..planning.columns import native


class Capacity(FrozenRecord):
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
    seen = set()
    resources = dict(reference.budgets)
    failed = {}
    peaks = {}
    observed = {}
    for r in records:
        complete = complete and not r.failure and r.sequence not in seen
        seen.add(r.sequence)
        refused = failed_resource(r.failure)
        if refused:
            resources.setdefault(refused, None)
            failed.setdefault(refused, (r.sequence, r.failure))
        for location in r.peaks:
            resources.setdefault(location, None)
        if is_native(r):
            selected = {}
            for k, (value, ordinal) in r.changes.facts["peaks"].items():
                if len(k) == 2 or (k[2:] == ("pinned",) and value):
                    resources.setdefault(k, None)
                observed.setdefault(k, set()).add(r.sequence)
                if k not in peaks or peaks[k][0] < value:
                    if ordinal not in selected:
                        selected[ordinal] = native.peak_snapshot(r.changes.handle, ordinal)
                    peaks[k] = value, r.sequence, selected[ordinal]
            continue
        for change in r.select("memory"):
            snap = change.detail["snapshot"]
            key = snap.location
            resources.setdefault(key, None)
            if snap.pinned:
                resources.setdefault((*key, "pinned"), None)
            amounts = {key: snap.total, (*key, "pinned"): snap.pinned}
            amounts.update(((*key, "pool", name), pool["reserved"]) for name, pool in snap.pools.items())
            for k, value in amounts.items():
                observed.setdefault(k, set()).add(r.sequence)
                if k not in peaks or peaks[k][0] < value:
                    peaks[k] = value, r.sequence, snap
    corrections = reference.corrections
    if reference.correction_version != reference.version or reference.version is None:
        corrections = {}
    results = {}
    for key, limit in resources.items():
        reserve = reference.reserve if key[1:] == ("device",) else 0
        budget = limit - reserve if limit is not None else None
        peak, sequence, snap = peaks.get(key, (None, None, None))
        correction = corrections.get(key)
        corrected = peak + correction if peak is not None and correction is not None else None
        failure = None
        if key in failed:
            sequence, failure = failed[key]
            status, reason = "REJECTED", failure.reason
        elif key in reference.unknown_timing:
            status, reason = "PENDING", "unknown_timing"
        elif budget is None:
            status, reason = "PENDING", "missing_budget"
        elif peak is not None and peak > budget:
            status, reason = "REJECTED", "raw_excess"
        elif peak is None or observed.get(key) != expected:
            status, reason = "PENDING", "missing_peak"
        elif not complete or seen != expected:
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
