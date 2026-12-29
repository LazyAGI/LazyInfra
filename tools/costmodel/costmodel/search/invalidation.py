"""Reuse of plans and complete traces under verified content and qualification keys."""

from ..common.contracts import FrozenRecord, digest
from ..evaluation.evaluation import Evaluation
from ..evaluation.replay import CandidateRunner


class ReuseKeys(FrozenRecord):
    prediction: str
    qualification: str


def reuse_keys(prepared, plan):
    keys = prepared.keys
    prediction = digest((keys.prediction, plan.fingerprint))
    # The snapshot excludes correction tables from raw simulation. Re-screen their
    # version, measured scope and values before even considering eligibility.
    formal = digest((prediction, keys.formal, prepared.snapshot.conditions["coverage"]))
    return ReuseKeys(prediction, formal)


def seed_revision(session, previous):
    """Restart coverage at the root, carrying neither cutoffs nor old outcomes.

    Lowered plans have an exact training key. Only seed them for an
    unchanged prediction version. Search will apply new bounds before binding.
    """
    keys = session.prepared.keys
    same = keys.prediction == previous.keys.prediction
    reopened = [r.entry for r in previous.pruned]
    for kind, entry, detail in previous.history:
        if kind == "failure" and detail.reason == "necessary_capacity":
            reopened.append(entry)
        elif (kind == "lease" and same and entry.training not in session.bases
              and detail in previous.plans and detail in previous.outcomes
              and previous.outcomes[detail].status != "INCOMPLETE"):
            plan = previous.plans[detail]
            if (detail == plan.schedule.fingerprint and plan.schedule.base == plan.base.fingerprint
                    and digest(plan.base.training) == entry.training):
                session.bases[entry.training] = plan.base
                session.recipes[entry.training] = plan.base.training
    if previous.keys.formal == keys.formal:
        # A stale acceptance must not spring back to life through a cached trace.
        for key, ev in previous.evaluations.items():
            if ev.formal and key in previous.outcomes and previous.outcomes[key].status == "PENDING":
                session.revoked.add(key)
    return tuple(reopened)


def rescreen(prepared, job, previous):
    """Return a new evaluation over complete raw traces, or require a run."""
    if (previous is None or previous.keys.prediction != prepared.keys.prediction
            or job.key not in previous.outcomes or previous.outcomes[job.key].status == "INCOMPLETE"):
        return None
    old = previous.evaluations.get(job.key)
    if not isinstance(old, Evaluation) or not old.records or any(r.failure for r in old.records):
        return None
    if (old.schedule != job.plan.schedule or old.plan != job.plan.fingerprint
            or old.summary != previous.outcomes[job.key].evidence
            or old.reference.version != previous.keys.prediction
            or old.reference.task != prepared.keys.comparison):
        return None
    runner = CandidateRunner(prepared, job.plan)
    if runner.validate(job.plan.base, job.plan.schedule):
        return None
    return runner.evaluator.evaluate(job.plan, old.records, runner.timed_reference(job.plan))
