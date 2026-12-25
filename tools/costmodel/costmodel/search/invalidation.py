"""Reuse of plans and complete traces under verified content and qualification keys."""
from dataclasses import dataclass

from ..common.contracts import Record, digest
from ..evaluation.evaluation import Evaluation, Evaluator
from ..evaluation.replay import CandidateRunner


@dataclass(frozen=True)
class ReuseKeys(Record):
    prediction: str
    qualification: str


def reuse_keys(prepared, plan):
    prediction = digest((prepared.keys.prediction, plan.fingerprint))
    # The snapshot excludes correction tables from raw simulation. Re-screen their
    # version, measured scope and values before even considering eligibility.
    formal = digest((prediction, prepared.keys.formal, prepared.snapshot.conditions["coverage"]))
    return ReuseKeys(prediction, formal)


def seed_revision(session, previous):
    """Restart coverage at the root, carrying neither cutoffs nor old outcomes.

    Lowered plans have an exact training key. Only seed them for an
    unchanged prediction version. Search will apply new bounds before binding.
    """
    same = session.prepared.keys.prediction == previous.keys.prediction
    reopened = [r.entry for r in previous.pruned]
    for kind, entry, detail in previous.history:
        if kind == "failure" and detail.reason == "necessary_capacity":
            reopened.append(entry)
        elif kind == "lease" and same and detail in previous.plans:
            session.bases[entry.training] = previous.plans[detail].base
    if previous.keys.formal == session.prepared.keys.formal:
        # A stale acceptance must not spring back to life through a cached trace.
        for key, ev in previous.evaluations.items():
            if ev.formal and not previous.outcomes[key].qualified:
                session.revoked.add(key)
    return tuple(reopened)


def rescreen(prepared, job, previous):
    """Return a new evaluation over complete raw traces, or require a run."""
    old = previous.evaluations.get(job.key)
    if not isinstance(old, Evaluation) or not old.records or any(r.failure for r in old.records):
        return None
    if (old.reference.version != previous.keys.prediction
            or old.reference.task != prepared.keys.comparison
            or digest((previous.keys.prediction, old.plan)) != reuse_keys(prepared, job.plan).prediction):
        return None
    runner = CandidateRunner(prepared, job.plan)
    return Evaluator().evaluate(job.plan, old.records, runner.timed_reference(job.plan))
