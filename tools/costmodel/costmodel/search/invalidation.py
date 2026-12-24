"""Scoped cache propagation and reuse of complete, immutable prediction traces."""
from dataclasses import dataclass, field, replace

from ..common.contracts import Record, digest, freeze
from ..evaluation.evaluation import Evaluation, Evaluator
from ..evaluation.replay import CandidateRunner


# Ordered DAG. A changed message algorithm invalidates the local partition only
# if the selected implementation changes its output layout as well.
# stage, direct version fields, upstream artifacts
_STAGES = (
    ("semantics", ("task",), ()),
    ("weights", (), ("semantics",)),
    ("logic", (), ("semantics",)),
    ("work", ("workload",), ("logic",)),
    ("topology", ("devices",), ()),
    ("layout", ("parallel", "layer_boundary", "microbatch"), ("work", "topology")),
    ("routes", ("expert_skew", "hotspot"), ("work",)),
    ("comparison", (), ("routes",)),
    ("exchange", ("expert_placement", "dynamic_group"), ("comparison", "layout")),
    ("rows", (), ("exchange",)),
    ("grouped_gemm", (), ("rows",)),
    ("reads", ("recompute", "checkpoint", "save", "offload", "fusion"), ("logic", "layout")),
    ("replay_ops", (), ("reads",)),
    ("reachability", ("interconnect",), ("topology",)),
    ("exclusive", ("calibration", "performance"), ("topology",)),
    ("domain", (), ("reachability", "exclusive")),
    ("messages", ("algorithm", "chunk", "channel", "path", "output_layout"),
     ("exchange", "reachability", "replay_ops")),
    ("shards", ("output_layout",), ("layout",)),
    ("local_ops", ("implementation",), ("shards",)),
    ("sync", (), ("messages",)),
    ("buffers", (), ("messages", "rows")),
    ("hot_paths", (), ("messages",)),
    ("transfers", (), ("replay_ops",)),
    ("workspace", (), ("grouped_gemm", "local_ops", "buffers", "transfers")),
    ("lifetime", (), ("reads", "buffers", "transfers")),
    ("base", (), ("local_ops", "sync", "workspace", "lifetime", "hot_paths")),
    ("schedule", ("stream_count", "assignment", "priority", "prefetch"), ("base",)),
    ("executable", (), ("schedule",)),
    ("allocator", ("pool_quota",), ("executable",)),
    ("simulation", ("limits", "simulation_rules"), ("allocator", "domain")),
    ("contention", (), ("simulation",)),
    ("rates", (), ("contention",)),
    ("waits", (), ("rates",)),
    ("backlog", (), ("waits",)),
    ("timeline", (), ("backlog",)),
    ("slowest", (), ("timeline",)),
    ("peaks", (), ("timeline",)),
    ("error", ("coverage",), ("slowest",)),
    ("capacity", ("reserve",), ("peaks", "error")),
    ("qualification", ("acceptance",), ("capacity", "comparison")),
    ("ranking", (), ("qualification",)),
    ("reopen", (), ("ranking",)),
)
_VERSION_FIELDS = {name for _, names, _ in _STAGES for name in names}


@dataclass(frozen=True)
class Artifact(Record):
    signature: str
    content: str
    value: object


@dataclass(frozen=True)
class Revision(Record):
    """Rebuild only invalidated entries from an absolute, normalized version map.

    build(stage, local_versions, inputs) sees only declared inputs. A failed
    build cannot publish a partially refreshed cache. Versions can be digests
    or the immutable values they name. Omission and explicit null differ.
    """
    artifacts: object = field(default_factory=dict)
    rebuilt: tuple = ()

    def refresh(self, versions, build):
        unknown = set(versions) - _VERSION_FIELDS
        if unknown:
            raise ValueError("unknown version fields: " + repr(sorted(unknown)))
        values, rebuilt = {}, []
        for name, inputs, parents in _STAGES:
            local = freeze({key: versions[key] for key in inputs if key in versions})
            signature = digest((name, local, tuple(values[p].signature for p in parents)))
            old = self.artifacts.get(name)
            if old and old.signature == signature:
                values[name] = old
            else:
                dependencies = freeze({p: values[p].value for p in parents})
                value = freeze(build(name, local, dependencies))
                values[name] = Artifact(signature, digest(value), value)
                rebuilt.append(name)
        return Revision(values, rebuilt)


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
    reference = replace(runner.reference, sequences=old.reference.sequences,
                        expert_rows=old.reference.expert_rows)
    return Evaluator().evaluate(job.plan, old.records, reference)
