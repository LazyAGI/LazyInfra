"""A single conditional prediction. Search supplies additional candidates only."""
from dataclasses import dataclass, replace

from .common.contracts import Failure, InputError, Record
from .evaluation.replay import CandidateRunner, CostModel as ReplayModel, precision_gap
from .planning.executable import PlanCompiler
from .planning.schedule import Schedule, SchedulePlanner
from .task.prepare import ModelBundle, reject_timings, split_model


@dataclass(frozen=True)
class Prediction(Record):
    structure: str
    prepared: object
    plan: object
    evaluation: object
    schema: str = "Prediction.v1"

    @property
    def status(self):
        ev = self.evaluation
        if any(c.reason in ("raw_excess", "physical") for c in ev.capacity.values()):
            return "OOM"
        return "ESTIMATED" if ev.estimated else ev.status


def gain(before, after):
    """Effective tokens per device-second, including changes to work and device count."""
    for result in (before, after):
        if not isinstance(result, Prediction) or result.schema != "Prediction.v1":
            return None
        ev = result.evaluation
        if (ev.plan != result.plan.fingerprint or not ev.metrics or not ev.metrics.tgs
                or result.status not in ("FEASIBLE", "ESTIMATED") or any(r.failure for r in ev.records)):
            return None
    return after.evaluation.metrics.tgs / before.evaluation.metrics.tgs - 1


class CostModel(ReplayModel):
    def optimize(self, prepared, constraints=None, budget=None):
        from .search.search import SearchSession

        if isinstance(prepared,Failure):
            return prepared
        registry = prepared.require_registry(self.registry)
        if isinstance(registry,Failure):
            return registry
        try:
            session = SearchSession(prepared,constraints,budget,registry=registry)
            issue = CandidateRunner(prepared).reference.check()
            return issue or session.run()
        except InputError as exc:
            return replace(exc.failure,work=prepared.work)
        except (KeyError,IndexError,ValueError,TypeError,AttributeError) as exc:
            return Failure("INVALID_INPUT","configuration","search",actual=str(exc),work=prepared.work)

    def predict(self, bundle, candidate, environment, policy):
        """Bind a structural template and execute exactly one training configuration."""
        try:
            reject_timings((candidate, policy, environment))
            if isinstance(bundle, Failure):
                return bundle
            if not isinstance(bundle, ModelBundle):
                raise InputError("model_bundle", "bundle")
            if set(policy) - {"allow_static", "schedule", "window", "evidence"}:
                raise InputError("unknown", "policy", tuple(policy))
            if bundle.coverage["mode"] == "static" and policy.get("allow_static") is not True:
                return Failure("PENDING", "static", "policy.allow_static", required=True)
            task = dict(environment["task"])
            if task.get("model", bundle) != bundle:
                raise InputError("conflict", "task.model")
            task["model"] = bundle
            catalogs = dict(environment["catalogs"])
            if "window" in policy:
                conditions = dict(task.get("conditions", {}))
                conditions["simulation"] = dict(conditions.get("simulation", {}), mode=policy["window"])
                task["conditions"] = conditions
            if "evidence" in policy:
                catalogs["performance"] = dict(catalogs["performance"], mode=policy["evidence"])
            prepared = self.prepare(task, environment["hardware"], catalogs)
            base = self.compile(prepared, candidate)
            if isinstance(base, Failure):
                return base
            gap = precision_gap(prepared, base)
            if gap and gap.status == "REJECTED":
                return replace(gap, work=base.work)
            schedule = policy.get("schedule")
            if schedule is None:
                schedule = SchedulePlanner(prepared.machine).initial(base)
            if isinstance(schedule, Failure):
                return schedule
            if not isinstance(schedule, Schedule):
                raise InputError("schedule", "policy.schedule")
            plan = PlanCompiler(prepared, registry=self.registry).bind(base, schedule)
            if isinstance(plan, Failure):
                return plan
            evaluation = CandidateRunner(prepared, plan).evaluate(plan)
            return Prediction(bundle.fingerprint, prepared, plan, evaluation)
        except InputError as exc:
            return exc.failure
        except (KeyError, IndexError, ValueError, TypeError, AttributeError, StopIteration) as exc:
            return Failure("INVALID_INPUT", "configuration", "predict", actual=str(exc))


def predict(raw, *, bundle=None, schedule=None, allow_static=False, without_services=False):
    model = CostModel()
    try:
        reject_timings(raw)
        if raw.get("schema", "Predict.v1") != "Predict.v1":
            raise InputError("version", "schema")
        options = {k: raw[k] for k in ("window", "evidence") if k in raw}
        if "task" not in raw:
            from .hardware.performance import theoretical_environment
            from .model.workload import packed_task

            raw = {k: v for k, v in raw.items() if k not in ("schema", "window")}
            structure = bundle.graph.metadata.get("structure") if bundle is not None else None
            declaration = bundle.structure["model"] if bundle is not None else None
            task, training = packed_task(raw, structure=structure, declaration=declaration)
            task["hardware"] = raw["hardware"]
            task["conditions"] = dict(simulation={"mode": "drain"}, runtime={"compact": True},
                                      reference_precision="BF16")
            task["constraints"] = dict(reserve_bytes=int(raw["hardware"].get("reserve_gib", 4) * 2**30))
            raw = dict(theoretical_environment(raw, training), task=task, training=training)
            if bundle is not None and declaration != task.pop("model"):
                raise InputError("conflict", "bundle.structure")
        extra = set(raw) - {"schema", "task", "hardware", "catalogs", "training", "window", "evidence",
                            "expected", "formal", "source"}
        if extra:
            raise InputError("unknown", "request", sorted(extra))
        task = dict(raw["task"])
        if bundle is None:
            if "model" not in task:
                raise InputError("missing", "bundle")
            bundle = model.extract(split_model(task), loss=task.get("loss", "cross_entropy"),
                                   tensors=task.pop("tensors", ()))
        elif "model" in task:
            raise InputError("conflict", "task.model")
        catalogs = dict(raw["catalogs"])
        if without_services:
            catalogs.pop("performance", None)
            task["conditions"] = dict(task.get("conditions", {}))
            task["conditions"].pop("calibration", None)
        environment = dict(task=task, hardware=raw["hardware"], catalogs=catalogs)
        policy = dict(allow_static=allow_static, schedule=schedule, **options)
        return model.predict(bundle, raw.get("training", {}), environment, policy)
    except InputError as exc:
        return exc.failure
    except (TypeError, ValueError, LookupError, AttributeError) as exc:
        return Failure("INVALID_INPUT", "schema", "request", actual=str(exc))
