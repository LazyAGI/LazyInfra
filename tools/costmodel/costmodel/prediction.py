"""One configuration uses the same planning session as the outer search."""
from time import monotonic
from .common.contracts import Failure, FrozenRecord, validate
from .common.deadline import bounded
from .evaluation.replay import CandidateRunner, CostModel as ReplayModel
from .model.model import ModelBundle
from .task.prepare import split_model


class Prediction(FrozenRecord):
    structure: str
    prepared: object
    plan: object
    evaluation: object
    schema: str = "Prediction.v1"
    coverage: object = None
    proposals: tuple = ()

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
    @bounded
    def predict_modalities(self, raw):
        """Bind a weighted two-branch decoder to a complete packed update."""
        from .planning.modality import plan_modalities

        start = monotonic()
        graph = self.trace(raw["model"])
        if isinstance(graph, Failure):
            return graph
        validate(raw["model"].get("schema") == "ModalityDecoder.v1", "schema", "model")
        traced = monotonic()
        plan = plan_modalities(graph, raw["training"], raw["hardware"], raw["batches"])
        planned = monotonic()
        result = plan.execute()
        evaluated = monotonic()
        tokens = sum(row.get("effective_tokens", row["tokens"]) for batch in raw["batches"] for row in batch)
        elapsed = result["step_ns"]
        cache = plan.cache_info()
        available = plan.device["memory_gb"]*10**9 - plan.device["reserve_gib"]*2**30
        report = dict(status="OOM" if max(result["peaks"]) > available else "ESTIMATED",
                      structure=graph.fingerprint, step_ns=elapsed, tokens=tokens, ranks=plan.world,
                      tgs=tokens*1e9/(elapsed*plan.world), peaks=result["peaks"], starts=result["starts"],
                      finishes=result["finishes"], profiles=len(plan.profiles.items),
                      cache=dict(hits=cache.hits, misses=cache.misses),
                      consumed={k:str(v) for k,v in result["consumed"].items()},
                      stages_seconds=dict(trace=traced-start, plan=planned-traced, native=evaluated-planned))
        report["stages_seconds"]["summary"] = monotonic()-evaluated
        return report

    @bounded
    def optimize(self, prepared, constraints=None, budget=None):
        from .search.search import SearchSession

        registry = self._registry(prepared)
        if isinstance(registry, Failure):
            return registry

        def run():
            session = SearchSession(prepared, constraints, budget, registry=registry)
            return CandidateRunner(prepared).reference.check() or session.run()

        return self._checked("search", run, reason="configuration", work=prepared.work)

    @bounded
    def predict(self, bundle, candidate, environment, policy, *, repeat_start=None):
        """Bind a structural template and execute exactly one training configuration."""
        def run(bundle, candidate, environment, policy):
            if isinstance(bundle, Failure):
                return bundle
            validate(isinstance(bundle, ModelBundle), "model_bundle", "bundle")
            validate(set(policy) <= {"allow_static", "schedule", "window", "evidence", "budget"},
                     "unknown", "policy", tuple(policy))
            if bundle.coverage["mode"] == "static" and policy.get("allow_static") is not True:
                return Failure("PENDING", "static", "policy.allow_static", required=True)
            task = dict(environment["task"])
            validate(task.setdefault("model", bundle) == bundle, "conflict", "task.model")
            catalogs = dict(environment["catalogs"])
            if "window" in policy:
                conditions = task.get("conditions", {})
                simulation = dict(conditions.get("simulation", {}), mode=policy["window"])
                task["conditions"] = dict(conditions, simulation=simulation)
            if "evidence" in policy:
                catalogs["performance"] = dict(catalogs["performance"], mode=policy["evidence"])
            prepared = self.prepare(task, environment["hardware"], catalogs)
            if isinstance(prepared, Failure):
                return prepared
            if repeat_start is not None:
                from .evaluation.repeated import drain
                return drain(bundle, prepared, candidate, self.registry, repeat_start)
            options = {"training": candidate}
            if policy.get("schedule") is not None:
                options["schedule"] = policy["schedule"]
            result = self.optimize(prepared, options, policy.get("budget"))
            if isinstance(result, Failure):
                return result
            winner = result.best_key
            if winner is None:
                # Keep OOM or missing evidence when a run reached a physical diagnostic.
                failures = [f for kind, _, f in result.history if kind == "failure"]
                for key in result.coverage["proposals"]:
                    blocked = next((r.failure for r in result.evaluations[key].records
                                    if r.failure and r.failure.reason == "deadlock"), None)
                    if not blocked:
                        winner = key
                        break
                    failures.append(blocked)
                else:
                    if failures and not result.coverage["solves"] and not result.coverage["truncated"]:
                        return failures[0]
                    return Failure("INCOMPLETE", "no_feasible_plan", "schedule", work=prepared.work,
                                   actual=result.coverage, causes=failures)
            return Prediction(bundle.fingerprint, prepared, result.plans[winner], result.evaluations[winner],
                              coverage=result.coverage, proposals=result.coverage["proposals"])

        return self._checked("predict", run, bundle, candidate, environment, policy, reason="configuration")


def counted_environment(raw, bundle=None):
    """Expand counted input to the same prepare() arguments as a native task."""
    from .hardware.performance import theoretical_environment
    from .model.workload import packed_task

    task, training = packed_task(raw, bundle=bundle)
    hw = task["hardware"] = dict(raw["hardware"])
    if "device" in hw:
        hw.setdefault("service", {})
    reserve = hw.get("device", {}).get("reserve_bytes", int(hw.get("reserve_gib", 4) * 2**30))
    env = theoretical_environment(raw, training)
    pools = {(r, "device"): dict(pools={"default": dict(ideal=True)}) for r, _ in enumerate(env["hardware"]["devices"])}
    task.update(conditions=dict(simulation={"mode": "drain"}, runtime={"compact": True},
                                pools=pools, reference_precision=task["precision"]), constraints=dict(reserve_bytes=reserve))
    if bundle is not None:
        task["model"] = bundle
    return dict(env, task=task, training=training)


@bounded
def predict(raw, *, bundle=None, schedule=None, allow_static=False, without_services=False):
    started = monotonic()
    model = CostModel()

    def request(raw, bundle):
        validate(raw.get("schema", "Predict.v1") == "Predict.v1", "version", "schema")
        if isinstance(bundle, Failure):
            return bundle
        policy = {k: raw[k] for k in ("window", "evidence", "budget") if k in raw}
        policy.update(allow_static=allow_static, schedule=schedule)
        repeat_start = None
        if "task" not in raw:
            from .evaluation.repeated import supported
            if supported(raw, schedule, without_services):
                repeat_start = started
            raw = counted_environment({k: v for k, v in raw.items() if k not in ("schema", "window", "budget")}, bundle)
        extra = set(raw) - {"schema", "task", "hardware", "catalogs", "training", "window", "evidence", "budget",
                            "expected", "formal", "source"}
        validate(not extra, "unknown", "request", sorted(extra))
        task = dict(raw["task"])
        if bundle is None:
            validate("model" in task, "missing", "bundle")
            bundle = model.load(split_model(task), loss=task.get("loss"), tensors=task.pop("tensors", ()))
        else:
            validate(task.pop("model", bundle) is bundle, "conflict", "task.model")
        catalogs = dict(raw["catalogs"])
        if without_services:
            catalogs.pop("performance", None)
            task["conditions"] = dict(task.get("conditions", {}))
            task["conditions"].pop("calibration", None)
        environment = dict(task=task, hardware=raw["hardware"], catalogs=catalogs)
        return model.predict(bundle, raw.get("training", {}), environment, policy, repeat_start=repeat_start)

    return model._checked("request", request, raw, bundle)
