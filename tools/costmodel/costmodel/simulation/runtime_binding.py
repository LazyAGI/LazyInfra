"""Late-bound shapes and service lookup for the native run."""
from dataclasses import replace

from ..common.contracts import Failure, FrozenMap, Incompatible, InputError, FrozenRecord
from ..common.encoding import contiguous_strides
from ..model.workload import RandomKey
from ..planning.mesh import Mesh
from .run_record import StopRun


class BoundInstruction(FrozenRecord):
    instance: object
    reads: object
    writes: object
    stages: tuple
    branch: object
    retained: tuple
    counts: object
    cost: object
    payload: int
    buffer: int
    random: object
    route: object
    suppressed: tuple
    samples: tuple
    cp_members: tuple


def _dynamic_key(key, bound):
    key = dict(key)
    dims = bound.emitted.dims
    if "rows" in dims:
        key["grouped"] = dims["rows"]
        rows = sum(dims["rows"])
    else:
        rows = dims.get("m")
    if rows is not None:
        if "rows" in key:
            key["rows"] = rows
        if key.get("shape"):
            shapes = list(key["shape"])
            for index in key.pop("row_axes", (0, -1)):
                shapes[index] = (rows, *shapes[index][1:])
            key["shape"] = tuple(shapes)
            # Rebinding only the leading extent does not change any C stride.
            # Explicit strides also carry aliases and non-contiguous operands.
            if key.get("layout") == "C" and "strides" not in key:
                key["strides"] = tuple(map(contiguous_strides, shapes))
    return key


def lookup_service(model, primitives, stage, state):
    """Only fixed-work primitives are independent of the launch state."""
    if "totals" not in stage or not isinstance(stage, FrozenMap):
        return model.lookup(stage, state)
    if id(stage) not in primitives:
        # Keep the bound stage alive while its identity is used as the cache key.
        primitives[id(stage)] = stage, model.lookup(stage, state)
    return primitives[id(stage)][1]


def _transition(initial, transitions, key):
    chain = []
    state = initial
    while state in transitions:
        if state in chain:
            raise StopRun(Failure("REJECTED", "control_no_progress", str(key),
                                  actual=state, causes=(*chain, state)))
        chain.append(state)
        state = transitions[state]
    return state


class RuntimeBinder:
    # The executor resolves both maps directly from the bound plan.
    _profile_ports = (None, FrozenMap({}), FrozenMap({}))

    def __init__(self, performance=None, *, catalog=None):
        self.performance = performance
        self.primitives = {}
        self.catalog = catalog

    def grouping(self, training, visible=None):
        if training.get("waves"):
            return Mesh.build(dict(training) if visible is None else dict(training, visible=visible))

    def resolve(self, template, bindings, *, instance, condition=None, options=None, mesh=None, profile=False):
        options = options or {}
        expr = template.expression
        retained = ()
        try:
            cost = expr.evaluate(bindings) if expr else None
        except (Incompatible, InputError) as exc:
            raise StopRun(replace(exc.failure, location=str(instance), causes=(instance,)))
        branch = cost.branch if expr else None
        if condition and condition.selector == "union":
            branch = "skip" if template.attrs.get("skipped") else "execute"
        if "union" in options:
            branch = "execute" if options["union"] or not options.get("allow_skip") else "skip"
        if condition and condition.selector == "wave":
            branch = template.attrs.get("migration")
        if condition and condition.selector == "shape" and condition.alternatives and not expr:
            size = sum(bindings[s] for s in condition.symbols)
            choices = [b for b in condition.alternatives if b["min"] <= size <= b["max"]]
            if len(choices) != 1:
                raise StopRun(Failure("REJECTED", "range", str(instance), actual=size,
                                      required=condition.alternatives, causes=(instance,)))
            branch, retained = choices[0]["id"], choices[0].get("retain", ())
        if "transitions" in options:
            branch = _transition(options["initial"], options["transitions"], instance)
        random = template.attrs.get("random_key")
        if template.attrs.get("traits", {}).get("rng_stream"):
            random = instance.sequence, instance.cycle, instance.attempt, random
        if "draw" in options:
            random = RandomKey(instance.sequence, instance.attempt, **options["draw"])
        stages = template.stages or options.get("services", ())
        if expr and not stages and self.catalog:
            implementation = template.attrs.get("implementation")
            if hasattr(self.catalog, "rules"):
                declaration = self.catalog.rules.get(implementation, {})
                stages = declaration.get("stages", (declaration,) if "key" in declaration else ())
            else:
                stages = self.catalog.get(implementation, ())
        payload = cost.payload if cost else options.get("payload", 0)
        if "payload_expr" in options:
            payload = options["payload_expr"].evaluate(bindings)
        buffer = cost.buffer if cost else options.get("buffer", 0)
        actual = []
        for stage in stages:
            key = stage["key"]
            if "message" in template.attrs and "wire" in options:
                wire = options["wire"]
                if "totals" in stage:
                    # A cut-through hop may cross one charged resource more than once.
                    if hop := stage.get("hop"):
                        if not key["size"] and wire:
                            raise Incompatible("empty_route", str(instance), wire, pending=True)
                        totals = {r: n // (key["size"] or 1) * wire for r, n in hop.resources.items()}
                        stage = dict(stage, hop=replace(hop, resources=totals, buffer=wire if hop.buffer else 0))
                    else:
                        totals = dict.fromkeys(stage["totals"], wire)
                    stage = dict(stage, totals=totals)
                key = dict(key, size=wire)
            elif key.get("kind") == "transfer" and ("wire" in options or "payload_expr" in options or cost):
                key = dict(key, size=options.get("wire", payload))
            elif cost:
                key = _dynamic_key(key, cost)
            actual.append(stage if key is stage["key"] else dict(stage, key=key))
        slot = mesh.slot(template.id.rank, template.wave) if mesh and template.wave is not None else None
        ports = self._profile_ports if profile else (instance, template.reads, template.writes)
        return BoundInstruction(*ports, actual, branch,
                                retained, bindings, cost, payload, buffer, random,
                                template.attrs.get("route_key"), template.attrs.get("suppress", ()),
                                slot.samples if slot else (), slot.members if slot else ())

    def lookup(self, stage, state, instance):
        if not self.performance:
            raise StopRun(Failure("PENDING", "no_performance", str(instance),
                                  required=stage["key"], causes=(instance,)))
        profile = lookup_service(self.performance, self.primitives, stage, state)
        if profile.failure:
            reason = profile.failure.reason
            if "timing_only" in (profile.disabled or {}).values():
                reason = "timing_only"
            raise StopRun(replace(profile.failure, reason=reason, location=str(instance),
                                  required=profile.key, causes=(instance, *profile.failure.causes)))
        return profile
