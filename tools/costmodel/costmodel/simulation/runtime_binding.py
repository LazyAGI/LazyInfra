"""Signal-scoped dynamic shapes, physical cache visibility and launch services."""
from collections import OrderedDict, defaultdict
from dataclasses import replace

from ..common.contracts import Failure, Incompatible, InputError, FrozenRecord, count
from ..common.encoding import contiguous_strides
from ..model.workload import RandomKey
from ..planning.mesh import Mesh
from .run_record import StopRun, WaitAnalyzer


class ShapeEnv:
    def __init__(self, tracker):
        self.tracker = tracker
        self.values = {}

    def bind(self, instance, scalarRef, value, signal):
        if signal not in self.tracker.published or getattr(signal, "execution", instance) != instance:
            raise StopRun(Failure("PENDING", "unpublished", str(instance), actual=scalarRef,
                                  required=signal))
        key = instance, scalarRef
        count(value, "count")
        if self.values.setdefault(key, value) != value:
            raise StopRun(Failure("INVALID_INPUT", "rebinding", str(instance), actual=value,
                                  required=self.values[key]))
        return value


class LineCache:
    """Partitions hold (allocation with generation, data version, line) in LRU order."""
    def __init__(self, initial=None):
        self.partitions = defaultdict(OrderedDict)
        for partition, lines in (initial or {}).items():
            self.partitions[partition].update((line, None) for line in lines)

    def ordered(self, partition):
        return tuple(self.partitions[partition])

    def invalidate(self, allocations, partition=None):
        domains = self.partitions if partition is None else (partition,)
        for name in domains:
            lines = self.partitions[name]
            for key in tuple(lines):
                if key[0] in allocations:
                    del lines[key]

    def complete(self, partition, accesses, capacity):
        lines = self.partitions[partition]
        for action, key in accesses:
            if action == "write":
                for stale in tuple(lines):
                    if stale[0] == key[0] and stale[2] == key[2]:
                        del lines[stale]
            lines[key] = None
            lines.move_to_end(key)
            while len(lines) > count(capacity, "cache capacity"):
                lines.popitem(last=False)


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
    if "totals" not in stage:
        return model.lookup(stage, state)
    if id(stage) not in primitives:
        primitives[id(stage)] = model.lookup(stage, state)
    return primitives[id(stage)]


class RuntimeBinder:
    def __init__(self, performance=None, *, catalog=None):
        self.performance = performance
        self.primitives = {}
        self.catalog = catalog

    def grouping(self, training, visible=None):
        if training.get("waves"):
            return Mesh.build(dict(training) if visible is None else dict(training, visible=visible))

    def resolve(self, template, bindings, *, instance, condition=None, options=None, mesh=None):
        options = options or {}
        expr = template.cost.expression or template.attrs.get("expr")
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
            branch = WaitAnalyzer.transition(options["initial"], options["transitions"], instance)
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
                if "key" in declaration:
                    stages = declaration.get("stages", (declaration,))
            else:
                stages = self.catalog.get(implementation, ())
        payload = cost.payload if cost else options.get("payload", 0)
        if "payload_expr" in options:
            payload = options["payload_expr"].evaluate(bindings)
        buffer = cost.buffer if cost else options.get("buffer", 0)
        actual = []
        for stage in stages:
            key = stage["key"]
            if key.get("kind") == "transfer" and ("wire" in options or "payload_expr" in options or cost):
                key = dict(key, size=options.get("wire", payload))
            elif cost:
                key = _dynamic_key(key, cost)
            actual.append(stage if key is stage["key"] else dict(stage, key=key))
        slot = mesh.slot(template.id.rank, template.wave) if mesh and template.wave is not None else None
        return BoundInstruction(instance, template.reads, template.writes, actual, branch,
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


class MessageMatcher:
    """Post receives independently of submission. Arrival and unpack can differ."""
    def __init__(self, plan):
        self.plan = plan
        self.posted = {m: k for prog in plan.ranks.values() for m, k in prog.receives.items()}
        self.sent = {}
        self.received = set()

    def match(self, endpoints, payload=None, wire=None):
        key, send, receive = endpoints
        channel = self.plan.channels[key]
        if (key in self.sent or self.posted.get(key) != receive or
                send != channel.send or receive != channel.receive):
            raise StopRun(Failure("REJECTED", "match", str(key), actual=endpoints))
        msg = self.plan.messages[key]
        if payload is not None:
            msg = replace(msg, payload=count(payload), wire=count(payload if wire is None else wire))
        self.sent[key] = msg
        return msg

    def arrive(self, key):
        if key in self.received or key not in self.sent:
            raise StopRun(Failure("REJECTED", "arrival", str(key)))
        self.received.add(key)
        return self.sent[key]
