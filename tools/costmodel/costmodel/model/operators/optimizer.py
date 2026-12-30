"""Logical updates over unique gradient owners. No placement, timing or numeric state."""
from collections.abc import Mapping
from fractions import Fraction
from math import prod

from ...common.contracts import Incompatible, InputError, count, validate
from ...common.encoding import byte_size
from ..graph import MathWork, PortKey, ReplayRule, predecessors
from .common import gemm


def consistency(update, options):
    path = f"update[{update.attempt}]"
    overflow = update.overflow
    allow_skip = options.get("allow_skip", False)
    validate(type(allow_skip) is bool, "overflow", "optimizer.allow_skip", allow_skip)
    if overflow and not allow_skip:
        raise InputError("overflow", path, True, False, {"tokens": update.tokens})
    for rank, decisions in enumerate(options.get("decisions", ())):
        if (update.attempt >= len(decisions) or decisions[update.attempt] is not overflow):
            raise InputError("overflow", path, (rank, decisions), overflow, {"tokens": update.tokens})
    return overflow


def reduction(denominator, averaging):
    if denominator <= 0:
        raise InputError("zero_denominator", "update", denominator, "> 0")
    if not count(averaging):
        raise InputError("average_group", "optimizer", averaging, "positive")
    return Fraction(averaging), 1 / Fraction(denominator)


def norm_work(size):
    return MathWork(counts={"square": size, "add": predecessors(size), "finite": size})


def muon_products(a, b):
    """Logical operation, precision selector and GEMM dimensions for each iteration."""
    return (("Gram", "gram", (a, b, a)), ("GramSquare", "gram_square", (a, a, a)),
            ("LeftMultiply", "left", (a, a, b)))


class UpdateBuilder:
    __snapshot_module__ = "costmodel.update"

    @staticmethod
    def elementwise(opts):
        """Per-parameter protocol: state fields, initialization, update, arithmetic."""
        kind = opts.get("type",opts.get("kind"))
        if kind == "SGD" and not opts.get("weight_decay"):
            if opts.get("momentum"):
                return ("momentum",), "initialize_momentum", "momentum_sgd", 4
            return (), None, "sgd", 2
        raise Incompatible("missing_implementation", "optimizer", kind, pending=True)

    def __init__(self, optimizer):
        self.options = optimizer if isinstance(optimizer, Mapping) else {"kind": optimizer}
        self.groups, self.states, self.ready = {}, {}, {}

    def initialize(self, builder, ref, version):
        opts = self.options
        group = self.groups[ref.name] = dict(opts, **opts.get("groups", {}).get(ref.group, {}))
        fields = {"weight": ref.dtype}
        if not ref.frozen:
            fields.update(dict.fromkeys(("gradient", "master", "first", "second"), "FP32"))
        fields.update(group.get("state", {}))
        layouts = group.get("layouts", {})
        self.states[ref.name] = {role: (dtype, layouts.get(role, "logical"))
                                 for role, dtype in fields.items() if dtype is not None}
        first = builder.metadata["attempt"] == 0
        self.ready[ref.name] = builder.effect(
            "Initialize" if first else "PreviousState", {}, ref.name, version,
            {"objects": self.states[ref.name], "cold_start_only": first}, module="initialization",
            phase="initialize" if first else "source", control=True, state_access="initialize")
        return self.ready[ref.name]

    @staticmethod
    def _matrix(builder, name, ref, opts, predecessor, version):
        if len(ref.shape) < 2:
            raise InputError("matrix_boundary", name, ref.shape)
        height, width = ref.shape[-2:]
        a, b = sorted((height, width))
        matrices = prod(ref.shape[:-2])
        iterations = opts.get("iterations")
        coefficients = opts.get("coefficients")
        columns = count(opts.get("columns", 1))
        if (type(iterations) is not int or iterations <= 0 or not 0 < columns <= b
                or not isinstance(coefficients, (list, tuple)) or len(coefficients) != iterations):
            raise InputError("matrix_iterations", name, (iterations, coefficients, columns))
        for row in coefficients:
            validate(isinstance(row, (list, tuple)) and len(row) == 3
                     and all(type(v) in (int, float, Fraction) for v in row), "matrix_iterations", name, row)
        context = {"a": a, "b": b, "matrices": matrices, "transpose": height > width, "columns": columns}
        products = muon_products(a, b)
        token = predecessor
        for iteration, coeff in enumerate(coefficients):
            attrs = dict(context, iteration=iteration, coefficients=coeff)
            for op, _, shape in products:
                work = gemm(*shape, matrices=matrices, expression="2*m*k*n*matrices")
                token = builder.effect(op, {"previous": token}, name, version, attrs, work,
                                       split_columns=op != "GramSquare")
                if op == "Gram" and columns > 1:
                    token = builder.effect("GramSum", {"partial": token}, name, version, attrs,
                                           MathWork(counts={"elements": a*a*matrices}),
                                           tp_reduce_bytes=a*a*matrices*4)
            token = builder.effect("MatrixCoefficients", {"previous": token}, name, version, attrs,
                                   MathWork(counts={"mix": a*b*matrices}))
        return token

    def build(self, builder, update):
        version = builder.metadata["version"]
        opts = self.options
        overflow = consistency(update, opts)
        average, scale = reduction(update.denominator, opts.get("average", 1))
        owners = {name: v for name, v in builder.weights.items() if not v.spec.parameter.frozen}
        for name, value in owners.items():
            if value.value_id not in builder.gradients:
                builder.pending("missing_gradient", name, version)
        if builder.gaps:
            return
        for name, value in builder.weights.items():
            if name not in self.ready:
                self.initialize(builder, value.spec.parameter, version)
        new_version = version + int(not overflow)
        builder.metadata.update(states=self.states, published=new_version, skipped=overflow, successes=int(not overflow))
        builder.phase = "update"
        aggregated = {}
        for i, (name, value) in enumerate(owners.items()):
            grad = builder.gradients[value.value_id]
            attrs = {"name": name, "restore": average, "normalize": scale,
                     "multiplier": average * scale, "weighted": True}
            normalized = builder.append(
                "Aggregate", {"gradient": grad, "ready": self.ready[name]}, attrs,
                {"gradient": grad.spec}, work=MathWork(counts={"normalize": prod(value.spec.shape)}),
                replay=ReplayRule(False, (), ("gradient",)),
                module="update", traits=dict(control=True, reduction=True, aggregate=True))["gradient"]
            aggregated[PortKey("gradient", i)] = normalized
            builder.metadata.setdefault("aggregation", {})[name] = normalized.value_id.node
        size = sum(prod(value.spec.shape) for value in owners.values())
        norm = builder.effect("NormOverflow", aggregated, "global", version,
                              {"owners": tuple(owners), "overflow": overflow, "unique": size},
                              norm_work(size), norm_owners=True,
                              reduce_bytes=byte_size((), "FP32") + byte_size((), "bool"))
        if overflow:
            mark = builder.effect("Skip", {"decision": norm}, "global", version, {"all_ranks": True},
                                  control=True, skip=True)
            mark = builder.effect("LossScale", {"decision": mark}, "loss_scale", version,
                                  {"rule": opts.get("loss_scale", "hold")}, control=True)
            builder.effect("Publish", {"mark": mark}, "weights", version,
                           {"all_ranks": True, "skipped": True}, control=True, publish=True, reduce_bytes=1)
            return

        clipped = size if opts.get("clip") is not None else 0
        clip = builder.effect("Clip", {"norm": norm}, "clip", version,
                              {"threshold": opts.get("clip")}, MathWork(counts={"clip": clipped}),
                              control=True)
        ready = {}
        for i, (name, value) in enumerate(owners.items()):
            key = PortKey("gradient", i)
            inputs = {"weight": value, "gradient": aggregated[key], "clip": clip, "state": self.ready[name]}
            group = self.groups[name]
            algorithm = group.get("kind", "elementwise")
            ref = value.spec.parameter
            if algorithm == "muon":
                matrix = len(ref.shape) >= 2 and ref.category not in ("engram", "embedding", "output", "normalization")
                algorithm = "muon_matrix" if matrix else "elementwise"
            if algorithm == "matrix":
                inputs["matrix"] = self._matrix(builder, name, ref, group, clip, version)
                op = "MatrixUpdate"
            elif algorithm == "muon_matrix":
                op = "MatrixUpdate"
                group = dict(group, shape=ref.shape, iterations=count(group["iterations"]))
            elif algorithm == "elementwise":
                op = "Elementwise"
            else:
                raise InputError("optimizer", name, algorithm)
            state = tuple(role for role in self.states[name] if role != "gradient")
            elements = prod(ref.shape)
            updated = builder.effect(op, inputs, name, new_version,
                                     {"read": tuple(self.states[name]), "write": state, "group": group},
                                     MathWork(counts={role: elements for role in state}),
                                     state_access="update")
            if "master" in state and self.states[name]["master"][0] != value.spec.dtype:
                updated = builder.effect("Refresh", {"master": updated}, name, new_version,
                                         {"dtype": value.spec.dtype},
                                         MathWork(counts={"cast": elements}),
                                         control=True, state_access="refresh")
            sync = builder.effect("Synchronize", {"written": updated}, name, new_version,
                                  control=True, synchronize=True)
            ready[PortKey("ready", i)] = builder.effect("Invalidate", {"written": sync}, name, new_version,
                                                       control=True, invalidate=True)
        builder.effect("Publish", ready or {"decision": clip}, "weights", new_version,
                       {"all_ranks": True, "skipped": False}, control=True, publish=True, reduce_bytes=1)
