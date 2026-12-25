"""Logical updates over unique gradient owners. No placement, timing or numeric state."""
from collections.abc import Mapping
from fractions import Fraction
from math import prod

from ...common.contracts import InputError, count
from ...common.encoding import byte_size
from ..graph import MathWork, PortKey, ReplayRule
from .common import gemm


def consistency(update, options):
    path = f"update[{update.attempt}]"
    overflow = update.overflow
    if overflow and not options.get("allow_skip", False):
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
    return MathWork(counts={"square": size, "add": max(0, size-1), "finite": size})


def _state(ref, opts):
    fields = {"weight": ref.dtype}
    if not ref.frozen:
        fields.update({"gradient": "FP32", "master": "FP32", "first": "FP32", "second": "FP32"})
    fields.update(opts.get("state", {}))
    return {role: (dtype, opts.get("layouts", {}).get(role, "logical")) for role, dtype in fields.items()
            if dtype is not None}


class UpdateBuilder:
    __snapshot_module__ = "costmodel.update"

    @staticmethod
    def initialize(builder, ref, version, optimizer):
        opts = optimizer if isinstance(optimizer, Mapping) else {"kind": optimizer}
        group = dict(opts, **opts.get("groups", {}).get(ref.group, {}))
        state = _state(ref, group)
        first = builder.metadata.get("attempt", 0) == 0
        with builder.module("initialization"):
            return builder.effect("Initialize" if first else "PreviousState", {}, ref.name, version,
                                  {"objects": state, "cold_start_only": first},
                                  phase="initialize" if first else "source", control=True, state_access="initialize")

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
        if (not iterations or not columns or columns > b or not coefficients or
                len(coefficients) != iterations or any(len(row) != 3 for row in coefficients)):
            raise InputError("matrix_iterations", name, (iterations, coefficients, columns))
        context = {"a": a, "b": b, "matrices": matrices, "transpose": height > width, "columns": columns}
        token = predecessor
        for iteration, coeff in enumerate(coefficients):
            attrs = dict(context, iteration=iteration, coefficients=coeff)
            for op, shape, sliced in (("Gram", (a, b, a), True), ("GramSquare", (a, a, a), False),
                                      ("LeftMultiply", (a, a, b), True)):
                work = gemm(*shape, matrices=matrices, expression="2*m*k*n*matrices")
                token = builder.effect(op, {"previous": token}, name, version, attrs, work,
                                       split_columns=sliced)
                if op == "Gram" and columns > 1:
                    token = builder.effect("GramSum", {"partial": token}, name, version, attrs,
                                           MathWork(counts={"elements": a*a*matrices}),
                                           tp_reduce_bytes=a*a*matrices*4)
            token = builder.effect("MatrixCoefficients", {"previous": token}, name, version, attrs,
                                   MathWork(counts={"mix": a*b*matrices}))
        return token

    def build(self, builder, update, optimizer, version=0):
        opts = optimizer if isinstance(optimizer, Mapping) else {"kind": optimizer}
        overflow = consistency(update, opts)
        average, scale = reduction(update.denominator, opts.get("average", 1))
        parameters = builder.store.parameters
        states = {}
        owners = {}
        if builder.gaps:
            return
        for name, ref in parameters.items():
            group = dict(opts, **opts.get("groups", {}).get(ref.group, {}))
            states[name] = _state(ref, group)
            if ref.frozen:
                continue
            value = builder.store.versions.get((name, version))
            if value is None or value.value_id not in builder.gradients:
                builder.pending("missing_gradient", name, version)
                continue
            owners[name] = value, builder.gradients[value.value_id], group
        if builder.gaps:
            return

        new_version = version + int(not overflow)
        builder.metadata.update({"states": states, "version": version, "published": new_version,
                                 "skipped": overflow, "successes": int(not overflow)})
        initial = {name: builder.store.ready.get(name) or self.initialize(builder, ref, version, opts)
                   for name, ref in parameters.items()}
        builder.phase = "update"
        aggregated = {}
        with builder.module("update"):
            for i, (name, (value, grad, group)) in enumerate(owners.items()):
                attrs = {"name": name, "restore": average, "normalize": scale,
                         "multiplier": average * scale, "weighted": True}
                normalized = builder.append(
                    "Aggregate", {"gradient": grad, "ready": initial[name]}, attrs,
                    {"gradient": grad.spec}, work=MathWork(counts={"normalize": prod(value.spec.shape)}),
                    replay=ReplayRule(False, (), ("gradient",)),
                    traits=dict(control=True, reduction=True, aggregate=True))["gradient"]
                aggregated[PortKey("gradient", i)] = normalized
                builder.metadata.setdefault("aggregation", {})[name] = normalized.value_id.node
            size = sum(prod(parameters[name].shape) for name in owners)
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
            for i, (name, (value, grad, group)) in enumerate(owners.items()):
                key = PortKey("gradient", i)
                inputs = {"weight": value, "gradient": aggregated[key], "clip": clip, "state": initial[name]}
                algorithm = group.get("kind", "elementwise")
                ref = parameters[name]
                if algorithm == "muon":
                    matrix = len(ref.shape) >= 2 and ref.category not in ("engram", "embedding", "output")
                    algorithm = "muon_matrix" if matrix else "elementwise"
                if algorithm == "matrix":
                    inputs["matrix"] = self._matrix(builder, name, parameters[name], group, clip, version)
                    op = "MatrixUpdate"
                elif algorithm == "muon_matrix":
                    op = "MatrixUpdate"
                    group = dict(group, shape=ref.shape, iterations=count(group["iterations"]))
                elif algorithm == "elementwise":
                    op = "Elementwise"
                else:
                    raise InputError("optimizer", name, algorithm)
                state = tuple(role for role in states[name] if role != "gradient")
                updated = builder.effect(op, inputs, name, new_version,
                                         {"read": tuple(states[name]), "write": state, "group": group},
                                         MathWork(counts={role: prod(value.spec.shape) for role in state}),
                                         state_access="update")
                if "master" in state and states[name]["master"][0] != value.spec.dtype:
                    updated = builder.effect("Refresh", {"master": updated}, name, new_version,
                                             {"dtype": value.spec.dtype},
                                             MathWork(counts={"cast": prod(value.spec.shape)}),
                                             control=True, state_access="refresh")
                sync = builder.effect("Synchronize", {"written": updated}, name, new_version,
                                      control=True, synchronize=True)
                ready[PortKey("ready", i)] = builder.effect("Invalidate", {"written": sync}, name, new_version,
                                                           control=True, invalidate=True)
            builder.effect("Publish", ready or {"decision": clip}, "weights", new_version,
                           {"all_ranks": True, "skipped": False}, control=True, publish=True, reduce_bytes=1)
