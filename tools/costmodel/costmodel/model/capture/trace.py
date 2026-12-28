"""Torch-free replay of fingerprinted, stateless AOT fragments in Model IR."""
from collections import defaultdict
from math import prod

from ...common.contracts import validate
from ...common.encoding import byte_size, contiguous_strides
from ..builder import GraphBuilder
from ..graph import Contribution, ParameterRef, PortKey, TensorSpec
from ..ir import check_fields, shape, signature
from ..model import ModelBundle
from .emit import aten, project


def _record(b, ref, base=None, offset=0, stride=None):
    spec, vid = ref.spec, ref.value_id
    tensors = b.metadata["tensors"]
    storage = vid
    if base is not None:
        b.aliases[vid] = base
        storage = tensors[base]["storage"]
        offset += tensors[base]["offset"]
    tensors[vid] = dict(storage=storage, shape=spec.shape, offset=offset,
                        stride=contiguous_strides(spec.shape) if stride is None else stride)
    if spec.parameter:
        tensors[vid]["storage_bytes"] = byte_size(spec.shape, spec.dtype)
    return ref


def _operation(b, row, values, routing):
    check_fields(row, "id call in shape args", "view route backward dtype")
    target = row["call"]
    validate(target.startswith("aten."), "trace_operator", target)
    b.phase = "backward" if row.get("backward") else "forward"
    args = {f"arg{i}": values[v] for i, v in enumerate(row["in"])}
    spec = TensorSpec(shape(row["shape"]), row.get("dtype", args["arg0"].spec.dtype), b.phase == "forward")
    attrs = dict(target=target, arguments=row["args"])
    view = row.get("view", {})
    count = view.get("count", 1)
    outputs = {f"out{i}": spec for i in range(count)}
    views = {}
    if view:
        check_fields(view, "stride", "offset count")
        for i, port in enumerate(outputs):
            offset = view.get("offset", 0)
            if i:
                offset += i*prod(spec.shape)
            views[port] = dict(strides=tuple(view["stride"]), offset=offset)
        attrs.update(views["out0"] if count == 1 else dict(views=views))
    annotation = routing["ports"][row["route"]] if "route" in row else None
    packet = aten(b, args, outputs, attrs, bool(view), routing, annotation, [prod(v.spec.shape) for v in args.values()])
    for i, port in enumerate(outputs):
        layout = views.get(port, {})
        key = (row["id"], i) if i else row["id"]
        values[key] = _record(b, packet[port], args["arg0"].value_id if view else None,
                              layout.get("offset", 0), layout.get("strides"))


def compile_trace(ir, registry):
    """Restore retained ATen operations and projection adjoints in their captured order."""
    trace, evidence = ir["trace"], ir["evidence"]
    structure = signature(ir)
    b = GraphBuilder(registry)
    b.metadata.update(tensors={}, buffers={}, mutations={}, shared_storage=())
    owners, values, products = {}, {}, {}
    groups = defaultdict(list)
    for layer, expert, name, x, dy, forward, dw, dx in trace.get("projections", ()):
        owners[f"arg{len(owners)}_1"] = name
        weight = _record(b, b.parameter(ParameterRef(name, **trace["weight"])))
        groups[layer].append(dict(owner=name, role="projection", expert=expert, forward=forward, dw=dw, dx=dx))
        for index, op in ((forward, "Linear"), (dw, "LinearDW"), (dx, "LinearDX")):
            validate(index not in products, "duplicate_node", name, index)
            products[index] = op, layer, weight, tuple(x) if isinstance(x, list) else x, dy, forward
    inputs = []
    for spec in structure["inputs"]:
        index = len(b.calls)
        inputs.append(f"arg{index}_1")
        values[index] = _record(b, b.source(inputs[-1], spec))
    routes = {}
    for entry in trace.get("routes", ()):
        route = dict(entry)
        layer = route.pop("layer")
        for key in ("index", "inverse"):
            route[key] = values[len(owners) + route[key]].value_id
        routes[layer] = route
    if groups:
        b.metadata["partitions"] = [dict(layer=i, rows=structure["inputs"][0].shape[0],
                                         projections=members, route=routes.get(i)) for i, members in groups.items()]
    rows = {row["id"]: row for row in ir["network"]}
    validate(len(rows) == len(ir["network"]) and not rows.keys() & products.keys(), "duplicate_node", "trace")
    for index in sorted(rows.keys() | products.keys()):
        validate(index == len(b.calls), "node_order", "trace", index, len(b.calls))
        if index in rows:
            _operation(b, rows[index], values, structure.get("routing", {}))
            continue
        op, layer, weight, x, dy, forward = products[index]
        b.phase = "forward" if op == "Linear" else "backward"
        origin = None if index == forward else values[forward].value_id.node
        other = weight if op == "LinearDX" else values[x]
        value = project(b, op, values[x], weight, weight.spec.parameter.name, True, layer, origin, values.get(dy), other)
        values[index] = _record(b, value)
        if op == "LinearDW":
            b.gradients[weight.value_id] = value
            b.contributions[weight.value_id].append(Contribution(origin, PortKey("w"), value))
    for arg, result in trace["gradients"]:
        b.gradients[values[len(owners) + arg].value_id] = values[result]
    saved = {v.value_id for call in b.calls if call.phase == "backward" for _, v in call.inputs.items()
             if v and b.calls[v.value_id.node.index].phase == "forward"}
    b.metadata.update(objective=values[trace["objective"]].value_id,
                      saved=tuple(sorted(saved, key=lambda v: (v.node.index, v.port))))
    coverage = dict(mode="training", inputs=inputs, owners=owners, capture=evidence["capture"],
                    source_version=evidence["source_version"])
    bundle = ModelBundle.seal(ir["model"], ir["version"], b.freeze(), structure, coverage, registry)
    validate(bundle.fingerprint == evidence["fingerprint"], "version", "trace", bundle.fingerprint,
             evidence["fingerprint"])
    return bundle
