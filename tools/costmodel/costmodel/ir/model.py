"""Logical, portable Model IR. No tensor allocation or execution."""

from collections.abc import Mapping
from math import prod

from costmodel.ir.contracts import Mesh, Spec, require
from costmodel.ir.ops import OPS
from costmodel.ir.parse import parse

# Identity dimensions let the same Op rules infer global shapes without a candidate.
_GLOBAL = Mesh()


def logical(spec):
    return {"shape": spec.shape, "dtype": spec.dtype}


def infer_node(path, op, xs, mesh=None):
    try:
        return OPS[op["op"]](op["args"], xs, mesh if mesh is not None else _GLOBAL)
    except (ValueError, IndexError, KeyError, ZeroDivisionError, TypeError) as err:
        raise ValueError(f"{path} (line {op['line']}, {op['op']}): {err}") from err


def flatten(record):
    if isinstance(record, Mapping):
        for k, v in record.items():
            if k != "$record":
                yield from flatten(v)
    elif record is not None:
        yield record


def bind_forward(source, inputs, *, arguments=None, symbols=None):
    graph = parse(source, **(arguments or {}))
    bindings = symbols or {}
    require(
        set(graph["inputs"]) == {"@" + name for name in inputs},
        "input names must match the entry signature",
    )
    values = {}
    nodes = {}
    kernels = {}
    specs = {}
    parameters = {}
    owners = {}
    shared = {}
    ids = {}

    for name, input_spec in inputs.items():
        dims = []
        for n in input_spec["shape"]:
            if isinstance(n, str):
                require(n in bindings, f"unresolved dimension {n} for {name}")
                n = bindings[n]
            dims.append(n)
        v = Spec(tuple(dims), input_spec.get("dtype", "bf16"))
        key = "@" + name
        specs[key] = v
        ids[key] = key
        values[key] = dict(
            **logical(v),
            origin="input",
            batch=input_spec.get("batch", True),
            sequence_parallel=input_spec.get("sequence_parallel", False),
            uses=[],
        )
    for path, call in graph["operators"].items():
        wires = [ids[v] if v is not None else None for v in call["inputs"]]
        xs = [specs[v] if v is not None else None for v in wires]
        kernel = infer_node(path, call, xs)
        node_id = f"n{len(nodes)}"
        kernels[node_id] = kernel
        node = {
            "path": path,
            "layer": graph["flows"][path.rpartition("/")[0]]["layer"],
            "parallel_axis": kernel.parallel_axis,
            "op": call["op"],
            "line": call["line"],
            "args": call["args"],
            "inputs": dict(zip(kernel.inputs, wires)),
            "params": {},
            "outputs": {},
            "aux": {},
            "grad_routes": kernel.gradients(),
            "metadata": [kernel.inputs[i] for i in kernel.metadata],
        }
        if kernel.requires_rng:
            node["requires_rng"] = True
        if kernel.reverse or kernel.collective_forward or kernel.collective_backward:
            node["communication"] = {
                "group": kernel.group,
                "Forward": kernel.collective_forward,
                "Recompute": kernel.collective_forward,
                "Backward": kernel.collective_backward,
            }
        nodes[node_id] = node
        for i, (key, v) in enumerate(node["inputs"].items()):
            if v is not None:
                use = "spec" if i in kernel.metadata else "port"
                values[v]["uses"].append([node_id, key, use])
        for key, w in kernel.params.items():
            ref = call["args"].get("share") if key == kernel.primary else None
            axis = kernel.remat_axis if key == kernel.primary else None
            owner = None
            if isinstance(ref, dict):
                owner = owners.get((ref["owner"], ref["slot"]))
                require(owner is not None, f"{path}: unknown parameter slot {ref}")
            elif ref:
                owner = shared.get(ref)
            if owner is None:
                owner = f"p{len(parameters)}"
                parameters[owner] = {
                    **logical(w),
                    "owner": node_id,
                    "slot": key,
                    "share": ref or None,
                    "uses": [],
                    "version": 0,
                    "remat_axis": axis,
                    "numel": prod(w.shape),
                }
                if ref:
                    shared[ref] = owner
            original = parameters[owner]
            require(
                original["shape"] == w.shape
                and original["dtype"] == w.dtype
                and original["slot"] == key
                and original["remat_axis"] == axis,
                f"{path}: shared parameter conflict {ref}",
            )
            owners[path, key] = owner
            original["uses"].append([node_id, key])
            node["params"][key] = owner
        for category, port_specs in (
            ("outputs", dict(zip(kernel.outputs, kernel.ys))),
            ("aux", kernel.aux),
        ):
            for i, (key, v) in enumerate(port_specs.items()):
                vid = f"v{len(values)}"
                specs[vid] = v
                values[vid] = {
                    **logical(v),
                    "origin": node_id,
                    "port": key,
                    "uses": [],
                    "kind": category,
                }
                node[category][key] = vid
                if category == "outputs":
                    ids[f"{path}:{i}"] = vid

    def translate(obj):
        if isinstance(obj, dict):
            return {k: translate(v) if k != "$record" else v for k, v in obj.items()}
        if isinstance(obj, list):
            return [translate(v) for v in obj]
        return ids[obj] if obj is not None else None

    for f in graph["flows"].values():
        for k in ("wires", "inputs", "outputs"):
            f[k] = translate(f[k])
    model = {
        "schema": "flow.model.2",
        "entry": graph["entry"],
        "flows": graph["flows"],
        "records": graph["records"],
        "nodes": nodes,
        "values": values,
        "parameters": parameters,
        "communications": graph["communications"],
        "inputs": graph["inputs"],
        "outputs": translate(graph["outputs"]),
        "symbols": bindings,
        "input_specs": inputs,
        "arguments": arguments or {},
    }
    return model, kernels


def build(source, inputs, *, arguments=None, symbols=None):
    """Return the portable forward tables for Flow IR 2 tooling."""
    model, _ = bind_forward(source, inputs, arguments=arguments, symbols=symbols)
    return model
