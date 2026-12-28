"""Public preparation boundary for logical analysis of each frozen attempt."""
import ast
from collections.abc import Mapping
from dataclasses import fields, replace
from functools import lru_cache, partial
from inspect import getsource
from hashlib import sha256
import json
from itertools import product
from math import gcd, prod
from operator import add, getitem, mul, sub
import os
from pathlib import Path
import re

from ..common.contracts import (InputError, NodeId, FrozenRecord, Record, ValueId, _RECORDS, _record_key, digest,
                                dumps, freeze, loads, validate)
from ..common.encoding import byte_size, contiguous_strides
from .builder import GraphBuilder
from .graph import Extent, InputPack, TrainingGraph, predecessors
from .operators import default_registry
from .operators.optimizer import UpdateBuilder
from .operators.tensor import AtenOp
from .precision import BITS, PrecisionCompiler, validate_policy, validate_ports
from .workload import CountedUpdate, access, packed_counts, wave_shapes


def precision_target(graph, node):
    """A VJP uses the selector of its forward call and its own operand ports."""
    phase = graph.metadata.get("precision_gradients", {}).get(node.id, node.phase)
    if node.forward is not None:
        node = graph.calls[node.forward.index]
    if phase == "update":
        phase = "optimizer"
    role = graph.metadata.get("precision_roles", {}).get(node.id)
    return node, phase, f"{node.module}.{node.op}", role


def _precision_calls(graph):
    instances = graph.metadata.get("precision_instances", {})
    local = {key: {} for key in instances}
    for node in graph.calls:
        if node.phase == "source":
            continue
        origin, phase, name, role = precision_target(graph, node)
        ports = {label for key, ref in node.inputs.items()
                 if ref is None or hasattr(ref, "spec") and ref.spec.dtype.lower() in BITS
                 for label in (key.name, str(key))}
        yield name, phase, ports
        if role:
            yield role, phase, ports
        if origin.id in local:
            local[origin.id].setdefault(phase, set()).update(ports)
    for key, directions in instances.items():
        _, _, name, role = precision_target(graph, graph.calls[key.index])
        validate_ports(role or name, directions, [local[key]])


@lru_cache(None)
def _revision(definition):
    try:
        return digest(getsource(definition))
    except (OSError, TypeError):
        return digest((definition.__module__, definition.__qualname__))


def _operations(graph, registry):
    revisions = {}
    for i, node in enumerate(graph.calls):
        validate(node.id.index == i and all(v.value_id.node.index < i and graph.values[v.value_id] == v
                 for _, v in node.inputs.items() if v is not None), "reference", node.module)
        key = node.traits.get("work_key", node.key)
        if node.phase == "source" or key in revisions:
            continue
        if node.traits.get("missing_work"):
            revisions[key] = "PENDING"
        elif node.phase == "forward" or node.traits.get("captured") or key in registry.definitions:
            op = registry.resolve(key, node.module)
            revisions[key] = (op.capabilities, _revision(type(op).work))
    return revisions


_PACKAGE = Path(__file__).resolve().parents[1]
BUILTINS = (_PACKAGE if (_PACKAGE / "models").is_dir() else _PACKAGE.parent) / "models"
LIBRARY = BUILTINS


def _manifests(name, version):
    """The first library providing the model or its sealed alias owns all versions."""
    extra = os.environ.get("COSTMODEL_MODEL_PATH", "").split(os.pathsep)
    for library in [Path(entry).expanduser().resolve() for entry in extra if entry] + [LIBRARY]:
        root = library / name
        # Keep model names case-sensitive even on a case-insensitive volume.
        exact = root.is_dir() and root in library.iterdir()
        found = exact
        for folder in sorted(root.glob("*") if exact else library.glob("*/*")):
            if exact and version is not None and folder.name != version:
                continue
            source, index = folder / "model.yaml", folder / "manifest.json"
            path = source if source.is_file() else index
            if not path.is_file():
                continue
            data = path.read_bytes()
            if not exact and b"bundle_name" not in data:
                continue
            if path == source:
                from .ir import _manifest
                manifest = _manifest(path, data, None if exact else name)
                if manifest is None:
                    continue
                validate(not index.exists(), "conflict", str(folder))
            else:
                manifest = json.loads(data)
            if exact or manifest.get("bundle_name") == name:
                found = True
                if version is None or folder.name == version:
                    yield path, manifest
        if found:
            return


def _injective(shape, stride):
    """Prove distinct writable addresses, including dense permutations and gapped views."""
    axes = sorted((step, n) for n, step in zip(shape, stride) if n > 1)
    if not axes or 0 in shape:
        return True
    if not axes[0][0]:
        return False
    if len(axes) == 2:
        (x, m), (y, n) = axes
        unit = gcd(x, y)
        return y // unit >= m or x // unit >= n
    span = 1
    for step, n in axes:
        if step < span:
            # Interleaved small views can be injective even if their enclosing spans overlap.
            if prod(shape) > 65536:
                return False
            return len({sum(i*s for i, s in zip(coords, stride))
                        for coords in product(*map(range, shape))}) == prod(shape)
        span += step * (n - 1)
    return True


def _storage(tensor, spec, path, writable):
    size, offset, stride = (tensor.get(key) for key in ("storage_bytes", "offset", "stride"))
    shape = spec.shape
    validate(type(size) is int and size >= 0, "version", path + ".storage_bytes", required="recapture")
    validate(tensor.get("shape") == shape and isinstance(stride, tuple) and len(stride) == len(shape)
             and all(type(i) is int and i >= 0 for i in (offset, *shape, *stride)), "storage", path)
    end = 0 if 0 in shape else offset + 1 + sum((n - 1)*step for n, step in zip(shape, stride))
    validate(byte_size((end,), spec.dtype) <= size, "storage", path)
    validate(not writable or _injective(shape, stride), "storage_overlap", path, stride,
             "provably distinct writable addresses")
    return size


def validate_storage(graph):
    meta = graph.metadata
    if "tensors" not in meta:
        return
    tensors = meta["tensors"]
    groups = {}
    for node in graph.calls:
        if not node.traits.get("parameter"):
            continue
        ref = node.outputs["value"]
        param = ref.spec.parameter
        tensor = tensors.get(ref.value_id, {})
        path = "parameters." + param.name
        size = _storage(tensor, ref.spec, path, not param.frozen)
        base = tensor.get("storage")
        if base == ref.value_id:
            groups[base] = []
        validate(base in groups and tensors[base]["storage_bytes"] == size, "storage_alias", path)
        groups[base].append(param.name)
    shared = tuple(tuple(names) for names in groups.values() if len(names) > 1)
    validate(shared == meta.get("shared_storage", ()), "storage_alias", "parameters")
    for name, value in meta.get("buffers", {}).items():
        tensor = tensors.get(value, {})
        _storage(tensor, graph.values[value].spec, "buffers." + name, name in meta.get("mutations", {}))
        validate(tensor["storage"] not in groups, "storage_alias", "buffers." + name)


def _whole_parameters(graph):
    tensors = graph.metadata.get("tensors")
    if not tensors or not graph.parameters or graph.metadata.get("shared_storage"):
        return False
    for node in graph.calls:
        if node.traits.get("parameter"):
            ref = node.outputs["value"]
            tensor = tensors[ref.value_id]
            if (tensor["offset"] or tensor["storage_bytes"] != byte_size(ref.spec.shape, ref.spec.dtype)
                    or not _injective(ref.spec.shape, tensor["stride"])):
                return False
    return all(_whole_parameters(attempt) for attempt in graph.attempts.values())


def _without_storage(graph):
    """Reconstruct the previous representation of a proven parameter graph."""
    tensors = dict(graph.metadata["tensors"])
    for node in graph.calls:
        if node.traits.get("parameter"):
            value = node.outputs["value"].value_id
            tensor = dict(tensors[value])
            del tensor["storage_bytes"]
            tensors[value] = tensor
    return replace(graph, metadata=dict(graph.metadata, tensors=tensors),
                   attempts={i: _without_storage(g) for i, g in graph.attempts.items()})


def prior_parameters(graph, snapshot):
    """Allow the previous identity only when every backing was an entire dense tensor."""
    evidence = snapshot.implementation.get("prior_parameters")
    if not evidence or evidence[0] != snapshot.implementation.get("bundle") or not _whole_parameters(graph):
        return graph, snapshot
    old = _without_storage(graph)
    implementation = dict(snapshot.implementation, graph=old.fingerprint, bundle=evidence[1])
    del implementation["prior_parameters"]
    return old, replace(snapshot, implementation=implementation)


def missing_buffer_evidence(graph):
    meta = graph.metadata
    for name, read in meta.get("buffers", {}).items():
        # Even a dense zero-offset view can expose only a prefix.
        size = meta.get("tensors", {}).get(read, {}).get("storage_bytes")
        if type(size) is not int or size < 0:
            return f"buffers.{name}.storage_bytes"
        if "state_slots" in meta and meta["state_slots"].get(read, {}).get("size") != size:
            return f"buffers.{name}.storage_bytes"
        if mutation := meta.get("mutations", {}).get(name):
            history = mutation.get("history", ())
            if not history or history[-1] != mutation["write"]:
                return f"buffers.{name}.history"
            previous = read
            for value in history:
                if value not in graph.values.refs or not any(
                        v and v.value_id == previous for _, v in graph.producer(value).inputs.items()):
                    return f"buffers.{name}.history"
                previous = value


class ModelBundle(FrozenRecord):
    structure: Mapping
    graph: TrainingGraph
    manifest: Mapping
    coverage: Mapping
    schema: str = "ModelBundle.v2"

    def __post_init__(self):
        super().__post_init__()
        validate((self.schema, self.graph.schema) == ("ModelBundle.v2", "D02.v1"),
                 "version", "bundle", self.schema, "ModelBundle.v2")
        validate(not self.graph.attempts and not self.graph.gaps and self.manifest["graph"] == self.graph.fingerprint
                 and dumps(self.manifest["source_version"]) == dumps(self.coverage["source_version"])
                 and self.manifest["structure"] == digest((self.structure,self.coverage)), "digest_mismatch", "bundle")

    @classmethod
    def seal(cls, name, version, graph, structure, coverage, registry):
        manifest = dict(name=name, version=version, graph=graph.fingerprint, operations=_operations(graph, registry),
                        source_version=coverage["source_version"], structure=digest((structure, coverage)))
        return cls(structure, graph, manifest, coverage)

    def validate(self, registry):
        missing = missing_buffer_evidence(self.graph)
        validate(not missing, "version", missing, required="recapture")
        validate(not self.coverage.get("owners") or "tensors" in self.graph.metadata,
                 "version", "parameters", required="recapture")
        validate_storage(self.graph)
        prior = self.manifest["operations"]
        current = _operations(self.graph, registry)
        location = f"{self.manifest['name']}/{self.manifest['version']}.operations"
        if dumps(current) == dumps(prior):
            return
        # Before alpha became a typed attribute it was present only in the FX trace.
        # Accept the old rule only when every affected call still has identical work.
        validate(prior.keys() == current.keys(), "version", location)
        for node in self.graph.calls:
            key = node.traits.get("work_key", node.key)
            if dumps(current.get(key)) != dumps(prior.get(key)):
                op = registry.resolve(key)
                validate(type(op) is AtenOp and dumps(prior[key]) == dumps((op.capabilities, AtenOp.unscaled_revision))
                         and "alpha" not in node.attrs and "'alpha':" not in node.attrs.get("arguments", "")
                         and dumps(node.work) == dumps(op.work(node.domain, node.attrs)),
                         "version", f"{location}.{node.id.index}", required="recapture")

    def _prior(self):
        graph = _without_storage(self.graph)
        return replace(self, graph=graph, manifest=dict(self.manifest, graph=graph.fingerprint))

    def prior_parameters(self):
        if _whole_parameters(self.graph):
            return self.fingerprint, self._prior().fingerprint

    def with_parameter_storage(self, captured):
        """Attach a fresh source capture only to its exact earlier artifact."""
        validate_storage(captured.graph)
        validate(captured.graph.parameters and "tensors" in captured.graph.metadata
                 and captured._prior().fingerprint == self.fingerprint,
                 "version", "parameters", required="matching source capture")
        return captured

    def guard(self, bindings, pending=()):
        for key, limits in self.structure["symbols"].items():
            if key in pending and key not in bindings:
                continue
            value = bindings.get(key)
            if isinstance(limits,str):
                limits = (1,None) if key=="tokens" else (0,bindings["tokens"])
            lo, hi = limits
            validate(type(value) is int and lo <= value and (hi is None or value <= hi), "shape_guard",
                     f"{self.manifest['name']}/{self.manifest['version']}.{key}", value, (lo, hi))

    @property
    def fingerprint(self):
        return digest((self.schema, self.structure, self.manifest, self.coverage))

    def variant(self, root):
        return dict(signature=dumps(self.structure), source=self.coverage["source_version"],
                    operations=dumps(self.manifest["operations"]), digest=self.fingerprint, root=root)


def validate_bundle_name(name, version):
    validate(all(isinstance(key, str) and re.fullmatch(r"[\w-][\w.-]*", key) for key in (name, version)),
             "identifier", "bundle", (name, version))


def publish(bundles, library=LIBRARY, *, defaults=None, cache_key=None):
    """Write related specializations together. Singleton arrays reference a shared immutable row."""
    rows, variants, folder = {}, [], None

    def encode(value):
        if isinstance(value, Record):
            row = [_record_key(type(value)), {f.name: encode(getattr(value, f.name)) for f in fields(value)}]
        elif isinstance(value, Mapping):
            row = ["map", [[encode(k), encode(v)] for k, v in value.items()]]
        elif isinstance(value, tuple):
            row = ["tuple", list(map(encode, value))]
        else:
            return value
        key = json.dumps(row, separators=(",", ":"), ensure_ascii=False)
        return [rows.setdefault(key, len(rows))]

    for bundle in bundles:
        validate_storage(bundle.graph)
        name, version = (bundle.manifest[k] for k in ("name", "version"))
        validate_bundle_name(name, version)
        target = library / name / version
        validate(folder is None or target == folder, "conflict", "bundle.name")
        folder = target
        variants.append(bundle.variant(encode(bundle)[0]))
    validate(variants, "missing_bundle", "bundles")
    data = "\n".join(rows).encode()
    manifest = dict(schema=bundle.schema, name=name, version=version, defaults=defaults or {},
                    sha256=sha256(data).hexdigest(),
                    variants=variants)
    if cache_key is not None:
        manifest["cache_key"] = cache_key
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "graph.jsonl").write_bytes(data)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


@lru_cache(8, typed=True)
def _read(path, stamp, checksum, index):
    data = path.read_bytes()
    validate(sha256(data).hexdigest() == checksum, "digest_mismatch", str(path))
    rows = data.splitlines()

    @lru_cache(None, typed=True)
    def decode(i):
        validate(type(i) is int and 0 <= i < len(rows), "reference", str(path), i)
        kind, fields = json.loads(rows[i])
        if kind == "tuple":
            return tuple(map(resolve, fields))
        if kind == "map":
            return freeze({resolve(k): resolve(v) for k, v in fields})
        return _RECORDS[kind](**{k: resolve(v) for k, v in fields.items()})

    def resolve(item):
        return decode(item[0]) if isinstance(item, list) else item

    bundle = decode(index)
    decode.cache_clear()
    return bundle


def _read_variant(path, meta, entry, name, registry):
    location = f"{name}/{meta['version']}"
    validate(path.is_file(), "missing_bundle", location, required=entry["digest"])
    bundle = _read(path, path.stat().st_ctime_ns, meta["sha256"], entry["root"])
    validate(isinstance(bundle, ModelBundle) and bundle.schema == meta["schema"]
             and bundle.manifest["name"] == name and bundle.manifest["version"] == meta["version"]
             and dumps(entry) == dumps(bundle.variant(entry["root"])), "digest_mismatch", location)
    bundle.validate(registry)
    return bundle


_EXPRESSIONS = {"mul": mul, "add": add, "sub": sub, "row": getitem, "sum": sum, "predecessors": predecessors,
                "empty": lambda n: int(n == 0), "active": lambda rows: sum(n > 0 for n in rows)}


def _bind(value, bindings, values=None):
    if values is not None and isinstance(value, ValueId):
        return values[value].value_id
    if isinstance(value, Extent):
        if not value.args:
            return bindings[value.name]
        if value.name == "cast":
            return int(bindings["dtype"] != value.args[0])
        return _EXPRESSIONS[value.name](*_bind(value.args, bindings))
    if isinstance(value, Record) and values is None:
        return replace(value, **{f.name: _bind(getattr(value, f.name), bindings) for f in fields(value)})
    if isinstance(value, tuple):
        return tuple(_bind(v, bindings, values) for v in value)
    if isinstance(value, Mapping):
        return {_bind(k, bindings, values): _bind(v, bindings, values) for k, v in value.items()}
    return value


_ROWS = {"tokens", "supervised"}


def _row_expression(value, names):
    if not isinstance(value, Extent):
        return type(value) is int
    return all(_row_expression(v, names) for v in value.args) if value.args else value.name in names


def input_rows(tensors):
    """A fixed first input historically declares a token batch on axis zero."""
    for i, spec in enumerate(tensors):
        rows = {(axis, size.name) for axis, size in enumerate(spec.shape)
                if isinstance(size, Extent) and size.name in _ROWS}
        rows.update((axis, name) for axis, name in enumerate(spec.axes) if name in _ROWS)
        if not rows and not i and spec.shape and type(spec.shape[0]) is int:
            rows.add((0, "tokens"))
        validate(len(rows) <= 1, "row_axis", f"inputs[{i}]", tuple(rows))
        if rows:
            axis, role = rows.pop()
            size = spec.shape[axis]
            validate(type(size) is int or size == Extent(role), "row_axis", f"inputs[{i}]", size, role)
            yield i, axis, role, size


_TILE_DIMS = {
    # ATen dim position and default. Index operations always require a dimension.
    "aten.index_select.default": (1, None),
    "aten.index_add.default": (1, None),
    "aten.cat.default": (1, 0),
    "aten.slice.Tensor": (1, 0),
    "aten.split.Tensor": (2, 0),
}


def row_axis(node):
    """Read the sealed ATen dimension, including defaults, without importing Torch."""
    if node.op not in _TILE_DIMS or not node.inputs.entries or node.inputs.entries[0][1] is None:
        return None
    index, default = _TILE_DIMS[node.op]
    # D02 stores the FX (args, kwargs) representation. Only accept a literal
    # dimension from its schema position. Tensor names are never evaluated.
    try:
        call = ast.parse(node.attrs["arguments"], mode="eval").body
        if not isinstance(call, ast.Tuple) or len(call.elts) != 2:
            return None
        args, kwargs = call.elts
        if not isinstance(args, ast.Tuple) or not isinstance(kwargs, ast.Dict):
            return None
        if len(args.elts) < index or any(isinstance(arg, ast.Starred) for arg in args.elts):
            return None
        named = {ast.literal_eval(k): v for k, v in zip(kwargs.keys, kwargs.values)}
        if len(named) != len(kwargs.keys) or (index < len(args.elts) and "dim" in named):
            return None
        literal = args.elts[index] if index < len(args.elts) else named.get("dim")
        axis = ast.literal_eval(literal) if literal is not None else default
    except (KeyError, SyntaxError, ValueError, TypeError, RecursionError):
        return None
    rank = len(node.inputs.entries[0][1].spec.shape)
    if type(axis) is int and -rank <= axis < rank:
        return axis % rank


def tile_axes(graph):
    return {node.id: row_axis(node) for node in graph.calls if node.op in _TILE_DIMS}


def symbolic_rows(graph):
    return any(isinstance(size, Extent) for ref in graph.values.refs.values()
               if hasattr(ref, "spec") for size in ref.spec.shape)


def _view_axis(op, axis, source, target):
    if op == "aten.t.default" and len(source) == 2:
        return 1 - axis
    if op == "aten.view.default":
        # A reshape preserves an axis iff its outer and inner products stay intact.
        matches = [i for i, size in enumerate(target) if size == source[axis]
                   and prod(source[:axis]) == prod(target[:i]) and prod(source[axis+1:]) == prod(target[i+1:])]
        return matches[0] if len(matches) == 1 else None
    # Splits, slices and concatenations preserve all unmodified axes.
    # Pointwise broadcasting aligns dimensions at the trailing end.
    index = axis + len(target) - len(source)
    if index >= 0 and target[index] == source[axis]:
        return index


def _declared_rows(bundle):
    names = bundle.coverage.get("inputs", ())
    tensors = bundle.structure.get("inputs", ())
    validate(len(names) == len(tensors), "version", "inputs", required="declarations for captured inputs")
    return {names[i]: (axis, role) for i, axis, role, _ in input_rows(tensors)}


def _captured_rows(bundle, axes, gaps):
    """Trace fixed rows through actual activation and VJP ports, including scalar-loss broadcasts."""
    graph = bundle.graph
    declared = _declared_rows(bundle)
    views = {"aten.t.default", "aten.view.default", "aten.slice.Tensor", "aten.slice_backward.default",
             "aten.split.Tensor", "aten.cat.default"}
    aligned = views | {"aten.detach.default", "aten.relu.default", "aten.threshold_backward.default",
                       "aten.rand_like.default", "aten.mul.Tensor", "aten.add.Tensor", "aten.ones_like.default",
                       "aten.expand.default"}
    static = {k for k in graph.gradients if graph.producer(k).phase == "source"
              and graph.producer(k).attrs.get("name") not in declared}
    protected = {graph.gradients[k].value_id for k in static}
    protected.update(c.gradient.value_id for k in static for c in graph.contributions(k))

    def transfer(node, source, target):
        row = axes.get(source.value_id)
        if row is None or not target.spec.shape:
            return
        axis, role = row
        index = _view_axis(node.op, axis, source.spec.shape, target.spec.shape)
        if index is None:
            if node.op in views:
                gaps[node.id] = f"{node.op} changes {role} axis {axis}"
        elif target.value_id in protected or axes.setdefault(target.value_id, (index, role)) != (index, role):
            gaps[node.id] = f"{node.op} has incompatible {role} and gradient axes"

    for node in graph.calls:
        out = node.outputs.entries[0][1]
        if node.op == "Input" and node.attrs["name"] in declared:
            axes[out.value_id] = declared[node.attrs["name"]]
        elif node.op == "Linear":
            row = axes.get(node.inputs["x"].value_id)
            if row:
                if row[0] == 0:
                    axes[out.value_id] = row
                else:
                    gaps[node.id] = f"{node.op} contracts the {row[1]} axis"
        elif node.op in ("LinearDX", "LinearDW"):
            origin = graph.calls[node.forward.index]
            transfer(node, origin.outputs["y"], node.inputs["dy"])
            if node.op == "LinearDX":
                transfer(node, origin.inputs["x"], out)
        elif node.op in aligned:
            for _, result in node.outputs.items():
                for _, arg in node.inputs.items():
                    transfer(node, arg, result)

    for source, grad in graph.gradients.items():
        if source in axes and grad.value_id in protected:
            gaps[grad.value_id.node] = "one gradient has both static and row-sharded owners"
        elif source in axes:
            axes[grad.value_id] = axes[source]
    for node in reversed(graph.calls):
        if node.op in ("aten.index_select.default", "aten.index_add.default") and not node.traits.get("route_port"):
            if any(ref.value_id in axes for _, ref in node.inputs.items()):
                gaps[node.id] = f"{node.op} needs a declared index mapping for row partitioning"
        if node.phase == "backward" and node.op in aligned:
            for _, arg in node.inputs.items():
                if graph.producer(arg.value_id).phase == "backward":
                    for _, result in node.outputs.items():
                        transfer(node, result, arg)


def _reduced_rows(node, axes):
    if node.op == "aten.sum.default":
        return axes.get(node.inputs["arg0"].value_id)
    if node.traits.get("reduce_axis"):
        source = node.inputs["x"]
        row = axes.get(source.value_id)
        if row and node.attrs.get("axis", -1) % len(source.spec.shape) == row[0]:
            return row


def _bind_states(b):
    """Bind stable storage owners separately from SSA values of each invocation."""
    buffers = b.metadata.get("buffers", {})
    mutations = b.metadata.get("mutations", {})
    if not buffers and not mutations:
        return
    slots = b.metadata["state_slots"] = {}
    owners = {value: name for name, value in buffers.items()}
    sources = dict(buffers) | {k: v["read"] for k, v in mutations.items()}
    for name, read in sorted(sources.items(), key=lambda item: item[1].node.index):
        spec = b.refs[read].spec
        tensor = b.metadata["tensors"].get(read, {})
        stride = tensor.get("stride", contiguous_strides(spec.shape))
        offset = tensor.get("offset", 0)
        owner = owners.get(tensor.get("storage", read), name)
        if name not in buffers:
            # A synthetic stream has a native scalar owner, not a captured buffer.
            tensor = dict(tensor, storage_bytes=byte_size(spec.shape, spec.dtype),
                          shape=spec.shape, stride=stride, offset=offset)
        size = _storage(tensor, spec, name, name in mutations)
        validate(tensor.get("storage", read) in owners.keys() | {read}, "storage", name)
        if owner != name:
            validate(slots[buffers[owner]]["size"] == size and not mutations.keys() & {owner, name},
                     "mutation_alias", name, owner)
        slot = slots[read] = dict(name=name, owner=owner, size=size, offset=offset, stride=stride)
        source = b.calls[read.node.index]
        traits = dict(source.traits, sp=False, per_wave=name in mutations, state_source=True,
                      alias=name not in mutations)
        b.calls[read.node.index] = replace(source, traits=traits)
        if name in mutations:
            effect = mutations[name]
            writer = b.refs[effect["write"]]
            width = effect["versions"][1]
            validate((writer.spec.shape, writer.spec.dtype) == (spec.shape, spec.dtype),
                     "mutation_shape", name)
            phase = b.calls[writer.value_id.node.index].phase
            done = b.effect("Commit", {"value": writer}, name, width, phase=phase,
                            module="root", control=True, writes=(name,), state_commit=True)
            slot.update(write=writer.value_id, width=width, done=done.value_id)


def row_reductions(graph):
    """Expose row reductions, gaps and wholly replicated contributions."""
    return contribution_plan(graph)[:3]


def contribution_plan(graph):
    """Identify additive values from bound ports, without relying on coincident sizes.

    A row sum can stay local through a linear loss tail or a parameter gradient
    accumulated by Aggregate. Every other use needs the complete logical value.
    A shape-only read (notably the unit cotangent) does not consume the sum.
    The third return value marks replicated terms to count once, either at
    the first mixed addition or at Aggregate for a wholly replicated gradient.
    An invocation term varies with its mutable source or random draw. It
    contributes once per input slot, even when that slot spans CP ranks.
    """
    axes = graph.metadata.get("row_axes", {})
    # Native graphs declare their parameter contributors explicitly. Joint
    # tensor graphs can also contain replicated parameter-only branches.
    joint = "tensors" in graph.metadata
    mutations = graph.metadata.get("mutations", {})
    if ((not axes and not mutations)
            or (not joint and not any(_reduced_rows(node, axes) for node in graph.calls))):
        return {}, {}, set(), {}
    complete = set()
    linear = {"aten.t.default", "aten.view.default", "aten.detach.default", "aten.expand.default"}
    shape_only = {"aten.ones_like.default", "aten.new_zeros.default", "aten.rand_like.default"}
    # A scalar literal added to a partial is not linear. Unlike a tensor term
    # it has no independent port on which the layout can select an owner.
    for node in reversed(graph.calls):
        if node.traits.get("aggregate") or node.op in shape_only:
            continue
        tensor_add = node.op == "aten.add.Tensor" and len(node.inputs.entries) == 2
        scalar_scale = node.op == "aten.mul.Tensor" and len(node.inputs.entries) == 1
        feature_sum = node.op == "aten.sum.default" and not _reduced_rows(node, axes)
        if node.op in linear or tensor_add or scalar_scale or feature_sum:
            if not any(ref.value_id in complete or ref.value_id in axes for _, ref in node.outputs.items()):
                continue
        complete.update(ref.value_id for _, ref in node.inputs.items() if ref)

    reductions, gaps, once, invocation = {}, {}, set(), {}
    partial = set()
    local = {vid for effect in mutations.values()
             for vid in (effect["read"], *effect.get("history", (effect["write"],)))}
    for node in graph.calls:
        if node.traits.get("rng_stream"):
            local.update(ref.value_id for _, ref in node.outputs.items())
    operations = [node for node in graph.calls if node.phase in ("forward", "backward")
                  and node.outputs.entries and node.op not in shape_only]
    for node in operations:
        output = node.outputs.entries[0][1].value_id
        row = _reduced_rows(node, axes)
        if joint and node.traits.get("projection") == "w":
            source = node.inputs["x"].value_id
            row = axes.get(source)
            if not row and graph.producer(source).traits.get("expert_ports"):
                partial.add(output)
        if row:
            if output in complete:
                reductions[output] = row[1]
            else:
                partial.add(output)
        elif any(v and v.value_id in partial for _, v in node.inputs.items()):
            if output in complete or output in axes:
                gaps[node.id] = f"{node.op} consumes an unresolved partial gradient"
            partial.add(output)
        elif any(v and v.value_id in local for _, v in node.inputs.items()):
            local.update(ref.value_id for _, ref in node.outputs.items())

    if local:
        _slot_sums(graph, reductions, local, shape_only, invocation, gaps)
    for node in operations:
        operands = {key.name: ref.value_id for key, ref in node.inputs.items() if ref}
        output = node.outputs.entries[0][1].value_id
        dynamic = {port for port, value in operands.items() if value in local or (node.id, port) in invocation}
        # A broadcast's VJP contracts the same rows that were broadcast.
        # Its sum stays within the slot even when the result is a scalar.
        if dynamic and node.phase == "backward" and output in reductions:
            for use in graph.uses(output):
                invocation[use.node, use.port.name] = "sum"
        if dynamic and output not in partial and output not in reductions:
            local.update(ref.value_id for _, ref in node.outputs.items())
        if node.op != "aten.add.Tensor" or output in axes or output in complete:
            continue
        for port, value in operands.items():
            if output in partial and value not in partial:
                if port in dynamic:
                    invocation[node.id, port] = "slot"
                else:
                    once.add((node.id, port))
            elif dynamic and port not in dynamic and output not in partial:
                invocation[node.id, port] = "sum" if value in reductions else "update"

    if joint:
        for node in graph.calls:
            if node.traits.get("aggregate"):
                gradient = node.inputs["gradient"].value_id
                if gradient in local:
                    invocation[node.id, "gradient"] = "slot"
                elif gradient not in partial:
                    once.add((node.id, "gradient"))
    return reductions, gaps, once, invocation


def _couples(node):
    return node.op == "aten.relu.default" or (node.op == "aten.mul.Tensor" and len(node.inputs.entries) == 2)


def _entry_accumulations(graph, writes, candidates, reductions, shape_only):
    """Identify linear inputs of a transition, also when built twice.

    Use the incoming state versions and exact contracted input ports as
    the domain, independent of the compiler's sharing of pure operations.
    """
    if not candidates:
        return set()
    transition = set(writes)
    for node in reversed(graph.calls):
        if node.op not in shape_only and any(ref.value_id in transition for _, ref in node.outputs.items()):
            transition.update(ref.value_id for _, ref in node.inputs.items() if ref)
    shared = candidates & transition
    if not shared or shared == candidates:
        return shared
    sources = {effect["read"]: {effect["read"]} for effect in graph.metadata["mutations"].values()}
    for node in graph.calls:
        if node.op in shape_only or node.phase != "forward":
            continue
        inputs = tuple(v.value_id for _, v in node.inputs.items() if v)
        origins = set().union(*(sources.get(value, ()) for value in inputs))
        for _, ref in node.outputs.items():
            value = ref.value_id
            if value in reductions:
                sources[value] = {(node.key, inputs, reductions[value])}
            elif value not in writes:
                sources[value] = origins
    domains = {frozenset(sources[value]) for value in shared}
    return {value for value in candidates if frozenset(sources[value]) in domains}


def adjoint_readers(calls, objective):
    """Forward readers reachable from the loss without a gradient boundary."""
    targets = {objective}
    readers = set()
    for node in reversed(calls):
        if node.phase != "forward" or node.op in (
                "aten.detach.default", "aten.ones_like.default", "aten.new_zeros.default", "aten.rand_like.default"):
            continue
        if any(ref.value_id in targets for _, ref in node.outputs.items()):
            readers.add(node.id)
            targets.update(ref.value_id for _, ref in node.inputs.items() if ref)
    return readers


def _slot_sums(graph, reductions, local, shape_only, invocation, gaps):
    """Match each reduction reader and its VJP across broadcasts and views."""
    # Only committed versions and random samples are hard boundaries.
    # A coefficient can be on the path to several writes and still have
    # independent loss readers, each of which may need a different sum.
    writes = {value for effect in graph.metadata.get("mutations", {}).values()
              for value in effect.get("history", (effect["write"],))}
    derived = set(reductions)
    live = set(graph.gradients)
    updated = set(writes)
    for node in graph.calls:
        if node.phase != "forward":
            continue
        outputs = {v.value_id for _, v in node.outputs.items() if hasattr(v, "spec")}
        if node.traits.get("rng_stream"):
            updated.update(outputs)
        if node.op in shape_only:
            continue
        inputs = {v.value_id for _, v in node.inputs.items() if v}
        if node.op != "aten.detach.default" and not inputs.isdisjoint(live):
            live.update(outputs)
        if not inputs.isdisjoint(updated) or (_couples(node) and not inputs.isdisjoint(local)):
            updated.update(outputs)
        if not inputs.isdisjoint(derived):
            derived.update(outputs - writes)
    # A linear accumulation into the entry snapshot has two legitimate
    # readers: the slot update and the global loss. Receiving a later
    # version, a sample, or a coupled cotangent also binds its loss reader.
    entry = _entry_accumulations(graph, writes, (derived & local) - updated, reductions, shape_only)
    # A pure coefficient that carries no adjoint can be evaluated separately
    # at each requested scope without re-running the writer or sampler.
    shareable = derived - live - reductions.keys()

    # Only loss readers can demand a competing adjoint. A transition
    # can consume the same live coefficient via an independent detach
    # chain. Stop at the actual written version, not at every ancestor.
    loss_values = {graph.metadata.get("objective")}
    loss_readers = set()
    scoped, readers, products = set(), set(), set()
    for node in reversed(graph.calls):
        if node.op in shape_only or node.phase != "forward":
            continue
        if any(v.value_id in writes for _, v in node.outputs.items()):
            continue
        if any(v.value_id in loss_values for _, v in node.outputs.items()):
            loss_readers.add(node.id)
            loss_values.update(v.value_id for _, v in node.inputs.items() if v)
        coupled = _couples(node) and any(v and v.value_id in local for _, v in node.inputs.items())
        demanded = any(v.value_id in scoped for _, v in node.outputs.items())
        if not coupled and not demanded:
            continue
        bound = demanded or any(v and v.value_id in local and v.value_id not in entry
                                for _, v in node.inputs.items())
        if node.op == "aten.mul.Tensor":
            products.add(node.id)
        for port, ref in node.inputs.items():
            if not ref or ref.value_id not in derived or (ref.value_id in entry and not bound):
                continue
            if ref.value_id in shareable:
                invocation[node.id, port.name] = "copy"
                continue
            scoped.add(ref.value_id)
            if ref.value_id in reductions:
                invocation[node.id, port.name] = "sum"
            else:
                readers.add((node.id, port))
    # A second loss path through detach needs the other primal version,
    # but has no competing cotangent. Share only the real live VJP.
    active = adjoint_readers(graph.calls, graph.metadata.get("objective"))
    copies = set()
    for value in sorted(scoped - reductions.keys() - local, key=lambda v: v.node.index):
        for use in graph.uses(value):
            if use.node not in loss_readers or (use.node, use.port) in readers:
                continue
            if use.node in active:
                gaps[use.node] = "a shared value and its adjoint need both update and invocation sums"
            else:
                copies.add(value)
    if copies:
        for node in reversed(graph.calls):
            if any(v.value_id in copies for _, v in node.outputs.items()):
                copies.update(v.value_id for _, v in node.inputs.items()
                              if v and v.value_id in scoped and v.value_id not in reductions)
        for node, port in readers:
            if graph.calls[node.index].inputs[port.name].value_id in copies:
                invocation[node, port.name] = "copy"
    if products:
        _adjoint_scopes(graph, reductions, products, local, live, active, invocation, gaps)
    # Each VJP now names the required scope. Inside the cloned subgraph
    # the instance, not an unconditional port override, selects the source.
    for value in copies:
        # The other branch is detached. All direct saved-tensor reads
        # (including views used to build a mask) belong to the live copy.
        for use in graph.uses(value):
            if graph.calls[use.node.index].phase == "backward":
                invocation[use.node, use.port.name] = "copy"
        for port, _ in graph.producer(value).inputs.items():
            invocation.pop((value.node, port.name), None)


def _adjoint_scopes(graph, reductions, products, local, live, active, invocation, gaps):
    """Match saved operands to their primal reader before merging cotangents.

    Even a constant-valued cotangent can contribute once per invocation. An
    old graph without joint provenance must prove this through live paths.
    """
    sources = graph.metadata.get("adjoint_sources", {})
    for node in graph.calls:
        if node.phase != "backward" or node.op != "aten.mul.Tensor":
            continue
        output = node.outputs.entries[0][1].value_id
        for port, operand in node.inputs.items():
            if not operand:
                continue
            value = operand.value_id
            candidates = {}
            for use in graph.uses(value):
                primal = graph.calls[use.node.index]
                if primal.id not in active or primal.op != node.op:
                    continue
                if any(key != use.port and v and v.value_id in live for key, v in primal.inputs.items()):
                    candidates[primal.id] = invocation.get((primal.id, use.port.name))
            if products.isdisjoint(candidates):
                continue
            origin = sources.get((output, port.name))
            scopes = {(reader in products, scope) for reader, scope in candidates.items()
                      if origin is None or reader == origin.node}
            if len(scopes) != 1:
                gaps[node.id] = ("ambiguous saved operand scope in the joint graph"
                                 if (output, port.name) in sources else
                                 "ambiguous saved operand scope; recapture legacy bundles without VJP provenance")
                continue
            (coupled, scope), = scopes
            if coupled:
                local.add(output)
                if scope:
                    invocation[node.id, port.name] = scope
                # A saved operand and the incoming cotangent can each be
                # a row reduction. Other users may still need a global sum.
                for key, arg in node.inputs.items():
                    if arg and arg.value_id in reductions and graph.producer(arg.value_id).phase == "backward":
                        invocation[node.id, key.name] = "sum"


def port_layouts(calls, axes):
    """Identify aligned tensor ports whose physical shape depends on a local cut."""
    result = {}
    for node in calls:
        if not node.traits.get("captured"):
            continue
        if node.op == "aten.cat.default":
            result[node.id] = "concat"
        elif node.op in ("aten.add.Tensor", "aten.mul.Tensor", "aten.threshold_backward.default",
                          "aten.expand.default") and node.outputs["out0"].value_id in axes:
            if any(v.spec.shape for _, v in node.inputs.items()):
                result[node.id] = "broadcast"
    return result


def _row_metadata(bundle):
    def local(value):
        if value == slots[0]:
            return slots[1]
        if isinstance(value, Extent) and value.args:
            return Extent(value.name, tuple(local(v) for v in value.args))
        return value

    def expressions(mapping):
        return {k: local(v) if slots else v for k, v in mapping.items()
                if isinstance(v, Extent) and _row_expression(v, names)}

    graph = bundle.graph
    names = _ROWS
    if "tensors" not in graph.metadata:
        names = names | {f"accepted.{layer}" for layer in graph.routers}
    axes = {key: (i, size.name) for key, ref in graph.values.refs.items() if hasattr(ref, "spec")
            for i, size in enumerate(ref.spec.shape) if isinstance(size, Extent) and size.name in names}
    dims, work, gaps = {}, {}, {}
    if bundle.coverage.get("inputs"):
        _captured_rows(bundle, axes, gaps)
    packed = {}
    for node in graph.calls:
        # A full dispatch stores tokens * top_k rows globally. Follow its
        # dataflow, since an equal extent elsewhere need not be an expert row.
        role = node.traits.get("route_port")
        slots = None
        if role == "expert_input":
            size = node.domain.dims.get("size")
            ids = node.inputs.get("ids")
            target = f"accepted.{node.layer}"
            if target in names and ids and isinstance(size, Extent) and size == prod(ids.spec.shape):
                slots = size, Extent(target)
        elif packed:
            slots = next((packed[v.value_id] for _, v in node.inputs.items() if v and v.value_id in packed), None)
        if slots and role not in ("weighted_output", "gate_gradient", "token_gradient"):
            for _, ref in node.outputs.items():
                if ref.spec.shape and ref.spec.shape[0] == slots[0]:
                    axes[ref.value_id] = 0, slots[1].name
                    packed[ref.value_id] = slots
        if terms := expressions(node.domain.dims):
            if slots and role and "m" in terms:
                terms["m"] = node.domain["m"]
            dims[node.id] = terms
        flops = expressions({"flops": node.work.flops})
        counts = expressions(node.work.counts)
        if flops or counts:
            work[node.id] = dict(flops, counts=counts)
    return axes, dict(row_dims=dims, row_work=work, row_gaps=gaps)


def row_sources(graph):
    """Activation inputs consumed by tiles, excluding routing tables and persistent state."""
    excluded = set(graph.metadata.get("buffers", {}).values())
    for layer in graph.metadata.get("partitions", ()):
        if route := layer["route"]:
            excluded.update((route["index"], route["inverse"]))
    for call in graph.calls:
        if call.op == "Input":
            value = call.outputs.entries[0][1].value_id
            if value not in excluded and graph.uses(value):
                yield value, call.attrs["name"]


def _check_bound(registry, node, inputs, attrs):
    """Recheck shape constraints that were undecidable on symbolic inputs."""
    if node.phase == "forward" and (op := registry.definitions.get(node.key)) and op.check_bound:
        op.infer(inputs.specs(), attrs)


class ModelAnalyzer:
    def __init__(self, registry=None):
        self.registry = registry or default_registry()

    def extract(self, model, loss, tensors):
        if callable(model):
            try:
                from .torch_capture import capture
            except ImportError as exc:
                raise InputError("dependency", "capture", str(exc), "torch==2.10.0") from exc
            return capture(model, tensors, loss, self.registry)
        return self.load(model, loss, tensors)

    @staticmethod
    def _select(spec, loss=None, tensors=()):
        version = spec.pop("version", None)
        name = spec.pop("name", None) or spec.get("kind")
        location = f"{name}/{version or '*'}"
        matches, available = [], []
        if name and Path(name).name == name and name != "..":
            for path, manifest in _manifests(name, version):
                identity = manifest["name"], manifest["version"], manifest["schema"]
                validate(identity == (path.parent.parent.name, path.parent.name, "ModelBundle.v2"), "version", location)
                params = dict(manifest.get("defaults", {}), **spec)
                if "bundle_name" in manifest and params.get("kind") == manifest["name"]:
                    params["kind"] = manifest["bundle_name"]
                requested = dumps(params) if params else None
                for entry in manifest["variants"]:
                    signature = loads(entry["signature"])
                    available.append((manifest["version"], signature))
                    model = signature["model"]
                    if "ir" in manifest and "kind" not in model and params.get("kind") == manifest["bundle_name"]:
                        model = dict(model, kind=manifest["bundle_name"])
                    if ((not requested or requested == dumps(model))
                            and (loss is None or dumps(loss) == dumps(signature["loss"]))
                            and (not tensors or dumps(tensors) == dumps(signature.get("inputs")))):
                        matches.append((path, manifest, entry))
        validate(len(matches)==1, "ambiguous_version" if matches else "missing_bundle", location, spec, available)
        return matches[0]

    def structure(self, name):
        _, manifest, entry = self._select({"kind": name})
        if "ir" in manifest:
            from .ir import model_structure
            return freeze(model_structure(entry["ir"]))
        return self.load(name).graph.metadata["structure"]

    def load(self, model, loss=None, tensors=()):
        if isinstance(model, ModelBundle):
            model.validate(self.registry)
            validate(loss is None or dumps(loss) == dumps(model.structure["loss"]), "loss", "task.loss")
            validate(not tensors or dumps(tensors) == dumps(model.structure.get("inputs")), "signature", "inputs")
            return model
        spec = dict(model) if isinstance(model, Mapping) else {"kind": model}
        groups = spec.pop("compositions", ())
        path, manifest, entry = self._select(spec, loss, tensors)
        sealed_name = manifest.get("bundle_name", manifest["name"])
        if "ir" in manifest:
            from .cache import cached_bundle
            selected = dict(manifest, ir=entry["ir"], variants=[dict(signature=entry["signature"])])
            bundle = cached_bundle(path, selected, self.registry)
        else:
            bundle = _read_variant(path.with_name("graph.jsonl"), manifest, entry, sealed_name, self.registry)
        if groups:
            b = GraphBuilder(self.registry)
            b.calls, b.refs = bundle.graph.calls, bundle.graph.values.refs
            b.metadata.update(bundle.graph.metadata)
            b.metadata["compositions"] = dict(b.metadata.get("compositions", {}))
            for group in groups:
                b.composition(**group)
            graph = replace(bundle.graph, metadata=b.metadata)
            return ModelBundle.seal(sealed_name, manifest["version"], graph, bundle.structure, bundle.coverage, self.registry)
        return bundle

    @staticmethod
    def _instantiate(b, template, update, optimizer, overrides, rows=None):
        """Remap the sealed forward and backward ports through state initialization and optional selection."""
        meta, bindings = template.metadata, b.metadata
        values, nodes = {}, {}
        bind = partial(_bind, bindings=bindings)
        updates = UpdateBuilder(optimizer)
        if not isinstance(update, CountedUpdate):
            b.initialize = updates.initialize
        optional = meta.get("optional_selection") if bindings["supervised"] == bindings["tokens"] else None
        segment = optional + 1 if optional is not None else None
        for node in template.calls:
            if node.id.index == optional:
                continue
            if node.id.index == segment or (node.forward and node.forward.index == segment):
                original = node.inputs.entries[0][1]
                values[node.outputs.entries[0][1].value_id] = values[original.value_id]
                continue
            specs = {}
            for port, output in node.outputs.items():
                spec = output.spec
                dtype = bindings["dtype"] if spec.dtype == "parameter" else spec.dtype
                specs[port] = replace(spec, dtype=dtype, shape=bind(spec.shape))
            if node.traits.get("parameter"):
                spec, = specs.values()
                param = replace(spec.parameter, dtype=spec.dtype)
                values[node.outputs["value"].value_id] = b.parameter(param, node.module)
            else:
                inputs = InputPack(tuple((k, values[v.value_id] if v else None) for k, v in node.inputs.items()))
                attrs = bind(node.attrs)
                _check_bound(b.registry, node, inputs, attrs)
                result = b.append(node.op, inputs, attrs, specs, bind(node.domain), bind(node.work),
                                  node.replay, node.phase, nodes.get(node.forward), node.version,
                                  node.constraints, node.traits, requested=node.requested, module=node.module)
                values.update((v.value_id, result[k]) for k, v in node.outputs.items())
            nodes[node.id] = b.calls[-1].id
            if node.id in overrides:
                b.metadata.setdefault("precision_instances", {})[b.calls[-1].id] = overrides[node.id]
        if rows is not None:
            axes, terms = rows
            b.metadata["row_axes"] = {values[k].value_id: role for k, role in axes.items() if k.node in nodes}
            layouts = port_layouts(b.calls, b.metadata["row_axes"])
            if layouts:
                b.metadata["port_layouts"] = layouts
            for name, table in terms.items():
                if table:
                    b.metadata[name] = {nodes[k]: term for k, term in table.items() if k in nodes}
        for key in ("precision_roles", "precision_instances", "precision_gradients"):
            for node, value in meta.get(key, {}).items():
                if node in nodes:
                    b.metadata.setdefault(key, {}).setdefault(nodes[node], value)
        for path, group in meta.get("compositions", {}).items():
            ports = {kind: {k: values[v].value_id for k, v in group[kind].items() if v in values}
                     for kind in ("inputs", "outputs", "parameters")}
            for key in ("nodes", "effects"):
                ports[key] = tuple(nodes[n].index for i in group[key] if (n := NodeId(i)) in nodes)
            b.metadata.setdefault("compositions", {})[path] = ports
        b.aliases.update(_bind(template.values.aliases, bindings, values))
        for vid, grad in template.gradients.items():
            b.gradients[values[vid].value_id] = values[grad.value_id]
            for c in template.contributions(vid):
                if c.node in nodes:
                    b.contributions[values[vid].value_id].append(
                        replace(c, node=nodes[c.node], gradient=values[c.gradient.value_id]))
        for name in ("objective", "saved", "mutations", "buffers", "tensors", "adjoint_sources"):
            if name in meta:
                b.metadata[name] = _bind(meta[name], bindings, values)
        if meta.get("shared_storage"):
            b.metadata["shared_storage"] = meta["shared_storage"]
        _bind_states(b)
        updates.build(b, update)

    def bind(self, bundle, task, workload):
        bundle.validate(self.registry)
        update = workload.sequences[0].updates[0]
        if isinstance(update, CountedUpdate):
            return self._counted(bundle, task, workload)
        rows = _row_metadata(bundle)
        dtype = task.get("precision", "BF16")
        if isinstance(dtype, Mapping):
            dtype = dtype.get("storage", dtype.get("parameter", "BF16"))
        precision = task.get("precision_policy")
        if precision is not None:
            PrecisionCompiler(precision)
        template = bundle.graph
        overrides = task.get("precision_overrides", {})
        instances = {}
        if overrides:
            PrecisionCompiler({"operators": overrides})
            names = {n.id: f"{n.module}.{n.op}" for n in template.calls if n.phase == "forward"}
            unknown = overrides.keys() - names.values()
            validate(not unknown, "unknown_selector", "precision_overrides", sorted(unknown))
            instances = {key: overrides[name] for key, name in names.items() if overrides.get(name)}
        lengths = {n.domain["length"] for n in template.calls if n.traits.get("context") and "length" in n.domain.dims}
        ambiguous = [group for group in template.metadata.get("shared_storage", ())
                     if not all(template.parameters[name].frozen for name in group)]
        missing = [n for n in template.calls if n.traits.get("missing_work")]
        symbols = task.get("symbols", {})
        supplied = bundle.structure["symbols"].keys() & symbols.keys()
        graphs = {}
        for s, sequence in enumerate(workload.sequences):
            version = 0
            for t, update in enumerate(sequence.updates):
                b = GraphBuilder(self.registry)
                if precision:
                    b.metadata["precision_policy"] = precision
                b.metadata.update({
                    "sequence": s, "attempt": t, "version": version, "dtype": dtype, "source": workload.source,
                    "tokens": update.tokens, "denominator": update.denominator,
                    "supervised": sum(weight > 0 for p in update.packs for _, _, weight in p.labels),
                    "local_denominators": tuple(p.denominator for p in update.packs),
                    "input_key": digest((update.positions, update.packs)),
                })
                if lengths or "length" in bundle.structure["symbols"]:
                    b.metadata["length"] = workload.length
                if lengths and any(len(pack.valid) != workload.length for pack in update.packs):
                    b.pending("attention_padding", "load", "dense packs with length valid positions")
                pending = set()
                for layer in template.routers:
                    if layer in update.routes:
                        routes = update.routes[layer]
                        overflow = bundle.structure.get("routing", {}).get("overflow")
                        if overflow == "none" and any(row.dropped for row in routes.rows):
                            raise InputError("route_overflow", f"layer.{layer}", "drop", overflow)
                        b.metadata[f"route.{layer}"] = routes.histogram
                        b.metadata[f"accepted.{layer}"] = sum(routes.histogram)
                    else:
                        pending.add(f"accepted.{layer}")
                        b.pending("missing_routes", f"layer.{layer}")
                if "sources" in template.metadata:
                    access(b, workload, update, template.metadata["sources"], template.metadata["structure"])
                    patches = [p for pack in update.packs for p in pack.images]
                    if patches and not bundle.structure["model"].get("vision_enabled"):
                        b.pending("missing_operations", "vision")
                    sizes = [p.grid[0]*p.grid[1] for p in patches]
                    b.metadata.update(patches=sum(sizes), merged=sum(len(p.merge) for p in patches),
                                      vision_pairs=sum(n*n for n in sizes))
                for key in supplied:
                    value = symbols[key]
                    actual = b.metadata.setdefault(key, value)
                    validate(type(value) is int and value == actual, "shape_guard", f"symbols.{key}", value, actual)
                bundle.guard(b.metadata, pending)
                if not b.gaps:
                    for length in lengths:
                        actual = _bind(length, b.metadata)
                        validate(actual == workload.length, "shape_guard", "attention.length", actual, workload.length)
                    self._instantiate(b, template, update, task["optimizer"], instances, rows)
                for group in ambiguous:
                    b.pending("ambiguous_write_order", group[0], group)
                for node in missing:
                    b.pending("missing_work", node.module, node.key)
                graph = b.freeze()
                if graph.metadata.get("mutations"):
                    invocation = contribution_plan(graph)[3]
                    if invocation:
                        graph = replace(graph, metadata=dict(graph.metadata, invocation_ports=invocation))
                graphs[s, t] = graph
                version = b.metadata.get("published", version)
        first = graphs.pop((0, 0))
        extra_gaps = tuple(replace(gap, location=f"sequence[{s}].update[{t}].{gap.location}")
                           for (s, t), graph in graphs.items() for gap in graph.gaps)
        gap = workload.capacity_gap
        if gap and (template.routers if gap.location == "routing" else
                    any(source[0] for source in template.metadata.get("sources", ())) or
                    template.metadata.get("structure", {}).get("engram")):
            extra_gaps += (gap,)
        attempts = (first, *graphs.values())
        if (precision or any(g.metadata.get("precision_instances") for g in attempts)) and not (
                first.gaps or extra_gaps):
            validate_policy(precision or {}, (call for g in attempts for call in _precision_calls(g)))
        return replace(first, attempts=graphs, gaps=first.gaps + extra_gaps)

    def _counted(self, bundle, task, workload):
        from .placement import place

        template = bundle.graph
        training = task["placement"]
        update = workload.sequences[0].updates[0]
        replicas = training["world_size"] // training["pp"]
        common = dict(sequence=0, attempt=0, version=0, replicas=replicas)
        if "row_block" in training:
            for group in template.metadata.get("shared_storage", ()):
                validate(all(template.parameters[name].frozen for name in group), "alias", "parameters", group)
            # A row template describes one sequence. Bind every port, saved
            # alias and work expression before counting physical invocations.
            bindings = {"tokens": workload.length, "length": workload.length}
            bundle.guard(bindings)
            if symbolic_rows(template):
                template = _bind(template, bindings)
                for node in template.calls:
                    _check_bound(self.registry, node, node.inputs, node.attrs)
            physical = training["dp"] * training["wave_count"]
            meta = dict(template.metadata, **common, tokens=workload.length * physical, effective_tokens=update.tokens,
                        effective_flops=template.effective_flops * physical, placement={})
            if axes := tile_axes(template):
                meta["tile_axes"] = axes
            if "tensors" not in meta:
                return replace(template, metadata=meta)
            state = GraphBuilder(self.registry)
            state.calls, state.refs, state.metadata = list(template.calls), template.values.refs, meta
            if meta.get("mutations"):
                state.pending("row_state", "row_block", "invocation state commits and replay")
            else:
                _bind_states(state)
                declared = _declared_rows(bundle)
                for vid, name in row_sources(template):
                    role = declared.get(name)
                    if role != (0, "tokens"):
                        state.pending("row_layout", f"row_block.{name}", "tokens on axis 0")
                    meta.setdefault("row_inputs", {})[vid] = role
            return replace(template, calls=state.calls, metadata=meta, gaps=(*template.gaps, *state.gaps))
        shapes = tuple(wave_shapes(workload, training))
        indexes = {shape: i for i, shape in enumerate(dict.fromkeys(shapes))}
        counts = [packed_counts(shape, workload, training, template, task["policy"]) for shape in indexes]
        algorithm = task["optimizer"]
        if algorithm == "muon":
            algorithm = dict(kind=algorithm, iterations=task["policy"]["muon_steps"])
        graphs = []
        for bindings in counts:
            b = GraphBuilder(self.registry)
            b.metadata.update(bindings, dtype="BF16", **common)
            self._instantiate(b, template, update, algorithm if algorithm != "adamw" else "elementwise", {})
            place(b, task, template, counts)
            graphs.append(b.freeze())
        waves = tuple(indexes[shape] for shape in shapes)
        total = sum(graphs[i].effective_flops * replicas + graphs[i].metadata.get("group_flops", 0)
                    for i in waves)
        tokens = sum(shape[0] for shape in shapes) * replicas
        meta = dict(graphs[0].metadata, waves=waves, variants=tuple(graphs[1:]), global_tokens=tokens,
                    effective_tokens=update.tokens, effective_flops=total)
        return replace(graphs[0], metadata=meta)
