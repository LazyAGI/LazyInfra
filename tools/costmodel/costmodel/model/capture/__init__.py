"""Offline FX intake. Registered modules are leaves, including data-dependent expert dispatch."""
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from operator import add, getitem, itemgetter
from unittest.mock import patch

import yaml

from ...common.contracts import Failure, InputError, validate
from ..compiler import Compiler, _names, compile_ir
from ..ir import public_blocks
from ..model import BUILTINS, validate_bundle_name
from ..operators import default_registry


@dataclass
class Draft:
    yaml: str
    reference: object
    source_map: dict
    counts: dict


class _Dumper(yaml.SafeDumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)

    def represent_sequence(self, tag, sequence, flow_style=None):
        inline = all(isinstance(item, str) for item in sequence)
        return super().represent_sequence(tag, sequence, inline)


def _trace(module, blocks, params):
    import torch

    matches = {}
    for name, block in blocks.items():
        for cls in block.get("match", ()):
            matches.setdefault(cls, [])
            if all(getattr(module.config, k, None) == v for k, v in block.get("requires", {}).items()):
                matches[cls].append(name)

    class Tracer(torch.fx.Tracer):
        def is_leaf_module(self, child, path):
            return type(child).__name__ in matches or super().is_leaf_module(child, path)

    graph = Tracer().trace(module)
    calls, sources, positions = [], {}, {}
    buffers = {}
    current = None
    for node in graph.nodes:
        if node.op == "placeholder":
            validate(current is None, "inputs", node.name, required="one token input")
            current = node
        elif node.op == "get_attr":
            key = "buffer:" + node.target.rsplit(".", 1)[-1]
            if key in matches:
                validate(len(matches[key]) == 1, "buffer_mapping", node.target, matches[key])
                buffers[node.target] = sources[node.target] = matches[key][0]
            continue
        elif node.op == "call_module":
            child = module.get_submodule(node.target)
            options = matches.get(type(child).__name__, ())
            validate(options, "missing_semantics", node.target, type(child).__name__, "matching operator variant")
            validate(len(options) == 1, "ambiguous_mapping", node.target, options)
            name, = options
            if isinstance(child, torch.nn.Embedding):
                validate(not child.sparse and child.max_norm is None and not child.scale_grad_by_freq,
                         "missing_semantics", node.target, "nonstandard embedding")
            if getattr(module, "tied", False):
                name = blocks[name].get("tied", name)
            for key, attr in blocks[name].get("config", {}).items():
                value = getattr(module.config, attr)
                validate(params.setdefault(key, value) == value, "config", key)
            inputs = [n for n in node.all_input_nodes if n in positions]
            validate(inputs == [current], "dataflow", node.target)
            layer = next((int(i) for i in node.target.split(".") if i.isdecimal()), None)
            calls.append((layer, name))
            sources[node.target] = name
            # Side inputs (e.g. shared position tables) do not advance the residual stream.
            ports = _names(blocks[name]["out"])
            if "x" in ports or "y" in ports:
                current = node
        elif node.target == getitem:
            source, index = node.args
            if not node.users:
                continue
            full = isinstance(index, tuple) and all(s in (slice(None), slice(0, None)) for s in index)
            unpack = (index == 0 and source.op == "call_module"
                      and not isinstance(module.get_submodule(source.target), (torch.nn.Linear, torch.nn.Embedding))
                      and any(u.target == getitem and u.args[1] == 1 for u in source.users))
            validate(source is current and (unpack or full), "selection", node.name)
            current = node
        elif node.target == add:
            left, right = node.args
            skip = left if right is current else right
            validate(current in node.args and skip in positions, "residual", node.name)
            start = positions[skip]
            branch = calls[start:]
            validate(branch and len({i for i, _ in branch}) == 1, "residual", node.name)
            calls[start:] = [(branch[0][0], dict(residual=[name for _, name in branch]))]
            current = node
        elif node.op == "output":
            validate(node.args == (current,), "output", node.name)
            break
        else:
            raise InputError("missing_semantics", node.name, str(node.target))
        positions[current] = len(calls)
    return [(None, name) for name in buffers.values()] + calls, sources


def _fold(calls, layers):
    network = []
    index = 0
    for layer, group in groupby(calls, itemgetter(0)):
        body = [op for _, op in group]
        if layer is None:
            network.extend(body)
            continue
        validate(layer == index, "layer_order", str(layer))
        if not index:
            network.append(dict(repeat="$layers", body=body))
        else:
            validate(network[-1] == dict(repeat="$layers", body=body), "layer_variant", str(layer))
        index += 1
    validate(index == layers, "layers", "network", index, layers)
    return network


def _parameters(module, graph):
    """Check owner shapes and trainability after accounting for stacked experts and matrix orientation."""
    actual = Counter((tuple(p.shape), p.requires_grad) for p in module.parameters())
    expected = Counter()
    transposed = {ref.spec.parameter.name for n in graph.calls if n.phase == "forward" and n.traits.get("matrix")
                  and not n.attrs.get("transpose_w") for ref in n.inputs.parameters() if len(ref.spec.shape) >= 2}
    for p in graph.parameters.values():
        shape, copies = p.shape, 1
        if p.category == "routed" and len(shape) == 3:
            copies, *shape = shape
        if p.name in transposed:
            shape = tuple(reversed(shape))
        expected[tuple(shape), not p.frozen] += copies
    validate(actual == expected, "parameter_coverage", "capture", actual - expected, expected - actual)


def capture_ir(factory, tensors=(), loss="cross_entropy", registry=None, *, library=BUILTINS, structural=False):
    """Trace a module factory on meta tensors and return a portable, static Model IR draft."""
    import torch
    from ..torch_capture import _blocked, _capture_lock

    try:
        blocks = public_blocks(library)
        with (_capture_lock, torch.device("meta"), patch.object(torch, "load", _blocked),
              patch.object(torch.serialization, "load", _blocked),
              patch.object(torch.nn.Module, "load_state_dict", _blocked),
              patch.object(torch.distributed, "init_process_group", _blocked)):
            module = factory().train()
            validate(all(p.is_meta for p in module.parameters()), "real_execution", "capture.parameters")
            validate(all(b.is_meta for b in module.buffers()), "real_execution", "capture.buffers")
            module.length = tensors[0].shape[0] if tensors else 4
            params = module.configuration()
            parallel = {"tp", "pp", "dp", "cp", "ep", "vpp", "rank", "world_size", "mapping", "placement"}
            validate(not parallel.intersection(params), "parallel_policy", "capture.configuration")
            calls, sources = _trace(module, blocks, params)
        network = _fold(calls, params["layers"])
        name, version = module.model_name, getattr(module, "model_version", "v1")
        validate_bundle_name(name, version)
        ir = dict(schema="ModelIR.v1", model=name, version=version,
                  loss=loss, config=params, network=network)
        if structural:
            return Compiler(ir, registry or default_registry(), blocks).build(structural=True)
        bundle = compile_ir(ir, registry or default_registry(), public=blocks)
        _parameters(module, bundle.graph)
        text = yaml.dump(ir, Dumper=_Dumper, sort_keys=False)
        return Draft(text, bundle, sources, dict(Counter(sources.values())))
    except InputError as exc:
        f = exc.failure
        return Failure("PENDING", f.reason, f.location, actual=f.actual, required=f.required)
    except (AttributeError, KeyError, IndexError, ValueError, TypeError, RuntimeError) as exc:
        return Failure("PENDING", "missing_semantics", "capture", actual=str(exc))
