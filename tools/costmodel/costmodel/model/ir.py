"""ModelIR.v1 source and typed signature. Loading a signature never builds a graph."""
from copy import deepcopy
from functools import lru_cache
from itertools import product
from math import isfinite
from pathlib import Path

import yaml

from ..common.contracts import InputError, digest, dumps, freeze, validate, validate_count, validate_fields
from .graph import Extent, TensorSpec
from .model import BUILTINS, validate_bundle_name
from .routing import route_shape


class _Fields(dict):
    """Keep line numbers outside the data used for signatures."""


class _Loader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        validate(not self.check_event(yaml.AliasEvent), "yaml_alias", self.name)
        return super().compose_node(parent, index)


def _mapping(loader, node):
    fields = _Fields()
    fields.line = node.start_mark.line + 1
    for key, value in node.value:
        name = loader.construct_object(key)
        location = f"{loader.name}:{key.start_mark.line + 1}"
        validate(type(name) is str and name, "key", location, name)
        validate(name not in fields, "duplicate_key", location, name)
        fields[name] = loader.construct_object(value, deep=True)
    return fields


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _check(value):
    if isinstance(value, (list, _Fields)):
        for item in value.values() if isinstance(value, dict) else value:
            _check(item)
    else:
        validate(value is None or type(value) in (bool, int, str) or type(value) is float and isfinite(value),
                 "literal", "model.yaml", repr(value))


def check_fields(obj, required, optional=()):
    validate_fields(obj, "model.yaml", required.split(), optional.split() if optional else ())


def defaults(ir):
    return ir.get("defaults", {"kind": ir.get("bundle_name", ir["model"])})


def configuration(ir):
    return {**ir.get("config", {}), **ir.get("defaults", {}), **ir.get("bindings", ir.get("bind", {}))}


def model_structure(ir):
    """Expose the same bound dimensions to workload construction and graph metadata."""
    cfg = configuration(ir)
    result = {key: cfg[key] for key in ir.get("config", {})}
    for name, source in ir.get("sources", {}).items():
        if "when" not in source:
            result[name + "_sources"] = source["at"]
    return result


def shape(dims):
    return tuple(Extent(d[1:]) if isinstance(d, str) and d.startswith("$") else d for d in dims)


_SYMBOLS = {"tokens": ">=1", "supervised": "0..tokens"}


def _guards(ir, cfg):
    symbols = ir.get("symbols", _SYMBOLS)
    validate(isinstance(symbols, dict), "shape_guard", "symbols")
    for name, limits in symbols.items():
        if isinstance(limits, str):
            validate(limits == _SYMBOLS.get(name), "shape_guard", name, limits)
        else:
            lo, hi = limits
            validate_count(lo, name)
            if hi is not None:
                validate_count(hi, name, lo)
    if "max_seq_len" in cfg:
        maximum = validate_count(cfg["max_seq_len"], "max_seq_len", 1)
        lo, hi = symbols.get("length", (1, None))
        lo, hi = max(lo, 1), maximum if hi is None else min(hi, maximum)
        validate(lo <= hi, "shape_guard", "length", (lo, hi))
        return dict(symbols, length=(lo, hi))
    return symbols


def signature(ir):
    cfg = configuration(ir)
    result = dict(model=defaults(ir), loss=ir["loss"], symbols=_guards(ir, cfg))
    if "routing" in ir:
        count = cfg["layers"] if "layers" in cfg else cfg["num_hidden_layers"]
        dimensions = route_shape((cfg["experts"], cfg["choices"]), "routing")
        layers = dict.fromkeys(range(validate_count(count, "layers", 1)), dimensions)
        result["routing"] = dict(ir["routing"], layers=layers)
    if "inputs" in ir:
        result["inputs"] = tuple(TensorSpec(**dict(spec, shape=shape(spec["shape"]))) for spec in ir["inputs"])
    return freeze(result)


@lru_cache(32)
def _yaml(path, text):
    loader = None
    try:
        loader = _Loader(text)
        loader.name = str(path)
        value = loader.get_single_data()
        _check(value)
        validate(isinstance(value, dict), "structure", str(path))
        return value
    except (yaml.YAMLError, RecursionError) as exc:
        raise InputError("structure", str(path), str(exc)) from exc
    finally:
        if loader is not None:
            loader.dispose()


def _catalog(library):
    roots = dict.fromkeys([BUILTINS, Path(library).resolve()])
    return tuple((p, p.read_bytes()) for root in roots for p in sorted((root / "operators").glob("*.yaml")))


def _replace(step, changes):
    if not isinstance(step, dict) or step.get("call") not in changes:
        return step
    target = changes[step["call"]]
    if isinstance(target, str):
        return dict(step, call=target)
    check_fields(target, "call", "in attrs")
    return {**step, **target, "attrs": {**step.get("attrs", {}), **target.get("attrs", {})}}


@lru_cache(8)
def _blocks(files):
    declarations = {}
    for path, data in files:
        source = _yaml(path, data)
        check_fields(source, "blocks")
        for name, block in source["blocks"].items():
            validate(name not in declarations, "duplicate_block", str(path), name)
            declarations[name] = block
    mapping = "match requires config module tied"
    blocks = {}

    def resolve(name, stack=()):
        if name in blocks:
            return blocks[name]
        validate(name in declarations and name not in stack, "operator_mapping", name, stack)
        block = declarations[name]
        if "extends" not in block:
            check_fields(block, "in out body", "parameters composition defaults " + mapping)
        else:
            check_fields(block, "extends", "replace in " + mapping)
            base = resolve(block["extends"], (*stack, name))
            changes = block.get("replace", {})
            validate(changes.keys() <= {s.get("call") for s in base["body"] if isinstance(s, dict)},
                     "operator_mapping", name, changes)
            body = [_replace(step, changes) for step in base["body"]]
            block = {**base, "match": [], "body": body,
                     **{k: block[k] for k in ("in " + mapping).split() if k in block}}
            if "config" in block:
                block["config"] = {**base.get("config", {}), **block["config"]}
        blocks[name] = block
        return block

    for name in declarations:
        resolve(name)
    return blocks


def public_blocks(library=BUILTINS):
    return deepcopy(_blocks(_catalog(library)))


def parse(text, path):
    """Return an editable source without exposing the loader's cached objects."""
    return deepcopy(_manifest(path, text))


def _manifest(path, text, alias=None):
    if alias is not None:
        try:
            if _yaml(path, text).get("bundle_name") != alias:
                return None
        except (ValueError, TypeError):
            # A malformed document cannot declare an alias. Direct lookup reports it.
            return None
    return _parse(path, text, _catalog(path.parent.parent.parent))


def _variants(ir):
    """Enumerate only signatures. Bind the selected one before graph construction."""
    axes, cases = ir.get("matrix", []), ir.get("variants", [])
    validate(isinstance(axes, list) and isinstance(cases, list)
             and all(isinstance(axis, list) and axis for axis in axes), "variants", "model.yaml")
    for options in product(*axes) if axes or not cases else ():
        yield options
    for case in cases:
        yield (case,)


def _select(ir, options):
    if not options and "bind" not in ir:
        return ir
    model, bindings = {}, {}
    for option in options:
        check_fields(option, "model", "bind")
        for field, target in (("model", model), ("bind", bindings)):
            values = option.get(field, {})
            validate(isinstance(values, dict), "variants", field)
            for key in target.keys() & values.keys():
                validate(dumps(target[key]) == dumps(values[key]), "conflict", f"{field}.{key}")
            target.update(values)
    model = {**defaults(ir), **model}
    selected = dict(ir, defaults=model, bindings={**ir.get("bind", {}), **bindings})
    if "source_version" in model and "evidence" in ir:
        selected["evidence"] = dict(ir["evidence"], source_version=model["source_version"])
    return selected


@lru_cache(8)
def _parse(path, data, files):
    try:
        ir = _yaml(path, data)
        check_fields(ir, "schema model version loss network",
                     "defaults bundle_name config sources parameters blocks routing evidence roles "
                     "matrix variants bind symbols objective inputs trace")
        validate(ir["schema"] == "ModelIR.v1" and (ir["model"], ir["version"]) ==
                 (path.parent.parent.name, path.parent.name), "version", str(path))
        validate(isinstance(defaults(ir), dict) and isinstance(ir["network"], list), "structure", str(path))
        if "trace" in ir:
            check_fields(ir["evidence"], "source_version capture fingerprint")
            check_fields(ir["trace"], "objective gradients", "weight routes projections")
            validate(ir.get("inputs"), "inputs", str(path))
        elif "evidence" in ir:
            check_fields(ir["evidence"], "source source_version capture")
        name = ir.get("bundle_name", ir["model"])
        validate_bundle_name(name, ir["version"])
        variants = []
        for options in _variants(ir):
            selected = _select(ir, options)
            variants.append(dict(signature=dumps(signature(selected)), ir=selected))
        validate(variants and len({v["signature"] for v in variants}) == len(variants), "variants", str(path))
        blocks = _blocks(files)
        return dict(name=ir["model"], version=ir["version"], schema="ModelBundle.v2", bundle_name=name,
                    defaults=defaults(ir), variants=variants, ir=ir, blocks=blocks, key=digest((ir, blocks)))
    except InputError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        raise InputError("structure", str(path), str(exc)) from exc


def manifest(path: Path):
    return parse(path.read_bytes(), path)
