"""Build a static instance tree and port-level dependencies. No tensor execution."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import count
from pathlib import Path

from lark import Lark, Transformer, v_args
from lark.exceptions import VisitError

from costmodel import native

GRAMMAR = Path(__file__).with_name("flow.lark")
PARSER = Lark.open(GRAMMAR, parser="lalr", propagate_positions=True)
MISSING = object()
TENSOR = object()
ABSENT = object()
_storage = ContextVar("flow_workspace", default=None)


@contextmanager
def _workspace(storage):
    """Retain reservations while a graph, its program or a failure survives."""
    token = _storage.set(storage)
    try:
        yield
    except BaseException as error:
        pending, seen = [error], set()
        while pending:
            exc = pending.pop()
            if exc is None or id(exc) in seen:
                continue
            seen.add(id(exc))
            exc.__dict__.setdefault("_flow_storage", []).append(storage)
            pending.extend((exc.__cause__, exc.__context__))
        raise
    finally:
        _storage.reset(token)


@dataclass(frozen=True)
class Ref:
    name: str


class EnumValue(str):
    """A bare Flow identifier, distinct from a quoted string."""


@dataclass(frozen=True)
class OwnerRef:
    alias: str
    slot: str


class Signature:
    """Keep lexical types until the C++ Schema has validated this call."""

    def __init__(self, name):
        self.schema = native.schema(name)
        self.inputs = self.schema.inputs
        self.n_in = len(self.inputs)
        self.n_out = len(self.schema.outputs)
        self.optional = self.schema.optional
        self.options = self.schema.options
        self.bound = {}

    def bind(self, options, deferred=()):
        args, pending = {}, []
        for key, v in options.items():
            if isinstance(v, deferred):
                pending.append(key)
                continue
            rule = self.options.get(key)
            if isinstance(v, OwnerRef):
                v = {"owner": v.alias, "slot": v.slot}
            elif isinstance(v, str) and isinstance(v, EnumValue) != (
                isinstance(rule, list) or key == "share"
            ):
                raise ValueError(f"invalid literal for {key}")
            args[key] = v
        if pending:
            self.schema.bind(args, pending)
            return
        key = tuple((k, type(v), v) for k, v in options.items())
        if key not in self.bound:
            self.bound[key] = self.schema.bind(args)
        return {k: v.copy() if isinstance(v, dict) else v for k, v in self.bound[key].items()}


@dataclass(frozen=True)
class NodeSyntax:
    name: str
    alias: str | None
    options: dict
    line: int


@dataclass
class Flow:
    name: str
    params: dict
    inputs: dict
    outputs: dict
    statements: list


@dataclass(frozen=True)
class Formal:
    choices: tuple
    default: object

    def check(self, path, value):
        if value is MISSING:
            raise ValueError(f"{path}: missing argument")
        if self.choices and (type(value) is not type(self.choices[0]) or value not in self.choices):
            raise ValueError(f"{path}: expected one of {self.choices}, got {value!r}")
        if self.default is not MISSING and type(value) is not type(self.default):
            raise ValueError(f"{path}: inconsistent template type")
        return value


@dataclass
class Record:
    name: str
    fields: dict  # field name -> optional

    def construct(self, path, values):
        if not values and all(self.fields.values()):
            values = [None] * len(self.fields)
        arity(f"{path} {self.name}", values, len(self.fields))
        record = {"$record": self.name}
        for (name, optional), value in zip(self.fields.items(), values):
            if isinstance(value, dict) or (value is None and not optional):
                raise ValueError(f"{path}: invalid tensor for {self.name}.{name}")
            record[name] = value
        return record


def unique(pairs, what):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate {what}: {key}")
        result[key] = value
    return result


@v_args(inline=True)
class Syntax(Transformer):
    def NAME(self, token):
        return str(token)

    def number(self, token):
        return float(token) if any(c in token for c in ".Ee") else int(token)

    def string(self, token):
        return json.loads(token)

    def true(self):
        return True

    def false(self):
        return False

    def enum(self, name):
        return EnumValue(name)

    def reference(self, name):
        return Ref(name)

    def required_field(self, name):
        return name, False

    def optional_field(self, name):
        return name, True

    def record_def(self, name, *fields):
        return Record(name, unique(fields, "record field"))

    def port(self, name, record=None):
        return name, record

    def signature(self, *ports):
        return list(ports)

    def wire(self, *parts):
        return ".".join(parts)

    def ports(self, *names):
        return list(names)

    lanes = ports

    def domain(self, *values):
        if len(set(values)) != len(values) or len({type(v) for v in values}) != 1:
            raise ValueError("a domain needs distinct literals of a single type")
        return values

    def formal(self, name, choices=(), default=MISSING):
        if not isinstance(choices, tuple):
            default, choices = choices, ()
        formal = Formal(choices, default)
        if default is not MISSING:
            formal.check(name, default)
        return name, formal

    def formals(self, *pairs):
        return unique(pairs, "formal")

    def option(self, key, value):
        return key, value

    def options(self, *pairs):
        return unique(pairs, "option")

    @v_args(meta=True, inline=True)
    def node(self, meta, *parts):
        args = parts[-1] if isinstance(parts[-1], dict) else {}
        ids = parts[:-1] if args else parts
        return NodeSyntax(ids[-1], ids[0] if len(ids) == 2 else None, args, meta.line)

    def repeat(self, times, node):
        return times, node

    def pipeline(self, *parts):
        return "pipeline", parts[0], parts[1:-1], parts[-1]

    def simd(self, inputs, node, outputs):
        return "simd", inputs, [node], outputs

    def construct(self, target, name, *values):
        return "construct", values, name, [target]

    def flow(self, name, *parts):
        if isinstance(parts[0], dict):
            params, inputs, outputs, *body = parts
        else:
            params = {}
            inputs, outputs, *body = parts
        return Flow(name, params, unique(inputs, "input port"), unique(outputs, "output port"), body)

    def alias(self, name, source):
        return "alias", [source], None, [name]

    def absent(self, name):
        return "absent", [], None, [name]

    def param_ref(self, alias, slot):
        return OwnerRef(alias, slot)

    def term(self, ref, value):
        return ref, value

    def requirement(self, *terms):
        return "require", [], terms, []

    def exports(self, *names):
        return list(names)

    def arm(self, *items):
        index = next(i for i, x in enumerate(items) if isinstance(x, tuple))
        return items[:index], items[index:]

    def choice(self, ref, exports, *arms):
        return "match", [], (ref, arms), exports

    def communication(self, role, kind, axis, *stages):
        return tuple(tuple(s) for s in native.communication_rules(role, kind, axis, stages))

    def layers(self, *names):
        return list(names)

    def start(self, *definitions):
        policies = [p for d in definitions if isinstance(d, tuple) for p in d]
        layers = [name for d in definitions if isinstance(d, list) for name in d]
        if len(set(layers)) != len(layers):
            raise ValueError("duplicate layer declaration")
        if len(set(policies)) != len(policies):
            raise ValueError("duplicate communication declaration")
        return (
            unique(((d.name, d) for d in definitions if isinstance(d, (Record, Flow))), "definition"),
            policies,
            layers,
        )


def resolve(value, env, path):
    if not isinstance(value, Ref):
        return value
    if value.name not in env:
        raise ValueError(f"{path}: undefined template parameter $" + value.name)
    return env[value.name]


def arity(path, values, expected):
    if len(values) != expected:
        raise ValueError(f"{path}: expected {expected} ports, got {len(values)}")


def bind(flow, actual, path):
    extra = actual.keys() - flow.params.keys()
    if extra:
        raise ValueError(f"{path}: unknown arguments {sorted(extra)}")
    return {
        name: formal.check(f"{path} parameter {name}", actual.get(name, formal.default))
        for name, formal in flow.params.items()
    }


def record_type(value):
    return value["$record"] if isinstance(value, dict) else None


def check_signature(path, ports, sources):
    arity(path, sources, len(ports))
    for (name, expected), value in zip(ports.items(), sources):
        if value is None or (expected and record_type(value) != expected):
            raise ValueError(f"{path}.{name}: expected {expected or 'a bound value'}")


def read(path, wires, name):
    base, _, field = name.partition(".")
    if base not in wires:
        raise ValueError(f"{path}: unbound variable {base}")
    value = wires[base]
    if not field:
        return value
    if not isinstance(value, dict) or field not in value:
        raise ValueError(f"{path}: unknown field {name}")
    return value[field]


def _options(step, env, path, named):
    args = {k: resolve(v, env, path) for k, v in step.options.items()}
    for key, v in step.options.items():
        if isinstance(v, OwnerRef):
            if key != "share" or v.alias not in named:
                raise ValueError(f"{path}: unknown local parameter owner {v}")
            args[key] = OwnerRef(named[v.alias], v.slot)
    return args


class _Program(dict):
    __slots__ = ("_storage",)


class Graph:
    def __init__(self, definitions, policies=(), layers=()):
        self._storage = _storage.get()
        operators = native.operators()
        clashes = definitions.keys() & operators
        if clashes:
            raise ValueError(f"Op/Flow/record name collision: {sorted(clashes)}")
        self.definitions = {k: d for k, d in definitions.items() if isinstance(d, Flow)}
        self.records = {k: d for k, d in definitions.items() if isinstance(d, Record)}
        if not self.definitions:
            raise ValueError("missing entry flow")
        for flow in self.definitions.values():
            for kind in (*flow.inputs.values(), *flow.outputs.values()):
                if kind and kind not in self.records:
                    raise ValueError(f"{flow.name}: unknown record {kind}")
        self.flows = {}
        self.ops = []
        self.operators = set(operators)
        self.signatures = {}
        self.policies = policies
        self.layers = layers

    def signature(self, name):
        if name not in self.operators:
            return None
        if name not in self.signatures:
            self.signatures[name] = Signature(name)
        return self.signatures[name]

    def call(self, step, path, sources, env, stack, named):
        args = _options(step, env, path, named)
        if step.name in self.definitions:
            return self.expand(self.definitions[step.name], path, sources, args, stack)
        op = self.signature(step.name)
        if op is None:
            raise ValueError(f"{path} line {step.line}: unknown Op/Flow {step.name}")
        try:
            attrs = op.bind(args)
            arity(path, sources, op.n_in)
            for i, src in enumerate(sources):
                if (src is None and i not in op.optional) or record_type(src):
                    raise ValueError(f"{path}.{op.inputs[i]} needs a present tensor")
        except ValueError as exc:
            raise ValueError(f"{path} line {step.line}: {exc}") from exc
        self.ops.append(
            {"path": path, "op": step.name, "line": step.line, "args": attrs, "inputs": sources}
        )
        return [f"{path}:{i}" for i in range(op.n_out)]

    def expand(self, flow, path, sources, args, stack):
        if flow.name in stack:
            raise ValueError(f"{path}: recursive flow {flow.name}")
        stack = (*stack, flow.name)
        check_signature(path, flow.inputs, sources)
        env = bind(flow, args, path)
        wires = dict(zip(flow.inputs, sources))
        children, aliases, named = [], {}, {}
        parent = path.rpartition("/")[0]
        scope = path if not parent or flow.name in self.layers else self.flows[parent]["layer"]
        self.flows[path] = {
            "layer": scope,
            "flow": flow.name,
            "args": {
                k: {"owner": v.alias, "slot": v.slot} if isinstance(v, OwnerRef) else v
                for k, v in env.items()
            },
            "inputs": sources,
            "children": children,
            "wires": wires,
        }
        serial = count()

        def invoke(step, inputs, times=None, mapped=False):
            if step.alias:
                if step.alias in aliases:
                    raise ValueError(
                        f"{path}: duplicate alias {step.alias} on lines {aliases[step.alias]} and {step.line}"
                    )
                aliases[step.alias] = step.line
            stem = step.alias or f"{step.name}#{next(serial)}"
            n = 1 if times is None else resolve(times, env, path)
            if type(n) is not int or n < 1:
                raise ValueError(f"{path} line {step.line}: expected positive repeat count")
            results = []
            for i in range(n):
                child = f"{path}/{stem}" + (f"[{i}]" if times is not None else "")
                children.append(child)
                src = [inputs[i]] if mapped else inputs
                dst = self.call(step, child, src, env, stack, named)
                if mapped:
                    arity(child, dst, 1)
                    results.extend(dst)
                else:
                    if times is not None:
                        arity(child, dst, len(src))
                        if list(map(record_type, src)) != list(map(record_type, dst)):
                            raise ValueError(f"{child}: repeat changes port types")
                    inputs = dst
            if step.alias and times is None:
                named[step.alias] = child
            return results if mapped else inputs

        def expand_body(body):
            nonlocal wires, named
            for kind, start, steps, end in body:
                refs = [read(path, wires, name) for name in start]
                if kind == "require":
                    if not any(equal(resolve(ref, env, path), val) for ref, val in steps):
                        raise ValueError(f"{path}: require failed {steps} with {env}")
                    continue
                if kind == "match":
                    ref, arms = steps
                    actual = resolve(ref, env, path)
                    selected = next(
                        block for values, block in arms if any(equal(actual, v) for v in values)
                    )
                    outer, names = wires, named
                    wires, named = dict(outer), dict(names)
                    expand_body(selected)
                    refs = [read(path, wires, name) for name in end]
                    wires, named = outer, names
                elif kind == "absent":
                    refs = [None]
                elif kind == "alias":
                    pass
                elif kind == "construct":
                    if steps not in self.records:
                        raise ValueError(f"{path}: unknown record {steps}")
                    refs = [self.records[steps].construct(path, refs)]
                elif kind == "simd":
                    arity(path, end, len(start))
                    refs = invoke(steps[0], refs, len(start), mapped=True)
                else:
                    for step in steps:
                        if isinstance(step, tuple):
                            times, call = step
                            refs = invoke(call, refs, times)
                        else:
                            refs = invoke(step, refs)
                arity(f"{path} -> {end}", refs, len(end))
                for name, ref in zip(end, refs):
                    if "." in name or name in wires:
                        raise ValueError(f"{path}: invalid assignment to {name}")
                    wires[name] = ref

        try:
            expand_body(flow.statements)
        finally:
            # Break recursive closure cycles, including on exceptional exits.
            expand_body = None
        outputs = [read(path, wires, name) for name in flow.outputs]
        check_signature(path, flow.outputs, outputs)
        self.flows[path]["outputs"] = outputs
        return outputs

    def build(self, arguments):
        root = next(iter(self.definitions.values()))
        sources, inputs = [], []
        for name, kind in root.inputs.items():
            if kind:
                record = self.records[kind]
                fields = [f"@{name}.{key}" for key in record.fields]
                sources.append(record.construct(root.name, fields))
                inputs.extend(fields)
            else:
                sources.append(f"@{name}")
                inputs.append(f"@{name}")
        outputs = self.expand(root, root.name, sources, arguments, ())
        program = {
            "entry": root.name,
            "inputs": inputs,
            "outputs": dict(zip(root.outputs, outputs)),
            "records": {k: d.fields for k, d in self.records.items()},
            "flows": self.flows,
            "communications": self.policies,
            "operators": self.ops,
        }
        if self._storage is None:
            return program
        owned = _Program(program)
        owned._storage = self._storage
        return owned


def equal(x, y):
    return type(x) is type(y) and x == y


def validate(graph):
    """Check all arms before specializing. Optional field presence is instance-specific."""
    if set(graph.layers) - graph.definitions.keys():
        raise ValueError("unknown layer declaration")
    reachable, active = set(), set()
    output_types = {}

    def visit(name):
        if name in active:
            raise ValueError(f"recursive flow {name}")
        if name in reachable:
            return
        active.add(name)
        flow = graph.definitions[name]

        def formal(ref):
            if ref.name not in flow.params:
                raise ValueError(f"{name}: undefined template ${ref.name}")
            return flow.params[ref.name]

        def param_type(value):
            if not isinstance(value, Ref):
                return type(value)
            param = formal(value)
            sample = param.choices[0] if param.choices else param.default
            return None if sample is MISSING else type(sample)

        def check_body(body, scope, aliases):
            def lookup(wire):
                base, _, field = wire.partition(".")
                if base not in scope:
                    raise ValueError(f"{name}: unbound {wire}")
                kind = scope[base]
                if field and (
                    kind in (TENSOR, ABSENT) or kind in graph.records and field not in graph.records[kind].fields
                ):
                    raise ValueError(f"{name}: unknown field {wire}")
                return TENSOR if field else kind

            for kind, start, steps, end in body:
                refs = [lookup(w) for w in start]
                if kind == "require":
                    for ref, val in steps:
                        formal(ref).check(name, val)
                    continue
                if kind == "match":
                    ref, arms = steps
                    f = formal(ref)
                    domain = f.choices or ((True, False) if type(f.default) is bool else ())
                    seen = set()
                    branches, local_names = [], {}
                    for labels, block in arms:
                        for value in labels:
                            if not any(equal(value, v) for v in domain) or value in seen:
                                raise ValueError(f"{name}: duplicate or invalid arm {value}")
                            seen.add(value)
                        inside = scope.copy()
                        inner = aliases.copy()
                        check_body(block, inside, inner)
                        for alias in inner.keys() - aliases.keys():
                            local_names.setdefault(alias, (inner[alias][0], False))
                        if not set(end) <= inside.keys() - scope.keys():
                            raise ValueError(f"{name}: missing branch output {end}")
                        branches.append([inside[x] for x in end])
                    # Branch aliases occupy instance paths, but do not escape as owners.
                    aliases.update(local_names)
                    if seen != set(domain):
                        raise ValueError(f"{name}: incomplete match")
                    refs = []
                    for col in zip(*branches):
                        types = set(col) - {None, ABSENT}
                        if len(types) > 1:
                            raise ValueError(f"{name}: inconsistent branch outputs")
                        refs.append(ABSENT if all(t is ABSENT for t in col) else next(iter(types), None))
                elif kind == "absent":
                    refs = [ABSENT]
                elif kind == "construct":
                    record = graph.records.get(steps)
                    if not record or any(r in graph.records for r in refs):
                        raise ValueError(f"{name}: invalid record {steps}")
                    record.construct(name, [None if t is ABSENT else "ref" for t in refs])
                    refs = [steps]
                elif kind in ("pipeline", "simd"):
                    for step in steps:
                        repeated = isinstance(step, tuple)
                        if repeated:
                            count_value, step = step
                            if isinstance(count_value, Ref):
                                if param_type(count_value) not in (None, int):
                                    raise ValueError(f"{name} line {step.line}: repeat needs an integer")
                            elif count_value < 1:
                                raise ValueError(f"{name}: invalid repeat")
                        if step.alias in aliases:
                            first, _ = aliases[step.alias]
                            raise ValueError(
                                f"{name}: duplicate instance alias {step.alias} on lines {first} and {step.line}"
                            )
                        for key, value in step.options.items():
                            if isinstance(value, Ref):
                                formal(value)
                            elif isinstance(value, OwnerRef) and (
                                key != "share" or value.alias not in aliases or not aliases[value.alias][1]
                            ):
                                raise ValueError(f"{name}: invalid parameter owner")
                        if step.alias:
                            aliases[step.alias] = (step.line, not repeated and kind != "simd")
                        optional = ()
                        where = f"{name} line {step.line} {step.name}"
                        if step.name in graph.definitions:
                            sub = graph.definitions[step.name]
                            visit(step.name)
                            ins = list(sub.inputs.values())
                            outs = output_types[step.name].copy()
                            for key, f in sub.params.items():
                                val = step.options.get(key, f.default)
                                if isinstance(val, Ref):
                                    expected = param_type(f.choices[0] if f.choices else f.default)
                                    if (f.default is not MISSING or f.choices) and param_type(val) not in (
                                        None, expected
                                    ):
                                        raise ValueError(f"{where}: invalid type for {key}")
                                else:
                                    f.check(where, val)
                            if step.options.keys() - sub.params.keys():
                                raise ValueError(f"{name}: unknown flow option")
                        else:
                            op = graph.signature(step.name)
                            if not op:
                                raise ValueError(f"{name}:{step.line}: unknown {step.name}")
                            try:
                                op.bind(step.options, deferred=Ref)
                                for key, value in step.options.items():
                                    if not isinstance(value, Ref):
                                        continue
                                    rule = op.options[key]
                                    expected = int if rule is None else type(rule)
                                    if expected in (bool, int) and param_type(value) not in (None, expected):
                                        raise ValueError(f"invalid type for {key}")
                            except ValueError as exc:
                                raise ValueError(f"{where}: {exc}") from exc
                            optional = op.optional
                            ins = [TENSOR] * op.n_in
                            outs = [TENSOR] * op.n_out
                        if kind == "simd":
                            if len(ins) != 1 or len(outs) != 1:
                                raise ValueError(f"{name}: lane arity")
                            ins *= len(refs)
                            outs *= len(refs)
                        arity(name, refs, len(ins))
                        for i, (actual, expected) in enumerate(zip(refs, ins)):
                            if actual is ABSENT:
                                if (0 if kind == "simd" else i) not in optional:
                                    raise ValueError(f"{where}: missing required tensor")
                                continue
                            if actual and expected and actual != expected:
                                raise ValueError(f"{name}: port type conflict at {step.name}")
                        if repeated:
                            arity(name, outs, len(refs))
                            if any(a and b and a != b for a, b in zip(refs, outs)):
                                raise ValueError(f"{where}: repeat changes port types")
                        refs = outs
                arity(name, refs, len(end))
                for key, typ in zip(end, refs):
                    if key in scope or "." in key:
                        raise ValueError(f"{name}: invalid assignment {key}")
                    scope[key] = typ

        scope = flow.inputs.copy()
        if name == next(iter(graph.definitions)):
            scope = {k: kind or TENSOR for k, kind in scope.items()}
        try:
            check_body(flow.statements, scope, {})
        finally:
            check_body = None
        for port, expected in flow.outputs.items():
            if port not in scope or scope[port] is ABSENT or expected and scope[port] and expected != scope[port]:
                raise ValueError(f"{name}: invalid output {port}")
        output_types[name] = [declared or scope[k] for k, declared in flow.outputs.items()]
        active.remove(name)
        reachable.add(name)

    try:
        visit(next(iter(graph.definitions)))
    finally:
        visit = None
    if graph.definitions.keys() - reachable:
        raise ValueError(f"unreachable flows {graph.definitions.keys() - reachable}")


def _transform(tree):
    try:
        return Graph(*Syntax().transform(tree))
    except VisitError as exc:
        raise exc.orig_exc from exc


def _root_arguments(graph, arguments):
    root = next(iter(graph.definitions.values()))
    arguments = dict(arguments or {})
    for key, formal in root.params.items():
        declared = formal.choices[0] if formal.choices else formal.default
        if isinstance(declared, EnumValue) and type(arguments.get(key)) is str:
            arguments[key] = EnumValue(arguments[key])
    return root, arguments


def expand(text, arguments, *, by_path=False):
    graph = _transform(PARSER.parse(text))
    validate(graph)
    root, arguments = _root_arguments(graph, arguments)
    program = graph.build(arguments)
    if by_path:
        for call in graph.ops:
            call["outputs"] = graph.signatures[call["op"]].n_out
        program["operators"] = {call.pop("path"): call for call in graph.ops}
    else:
        program["exports"] = list(root.outputs)
    return program


def parse(text, **arguments):
    """Return the path-indexed DSL view used by Python callers."""
    return expand(text, arguments, by_path=True)
