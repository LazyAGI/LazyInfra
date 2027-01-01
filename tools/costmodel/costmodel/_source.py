"""Static, metadata-only translation of nn.Module source to Flow."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple

from . import native
from ._capacity import FLOW, OP, SLOT, Pos, parse_space
from .dsl import PARSER

_NAME = re.compile(PARSER.get_terminal("NAME").pattern.to_regexp())
_RESERVED = {"nn", "range", "self", "super", "_"}
# Neither base-class methods nor nn.Module's internal state can store layers.
_BASE = frozenset(
    [
        "training",
        "dump_patches",
        "call_super_init",
        "forward",
        "train",
        "eval",
        "apply",
        "modules",
        "named_modules",
        "children",
        "named_children",
        "parameters",
        "named_parameters",
        "buffers",
        "named_buffers",
        "zero_grad",
        "requires_grad_",
        "share_memory",
        "state_dict",
        "load_state_dict",
        "register_parameter",
        "register_buffer",
        "register_module",
        "add_module",
        "get_parameter",
        "get_buffer",
        "get_submodule",
        "set_submodule",
        "register_forward_hook",
        "register_forward_pre_hook",
        "register_backward_hook",
        "register_full_backward_hook",
        "register_full_backward_pre_hook",
        "register_state_dict_pre_hook",
        "register_state_dict_post_hook",
        "register_load_state_dict_pre_hook",
        "register_load_state_dict_post_hook",
        "extra_repr",
        "compile",
        "to",
        "to_empty",
        "cpu",
        "cuda",
        "xpu",
        "ipu",
        "mtia",
        "bfloat16",
        "double",
        "float",
        "half",
        "type",
        "_version",
        "_apply",
        "_modules",
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_compiled_call_impl",
        "_call_impl",
        "_wrapped_call_impl",
        "_slow_forward",
        "_get_name",
        "_named_members",
        "_save_to_state_dict",
        "_load_from_state_dict",
        "_register_state_dict_hook",
        "_register_load_state_dict_pre_hook",
        "_get_backward_hooks",
        "_get_backward_pre_hooks",
        "_maybe_warn_non_full_backward_hook",
        "_replicate_for_data_parallel",
    ]
)


def pos(node):
    return Pos(node.lineno, node.col_offset)


def snapshot(source, structure, budget):
    if not isinstance(structure, Mapping):
        raise TypeError("structure must be a mapping")
    params = {}
    budget.retain(1024 + len(structure) * 768)
    for name, value in structure.items():
        if not isinstance(name, str) or type(value) is not int:
            raise TypeError("structure requires string keys and integer values")
        if not 1 <= value < 2**63:
            raise ValueError(f"{name}: expected a positive 64-bit integer")
        budget.retain(4 * len(name))
        params[str.__str__(name)] = value
    chunks = []
    budget.retain(8192)
    with source.open("rb", buffering=8192) as stream:
        while True:
            budget.retain(65536 + 128)
            part = stream.read(65536)
            chunks.append(part)
            if len(part) < 65536:
                break
    budget.retain(128 + sum(map(len, chunks)))
    return b"".join(chunks), params


def parse_source(raw, source, budget):
    text = raw.decode("utf-8")
    nesting = operators = height = 0
    site = Pos(1, 0)
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.OP:
                operators += 1
                if token.string in "([{":
                    nesting += 1
                elif token.string in ")]}":
                    nesting -= 1
            elif token.type == tokenize.INDENT:
                nesting += 1
            elif token.type == tokenize.DEDENT:
                nesting -= 1
            elif token.type == tokenize.NEWLINE:
                operators = 0
            elif token.type == tokenize.NAME and token.string in (
                "not",
                "and",
                "or",
                "if",
                "else",
                "lambda",
            ):
                operators += 1
            if nesting + operators > height:
                height = nesting + operators
                line, col = token.start
                site = Pos(line, len(token.line[:col].encode()))
                budget.check_stack("parse", height, site)
        tree = ast.parse(text, filename=str(source), mode="exec")
    except tokenize.TokenError as exc:
        line, col = exc.args[1]
        raise SyntaxError(exc.args[0], (str(source), line, col + 1, None)) from exc
    except SyntaxError as exc:
        exc.filename = str(source)
        raise
    except RecursionError as exc:
        raise ValueError(f"{site}: source parser stack exceeded") from exc

    stack = [(tree, 1, site)]
    height = 0
    while stack:
        node, level, parent = stack.pop()
        here = pos(node) if hasattr(node, "lineno") else parent
        # ast.parse accepts bindings that Python rejects during compilation.
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            binding = node.name
        elif isinstance(node, ast.arg):
            binding = node.arg
        elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Store):
            binding = node.id if isinstance(node, ast.Name) else node.attr
        else:
            binding = None
        if binding == "__debug__":
            line = io.StringIO(text, newline=None).readlines()[here.line - 1]
            column = len(line.encode()[: here.column].decode()) + 1
            raise SyntaxError("cannot assign to __debug__", (str(source), here.line, column, line))
        if level > height:
            height, site = level, here
        stack.extend((child, level + 1, here) for child in ast.iter_child_nodes(node))
    budget.check_stack("source", height, site)
    return tree


def _unsupported(node, detail=None):
    raise NotImplementedError(f"{pos(node)}: unsupported {detail or type(node).__name__}")


def _body(node):
    body = node.body
    if body and ast.get_docstring(node, clean=False) is not None:
        return body[1:]
    return body


def _name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def _attribute(node, base, name=None):
    return (
        isinstance(node, ast.Attribute)
        and _name(node.value, base)
        and (name is None or node.attr == name)
    )


def _signature(method):
    args = method.args
    if (
        method.decorator_list
        or method.returns
        or getattr(method, "type_params", ())
        or args.vararg
        or args.kwarg
        or args.kwonlyargs
        or args.posonlyargs
        or args.defaults
        or any(arg.annotation for arg in args.args)
    ):
        _unsupported(method, "method signature")
    names = [arg.arg for arg in args.args]
    if (
        not names
        or names[0] != "self"
        or set(names[1:]) & _RESERVED
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"{pos(method)}: invalid or duplicate method parameters")
    if method.name == "forward" and len(names) != 2:
        _unsupported(method, "forward signature")
    return args.args[1:]


def _super(stmt):
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return False
    call = stmt.value
    if (
        call.args
        or call.keywords
        or not isinstance(call.func, ast.Attribute)
        or call.func.attr != "__init__"
    ):
        return False
    base = call.func.value
    return (
        isinstance(base, ast.Call)
        and _name(base.func, "super")
        and not base.args
        and not base.keywords
    )


def _scalar(node, *, param=True):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if not isinstance(node.operand, ast.Constant):
            _unsupported(node)
        node = node.operand
    if isinstance(node, ast.Constant):
        if type(node.value) is not int:
            raise TypeError(f"{pos(node)}: expected an integer")
    elif not (_attribute(node, "self") or (param and isinstance(node, ast.Name))):
        _unsupported(node, "structure expression")


def _constructor(stmt):
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and _attribute(stmt.targets[0], "self")
    ):
        _unsupported(stmt, "constructor statement")
    name = stmt.targets[0].attr
    if name in _BASE or (name.startswith("__") and name.endswith("__")):
        _unsupported(stmt, f"reserved module attribute {name}")
    rhs = stmt.value
    if not isinstance(rhs, ast.Call):
        _scalar(rhs)
        return
    if not (
        _attribute(rhs.func, "nn", "Linear")
        and len(rhs.args) == 2
        and len(rhs.keywords) == 1
        and rhs.keywords[0].arg == "bias"
        and isinstance(rhs.keywords[0].value, ast.Constant)
        and rhs.keywords[0].value.value is False
    ):
        _unsupported(rhs, "module constructor, expected nn.Linear(i, o, bias=False)")
    for arg in rhs.args:
        _scalar(arg)


def _expression(node):
    if isinstance(node, ast.Name):
        if node.id in _RESERVED:
            _unsupported(node, f"reserved name {node.id}")
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        _expression(node.left)
        _expression(node.right)
    elif (
        isinstance(node, ast.Call)
        and _attribute(node.func, "self")
        and len(node.args) == 1
        and not node.keywords
    ):
        _expression(node.args[0])
    else:
        _unsupported(node, "tensor expression")


def _forward(body):
    for stmt in body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            if stmt.targets[0].id in _RESERVED:
                _unsupported(stmt, "name shadowing")
            _expression(stmt.value)
        elif (
            isinstance(stmt, ast.For)
            and _name(stmt.target, "_")
            and not stmt.orelse
            and isinstance(stmt.iter, ast.Call)
            and _name(stmt.iter.func, "range")
            and len(stmt.iter.args) == 1
            and not stmt.iter.keywords
        ):
            _scalar(stmt.iter.args[0], param=False)
            _forward(stmt.body)
        else:
            _unsupported(stmt, "forward statement")


def _validate(tree):
    top = _body(tree)
    if not top:
        raise NotImplementedError("missing nn.Module")
    imp = top[0]
    if not (
        isinstance(imp, ast.ImportFrom)
        and not imp.level
        and imp.module == "torch"
        and len(imp.names) == 1
        and imp.names[0].name == "nn"
        and not imp.names[0].asname
    ):
        _unsupported(imp, "import")
    if len(top) == 1:
        _unsupported(imp, "missing module entry")
    cls = top[1]
    if (
        not isinstance(cls, ast.ClassDef)
        or len(cls.bases) != 1
        or not _attribute(cls.bases[0], "nn", "Module")
        or cls.keywords
        or cls.decorator_list
        or getattr(cls, "type_params", ())
    ):
        _unsupported(cls, "module definition")
    if len(top) > 2:
        _unsupported(top[2], "additional top-level statement")
    if cls.name in _RESERVED or not _NAME.fullmatch(cls.name) or cls.name in native.operators():
        raise ValueError(f"{pos(cls)}: invalid Flow name {cls.name}")
    methods = {}
    for method in _body(cls):
        if (
            not isinstance(method, ast.FunctionDef)
            or method.name not in ("__init__", "forward")
            or method.name in methods
        ):
            _unsupported(method, "class member")
        for node in ast.walk(method):
            if isinstance(node, ast.arg):
                name = node.arg
            elif isinstance(node, ast.Name):
                name = node.id
            elif isinstance(node, ast.Attribute):
                name = node.attr
            else:
                continue
            if name.startswith("__") and not name.endswith("__"):
                _unsupported(node, f"private name {name}")
        methods[method.name] = method
    if len(methods) != 2:
        _unsupported(cls, "missing __init__ or forward")
    init, forward = methods["__init__"], methods["forward"]
    params = _signature(init)
    (port,) = _signature(forward)
    if not _NAME.fullmatch(port.arg):
        raise ValueError(f"{pos(port)}: invalid Flow input name {port.arg}")
    assignments = _body(init)
    if assignments and _super(assignments[0]):
        assignments = assignments[1:]
    for stmt in assignments:
        _constructor(stmt)
    body = _body(forward)
    if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
        _unsupported(forward, "missing tensor return")
    _forward(body[:-1])
    _expression(body[-1].value)
    return cls.name, params, assignments, port, body


def _lookup(table, name, node):
    if name not in table:
        raise ValueError(f"{pos(node)}: undefined or incompatible {name}")
    return table[name]


def _positive(node, params, constants):
    if isinstance(node, ast.Name):
        value = _lookup(params, node.id, node)
    elif isinstance(node, ast.Attribute):
        value = _lookup(constants, node.attr, node)
    elif isinstance(node, ast.UnaryOp):
        value = -node.operand.value
    else:
        value = node.value
    if not 1 <= value < 2**63:
        raise ValueError(f"{pos(node)}: expected a positive 64-bit integer")
    return value


class Owner(NamedTuple):
    attr: str
    i: int
    o: int
    bias: bool
    site: Pos


@dataclass
class Model:
    name: str
    input: ast.arg
    body: list
    constants: dict = field(default_factory=dict)
    modules: dict = field(default_factory=dict)
    owners: list = field(default_factory=list)
    points: dict = field(default_factory=dict)


def inspect_module(tree, params):
    name, args, statements, port, body = _validate(tree)
    expected = {arg.arg for arg in args}
    if params.keys() != expected:
        raise ValueError(
            f"structure missing {sorted(expected - params.keys())}, "
            f"extra {sorted(params.keys() - expected)}"
        )
    model = Model(name, port, body)
    for stmt in statements:
        name, rhs = stmt.targets[0].attr, stmt.value
        if name in model.constants or name in model.modules:
            raise ValueError(f"{pos(stmt)}: duplicate attribute {name}")
        if isinstance(rhs, ast.Call):
            i, o = (_positive(e, params, model.constants) for e in rhs.args)
            model.modules[name] = len(model.owners)
            model.owners.append(Owner(name, i, o, False, pos(rhs)))
        elif isinstance(rhs, ast.Attribute) and rhs.attr in model.modules:
            model.modules[name] = model.modules[rhs.attr]
        else:
            model.constants[name] = _positive(rhs, params, model.constants)
    return model


class Cost(NamedTuple):
    E: int = 0  # interpretation visits
    H: int = 0  # root call lines
    N: int = 0
    F: int = 0
    C: int = 0


class Block(NamedTuple):
    name: str
    position: int
    owner: int


class Plan:
    def __init__(self, model, budget):
        self.model = model
        self.budget = budget
        self.times = {}
        self.blocks = {}
        self.names = set(native.operators()) | {model.name}
        self.serial = 0
        self.cost = self.statements(model.body)

    def _block(self, loop):
        stmt = loop.body[0]
        if (
            len(loop.body) != 1
            or not isinstance(stmt, ast.Assign)
            or not isinstance(stmt.value, ast.Call)
            or not _name(stmt.value.args[0], stmt.targets[0].id)
        ):
            return
        while True:
            name = "Block" if self.serial == 0 else f"Block{self.serial}"
            self.serial += 1
            if name not in self.names:
                break
        self.names.add(name)
        op = stmt.value.func
        owner = _lookup(self.model.modules, op.attr, op)
        self.blocks[loop] = Block(name, len(self.blocks) + 1, owner)

    def expression(self, node):
        if isinstance(node, ast.Name):
            return 1, 0
        if isinstance(node, ast.Call):
            visits, calls = self.expression(node.args[0])
            _lookup(self.model.modules, node.func.attr, node.func)
        else:
            visits, calls = self.expression(node.left)
            right, other = self.expression(node.right)
            visits += right
            calls += other
        self.model.points[node] = len(self.model.points)
        return visits + 1, calls + 1

    def statements(self, body, enclosing=None):
        total = Cost()
        for stmt in body:
            site = pos(stmt)
            times = 1
            if isinstance(stmt, ast.For):
                n = self.times[stmt] = _positive(stmt.iter.args[0], {}, self.model.constants)
                site = f"{site} repeat {n}"
                self._block(stmt)
                inner = self.statements(stmt.body, site)
                if stmt in self.blocks:
                    cost = Cost(inner.E + 2, 1, n, n, n * self.blocks[stmt].position)
                else:
                    total = total._replace(E=total.E + 1)
                    times = n
                    cost = inner._replace(E=inner.E + 1)
            else:
                visits, calls = self.expression(stmt.value)
                cost = Cost(visits + 1, calls, calls)
            limits = (
                self.budget.value_limits.visits - self.budget.spent,
                self.budget.operators,
                self.budget.operators,
                self.budget.flows,
                self.budget.comparisons,
            )
            for key, unit, used, limit in zip(Cost._fields, cost, total, limits):
                if unit and times > (limit - used) // unit:
                    if enclosing is not None:
                        site = f"{enclosing} at {site}"
                    raise ValueError(
                        f"{site}: {key} needs {times * unit}, available {limit - used}"
                    )
            total = Cost(*(a + times * b for a, b in zip(total, cost)))
        return total


def forecast(model, budget):
    plan = Plan(model, budget)
    cost = plan.cost
    budget.visit(cost.E, model.name)
    # Count before executing even the first iteration, including paths inside
    # compressed blocks. Temporaries can skip the input name at most once.
    wire = max(len(model.input.arg), len(str(cost.H)) + 1)
    block = max((len(b.name) for b in plan.blocks.values()), default=0)
    owner = len(str(len(model.owners)))
    row = 32 + 3 * wire + max(64 + owner, 27 + block)
    text = (
        64
        + len(model.name)
        + 2 * wire
        + cost.H * row
        + len(plan.blocks) * (144 + 2 * block + owner)
    )
    path = len(model.name) + max(6, block) + 32 + len(str(cost.H))
    paths = path * (cost.N + cost.F + 1)
    first = next(iter(plan.times), model.body[0])
    site = f"{model.name} {pos(first)}"
    if first in plan.times:
        site += f" repeat {plan.times[first]}"
    budget.check(paths, budget.paths, "path bytes", site)
    # The largest emitted operator is Linear. Include both dictionaries,
    # option and schema binding keys, resolved arguments and port copies.
    space = (
        parse_space(text)
        + cost.N * (OP + 128 * SLOT)
        + (cost.F + 1) * (FLOW + 32 * SLOT)
        + 16 * paths
    )
    try:
        budget.reserve(space)
    except native._HostLimit as exc:
        raise ValueError(f"{site} for {cost.N} operators and {cost.F} subflows: {exc}") from exc
    return plan, 8192 + 8 * text + 2048 * cost.H


class Port(NamedTuple):
    width: int | None
    declaration: Pos
    use: Pos | None = None
    constructor: Pos | None = None


class Frame(NamedTuple):
    parent: Frame | None
    loop: Pos
    index: int


class Origin(NamedTuple):
    point: int
    site: Pos
    frame: Frame | None
    owner: int | None
    constructor: Pos | None
    loop: Pos | None = None
    count: int = 1


class Value(NamedTuple):
    name: str
    width: int | None


class _FlowText(str):
    __slots__ = ("_hold",)

    def __new__(cls, raw, hold):
        text = str.__new__(cls, raw)
        object.__setattr__(text, "_hold", hold)
        return text

    def __setattr__(self, name, value):
        raise AttributeError(name)

    def __delattr__(self, name):
        raise AttributeError(name)


class _Records(dict):
    def __init__(self, hold):
        self.hold = hold


class Draft(NamedTuple):
    text: str
    ports: Mapping
    origins: Mapping
    expected: tuple
    size: int


class _Writer:
    def __init__(self, model, plan, hold):
        self.plan = plan
        self.model = model
        self.port = Port(None, pos(model.input))
        self.locals = {model.input.arg: Value(model.input.arg, None)}
        self.frame = None
        self.used = set()
        self.rows = []
        self.origins = _Records(hold)
        self.serial = 0
        self.descriptions = {}

    def agree(self, a, b, site):
        if a == b:
            return a
        if a is not None and b is not None:
            raise ValueError(f"{site}: incompatible widths {a} and {b}")
        k = b if a is None else a
        if self.port.width is None:
            self.port = Port(k, self.port.declaration, site.site, site.constructor)
        elif self.port.width != k:
            raise ValueError(f"{site}: expected {k}, input already constrained by {self.port}")
        return None

    def emit(self, inputs, step, width, origin):
        name = f"v{self.serial}"
        if name == self.model.input.arg:
            self.serial += 1
            name = f"v{self.serial}"
        self.serial += 1
        self.rows.append(f"    [{inputs}] -> {step} -> [{name}]")
        self.origins[len(self.rows)] = origin
        return Value(name, width)

    def linear(self, idx):
        return f"{self.descriptions[idx]},share:w{idx}>"

    def expression(self, node, loop=None):
        if isinstance(node, ast.Name):
            return _lookup(self.locals, node.id, node)
        point = self.model.points[node]
        if isinstance(node, ast.BinOp):
            left = self.expression(node.left)
            right = self.expression(node.right)
            site = Origin(point, pos(node), self.frame, None, None)
            width = self.agree(left.width, right.width, site)
            return self.emit(f"{left.name},{right.name}", "Add", width, site)
        arg = self.expression(node.args[0])
        idx = self.model.modules[node.func.attr]
        owner = self.model.owners[idx]
        self.used.add(idx)
        site = Origin(point, pos(node), self.frame, idx, owner.site)
        self.agree(arg.width, owner.i, site)
        if loop is None:
            step = self.linear(idx)
        else:
            times = self.plan.times[loop]
            site = site._replace(loop=pos(loop), count=times)
            if times > 1:
                self.agree(owner.o, owner.i, site)
            step = f"repeat {times} {self.plan.blocks[loop].name}"
        return self.emit(arg.name, step, owner.o, site)

    def statements(self, body):
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                self.locals[stmt.targets[0].id] = self.expression(stmt.value)
            elif stmt in self.plan.blocks:
                assign = stmt.body[0]
                self.locals[assign.targets[0].id] = self.expression(assign.value, stmt)
            else:
                parent = self.frame
                for index in range(self.plan.times[stmt]):
                    self.frame = Frame(parent, pos(stmt), index)
                    self.statements(stmt.body)
                self.frame = parent

    def render(self):
        shared = {}
        for idx, owner in enumerate(self.model.owners):
            key = owner.i, owner.o, owner.bias
            if key not in shared:
                shared[key] = f"Linear<out:{owner.o},bias:false"
            self.descriptions[idx] = shared[key]
        entry = self.model.input.arg
        output = "y0" if entry == "y" else "y"
        if self.plan.blocks:
            self.rows.append("layer " + ", ".join(b.name for b in self.plan.blocks.values()))
        self.rows.append(f"flow {self.model.name} [{entry}] -> [{output}] {{")
        self.statements(self.model.body[:-1])
        returned = self.expression(self.model.body[-1].value)
        for idx, owner in enumerate(self.model.owners):
            if idx not in self.used:
                raise ValueError(f"{owner.site}: uncalled module self.{owner.attr}")
        self.rows.extend((f"    {output} = {returned.name}", "}"))
        for loop, block in self.plan.blocks.items():
            call = loop.body[0].value
            self.rows.append(f"flow {block.name} [a] -> [b] {{")
            self.rows.append(f"    [a] -> {self.linear(block.owner)} -> [b]")
            self.origins[len(self.rows)] = Origin(
                self.model.points[call],
                pos(call),
                None,
                block.owner,
                self.model.owners[block.owner].site,
            )
            self.rows.append("}")
        return "\n".join(self.rows)


def translate(raw, source, params, budget):
    with budget.temporary(32768 + 1024 * len(raw)):
        model = inspect_module(parse_source(raw, source, budget), params)
        plan, temporary = forecast(model, budget)
        cost = plan.cost
        # Keep source maps alive independently of generation scratch space.
        records = budget.reserve(
            2048
            + len(model.input.arg)
            + 768 * (cost.H + len(plan.blocks))
            + 192 * min(cost.E, cost.H * len(plan.times))
        )
        with budget.temporary(temporary):
            writer = _Writer(model, plan, records)
            content = writer.render()
            text = _FlowText(content, budget.reserve(256 + len(content)))
            ports = _Records(records)
            ports[model.input.arg] = writer.port
            return Draft(
                text,
                MappingProxyType(ports),
                MappingProxyType(writer.origins),
                (cost.N, cost.F, cost.C),
                records.bytes + text._hold.bytes,
            )
