"""Bound Flow expansion before constructing any instances or allocating call arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from lark import Tree

from . import dsl, native
from ._capacity import FLOW, OP, SLOT, STATEMENT, STRING, Budget, Pos, parse_space
from .common.snapshot import _utf8, inspect_values, typed

workspace = dsl._workspace

# Beyond the ordinary wire read, record construction calls arity, require
# runs a generator and match nests two generators before entering an arm.
_EXTRA_FRAMES = {"construct": 1, "require": 1, "match": 2}


def current_rules():
    # This process owns one append-only Registry. add() rejects replacements,
    # so its size uniquely identifies the registered definitions at any point.
    return "flow-2", "source-1", "counter-1", len(native.operators())


class Counts(NamedTuple):
    key: tuple
    N: int
    F: int
    C: int
    P: int
    M: int
    bytes: int
    visits: int
    scans: int
    stack: tuple
    site: str
    defaults: int
    static: int
    dynamic: int
    hold: object


def _width(value):
    if isinstance(value, str):
        return _utf8(value)
    if type(value) is int:
        return (value.bit_length() + 7) // 8
    return 8


class _Domain:
    def __init__(self, formal):
        self.formal = formal
        self.choices = formal.choices or ((True, False) if type(formal.default) is bool else ())
        self.index = {(type(v), v): i for i, v in enumerate(self.choices, 1)}
        self.width = max((_width(v) for v in self.choices), default=0)

    def probe(self, value, *, label=False):
        if not label and (
            value is dsl.MISSING
            or not self.formal.choices
            or type(value) is not type(self.choices[0])
        ):
            return 0
        return self.index.get((type(value), value), len(self.choices))


class _Guard:
    def __init__(self, tree, budget):
        self.budget = budget
        self.height = self.defaults = self.static = self.static_work = 0
        self.tree_site = Pos(1, 0)
        self.domains = {}
        self.storage = 0
        self.visits = 0
        stack = [(tree, 1)]
        while stack:
            node, level = stack.pop()
            self.visits += 1
            if not isinstance(node, Tree):
                continue
            if level > self.height:
                self.height = level
                self.tree_site = Pos(node.meta.line, node.meta.column - 1)
            if node.data == "formal" and len(node.children) == 3:
                domain = node.children[1]
                self.defaults += len(domain.children)
                literals = [node.children[2], *domain.children]
                widest = max(
                    _utf8(child.children[0]) if child.children else 1 for child in literals
                )
                self.visits += widest * len(domain.children)
            stack.extend((child, level + 1) for child in node.children)
        budget.check_stack("transform", self.height, self.tree_site)
        budget.scan(self.defaults, "Syntax.formal")
        budget.visit(self.visits, self.tree_site)

    def _probe(self, formal, value, label=False):
        if formal is None or isinstance(value, dsl.Ref):
            return
        domain = self.domains[id(formal)]
        scans = domain.probe(value, label=label)
        self.static += scans
        self.static_work += 1 + scans * max(domain.width, _width(value))

    def bind_work(self, flow, args):
        scans = work = 0
        for name, formal in flow.params.items():
            domain = self.domains[id(formal)]
            value = args.get(name, formal.default)
            count = domain.probe(value)
            scans += count
            work += 1 + count * max(domain.width, _width(value))
        return scans, work

    def _inspect_body(self, graph, flow, outgoing):
        # Each arm copies the same entry scope. Merge its new path names into
        # the enclosing scope for later statements, leaving sibling arms alone.
        stack = [(iter(flow.statements), len(flow.inputs), 0, 0)]
        aliases = []
        nesting = 0
        while stack:
            statements, wires, depth, inherited = stack[-1]
            if len(aliases) == depth:
                aliases.append(set())
            stmt = next(statements, None)
            if stmt is None:
                stack.pop()
                local = aliases.pop()
                if aliases:
                    aliases[-1].update(local)
                continue
            kind, _, steps, end = stmt
            nesting = max(nesting, depth)
            stack[-1] = statements, wires + len(end), depth, inherited
            if kind == "match":
                ref, arms = steps
                visible = inherited + len(aliases[-1])
                formal = flow.params.get(ref.name)
                for labels, _ in arms:
                    for value in labels:
                        self._probe(formal, value, label=True)
                    self.storage += SLOT * (wires + visible + 2 * len(end))
                stack.extend(
                    (iter(block), wires, depth + 1, visible) for _, block in reversed(arms)
                )
            elif kind == "require":
                for ref, value in steps:
                    self._probe(flow.params.get(ref.name), value)
            elif kind == "construct" and steps in graph.records:
                self.storage += SLOT * len(graph.records[steps].fields)
            elif kind in ("pipeline", "simd"):
                for step in steps:
                    op = step[1] if isinstance(step, tuple) else step
                    if op.alias:
                        aliases[-1].add(op.alias)
                    sub = graph.definitions.get(op.name)
                    if sub is None:
                        self.storage += OP + SLOT * len(op.options)
                        continue
                    outgoing.append((op.name, depth, Pos(op.line, 0)))
                    self.storage += SLOT * (len(sub.inputs) + len(sub.outputs) + len(sub.params))
                    self.budget.check(
                        self.storage, self.budget.value_limits.copy_bytes, "static bytes", op.line
                    )
                    for key, formal in sub.params.items():
                        self._probe(formal, op.options.get(key, formal.default))
        return nesting

    def inspect_calls(self, graph):
        for flow in graph.definitions.values():
            for formal in flow.params.values():
                self.domains[id(formal)] = _Domain(formal)
        edges = {name: [] for name in graph.definitions}
        depths = {
            name: self._inspect_body(graph, flow, edges[name])
            for name, flow in graph.definitions.items()
        }
        root = next(iter(graph.definitions))
        frames = {name: (2 + depth, self.tree_site) for name, depth in depths.items()}
        done, active = set(), {root}
        stack = [(root, iter(edges[root]))]
        while stack:
            name, outgoing = stack[-1]
            edge = next(outgoing, None)
            if edge:
                child = edge[0]
                if child in active:
                    raise ValueError(f"recursive flow {child}")
                if child not in done:
                    active.add(child)
                    stack.append((child, iter(edges[child])))
                continue
            for child, depth, site in edges[name]:
                required, deepest = frames[child]
                required += 2 + depth
                if required > frames[name][0]:
                    frames[name] = (required, deepest if edges[child] else site)
            active.remove(name)
            done.add(name)
            stack.pop()
        self.frames, self.flow_site = frames[root]
        self.budget.check_stack("validate", self.frames, self.flow_site)
        self.budget.scan(self.static, "validate")
        self.budget.visit(self.static_work + self.storage // SLOT, "validate")
        self.budget.retain(self.storage)


@dataclass
class _Summary:
    N: int = 0
    G: int = 1
    C: int = 0
    P: int = 0
    M: int = 0
    depth_sum: int = 0
    frames: int = 0
    site: str = ""
    scans: int = 0
    visits: int = 0
    storage: int = 0
    path_copies: int = 0

    def group(self, child, stem, n, indexed, probes, layout, budget, site):
        # Bound the multiplier first. All remaining products fit the fixed
        # integer workspace reserved for this call site.
        if type(n) is not int or not 0 < n < 2**64:
            raise ValueError(f"{site}: repeat count outside native range")
        work = child.visits + layout.visits + layout.key_bytes
        storage = child.storage + layout.copy_bytes + 4 * SLOT
        for label, unit, used, limit in (
            ("operators", child.N, self.N, budget.operators),
            ("subflows", child.G, self.G - 1, budget.flows),
            ("layer comparisons", child.C + probes, self.C, budget.comparisons),
            ("domain scans", child.scans, self.scans, budget.scans - budget.scanned),
            ("path bytes", child.P, self.P, budget.paths),
            ("visits", work, self.visits, budget.value_limits.visits - budget.spent),
            ("allocation bytes", storage, self.storage, 2**64 - 1),
        ):
            if unit and n > (limit - used) // unit:
                raise ValueError(
                    f"{site} repeat {n}: {label} needs {used + n * unit}, available {limit}"
                )
        base = 1 + len(stem)
        delta, longest = n * base, base
        if indexed:
            lo, limit, digits = 0, 10, 1
            while lo < n:
                hi = min(n, limit)
                delta += (hi - lo) * (2 + digits)
                longest = base + 2 + digits
                lo, limit, digits = hi, limit * 10, digits + 1
        self.P += n * child.P + delta * (child.N + child.G)
        self.M = max(self.M, longest + child.M)
        self.C += n * (child.C + probes)
        self.scans += n * child.scans
        self.depth_sum += n * (child.depth_sum + child.G)
        self.N += n * child.N
        self.G += n * child.G
        self.path_copies += n * child.path_copies
        self.visits += n * work
        self.storage += n * storage
        budget.check(self.P, budget.paths, "path bytes", site)


class _Counter:
    def __init__(self, graph, budget, guard):
        self.graph = graph
        self.budget = budget
        self.guard = guard
        self.order = {name: i for i, name in enumerate(graph.layers, 1)}
        self.memo = {}

    def flow(self, flow, args, path):
        scans, visits = self.guard.bind_work(flow, args)
        self.budget.scan(scans, path)
        self.budget.visit(visits, path)
        self.budget.retain(2048 + len(path) + SLOT * len(flow.params))
        env = dsl.bind(flow, args, path)
        encoded, size = typed(env, self.budget, with_size=True)
        key = flow.name, encoded
        if key in self.memo:
            return self.memo[key]
        slots = 3 * (len(flow.inputs) + len(flow.outputs)) + len(env)
        # Forwarded OwnerRef fields share their path strings. Only operator
        # binding below creates additional independent path copies.
        result = _Summary(
            scans=scans,
            visits=visits + slots + size.visits,
            storage=FLOW + SLOT * slots + size.copy_bytes,
        )
        self.body(result, flow.statements, env, len(flow.inputs), {}, path, 0, 0)
        self.memo[key] = result
        return result

    def body(self, total, statements, env, wires, named, path, depth, serial):
        for kind, start, steps, end in statements:
            frames = 4 + depth + _EXTRA_FRAMES.get(kind, 0)
            if frames > total.frames:
                total.frames, total.site = frames, path
            slots = len(start) + len(end)
            if kind == "construct":
                slots += len(self.graph.records[steps].fields)
            if kind == "require":
                self.budget.scan(len(steps), path)
                total.scans += len(steps)
                work = sum(max(_width(dsl.resolve(ref, env, path)), _width(v)) for ref, v in steps)
                self.budget.visit(work, path)
                total.visits += work
                if not any(dsl.equal(dsl.resolve(ref, env, path), v) for ref, v in steps):
                    raise ValueError(f"{path}: require failed {steps} with {env}")
            elif kind == "match":
                ref, arms = steps
                value = dsl.resolve(ref, env, path)
                n = sum(len(labels) for labels, _ in arms)
                self.budget.scan(n, path)
                total.scans += n
                width = _width(value)
                work = sum(max(width, _width(v)) for labels, _ in arms for v in labels)
                self.budget.visit(work, path)
                total.visits += work
                selected = next(
                    block
                    for labels, block in arms
                    if any(dsl.equal(value, label) for label in labels)
                )
                slots += wires + len(named)
                self.budget.retain(SLOT * len(named))
                serial = self.body(
                    total, selected, env, wires, named.copy(), path, depth + 1, serial
                )
            elif kind in ("pipeline", "simd"):
                for step in steps:
                    times, op = step if isinstance(step, tuple) else (None, step)
                    if kind == "simd":
                        times = len(start)
                    indexed = times is not None
                    n = dsl.resolve(times, env, path) if indexed else 1
                    if type(n) is not int or n < 1:
                        raise ValueError(f"{path} line {op.line}: expected positive repeat count")
                    stem = op.alias
                    if not stem:
                        stem = f"{op.name}#{serial}"
                        serial += 1
                    slots += 1 + len(op.options) + int(op.alias is not None)
                    self.budget.retain(2048 + 2 * (len(path) + len(stem)) + len(op.options) * SLOT)
                    first = f"{path}/{stem}" + ("[0]" if indexed else "")
                    args = dsl._options(op, env, first, named)
                    layout = inspect_values(args, self.budget).total
                    if op.name in self.graph.definitions:
                        child = self.flow(self.graph.definitions[op.name], args, first)
                        probes = self.order.get(op.name, len(self.order))
                    else:
                        child = self.operator(op, args, layout, first)
                        probes = 0
                    frames = 4 + depth + child.frames
                    if frames > total.frames:
                        total.frames, total.site = frames, child.site
                    site = f"{first} line {op.line}"
                    total.group(child, stem, n, indexed, probes, layout, self.budget, site)
                    if op.alias and not indexed:
                        named[op.alias] = first
            self.budget.visit(1 + slots, path)
            total.storage += STATEMENT + SLOT * slots
            total.visits += 1 + slots
            wires += len(end)
        return serial

    def operator(self, op, args, layout, path):
        sig = self.graph.signature(op.name)
        self.budget.visit(layout.visits + layout.key_bytes, path)
        bind_frames = self.budget.check_stack("values", layout.depth, path)
        self.budget.retain(OP + layout.copy_bytes)
        try:
            attrs = sig.bind(args)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} line {op.line}: {exc}") from exc
        size = inspect_values(attrs, self.budget).total
        slots = 3 * (sig.n_in + sig.n_out)
        owners = sum(isinstance(v, dsl.OwnerRef) for v in args.values())
        return _Summary(
            N=1,
            G=0,
            frames=bind_frames,
            site=path,
            visits=slots + size.visits,
            storage=OP + SLOT * slots + 2 * size.copy_bytes + layout.copy_bytes,
            path_copies=sig.n_out + 2 * owners,
        )

    def finish(self, result, root, key, parsing):
        result.M += len(root.name)
        result.P += len(root.name) * (result.N + result.G)
        records = self.graph.records
        slots = len(root.outputs) + len(self.graph.policies)
        names = 0
        for name, kind in root.inputs.items():
            if kind:
                fields = records[kind].fields
                slots += 3 * len(fields)
                names += sum(len(name) + len(field) + 2 for field in fields)
            else:
                slots += 1
                names += 1 + len(name)
        storage = (
            parsing
            + self.guard.storage
            + result.storage
            + SLOT * (slots + result.depth_sum)
            + STRING * (names + result.P + result.path_copies * (result.M + 21))
        )
        scans = self.guard.defaults + self.guard.static + result.scans
        visits = (
            self.guard.visits
            + self.guard.static_work
            + self.guard.storage // SLOT
            + result.visits
            + result.depth_sum
            + slots
            + result.C * max(map(len, self.graph.definitions))
        )
        stack = (
            ("transform", self.guard.height, self.guard.tree_site),
            ("validate", self.guard.frames, self.guard.flow_site),
            ("expand", result.frames, result.site),
        )
        retained_names = len(result.site)
        if root.name is not result.site:
            retained_names += len(root.name)
        return Counts(
            key,
            result.N,
            result.G - 1,
            result.C,
            result.P,
            result.M,
            storage,
            visits,
            scans,
            stack,
            root.name,
            self.guard.defaults,
            self.guard.static,
            result.scans,
            self.budget.reserve(2048 + len(key[1]) + retained_names),
        )


def _measure(text, arguments, key, budget):
    parsing = parse_space(_utf8(text))
    with budget.temporary(parsing):
        tree = dsl.PARSER.parse(text)
        guard = _Guard(tree, budget)
        graph = dsl._transform(tree)
        guard.inspect_calls(graph)
        dsl.validate(graph)
        root, actual = dsl._root_arguments(graph, arguments)
        budget.check_stack("counter", guard.frames, guard.flow_site)
        counter = _Counter(graph, budget, guard)
        summary = counter.flow(root, actual, root.name)
        return counter.finish(summary, root, key, parsing)


def preflight(
    text: str, arguments, budget: Budget, prior: Counts | None = None, *, rules=None
) -> Counts:
    try:
        with budget.temporary(0):
            if rules is None:
                rules = current_rules()
            limits = budget.value_limits
            # A smaller value bound can invalidate an intermediate binding
            # even when the root arguments still fit.
            bounds = limits.depth, limits.key_bytes, limits.copy_bytes
            key = text, typed(arguments, budget), rules, budget.rates, bounds
            # On a shape refusal locate the first offending group in source
            # order, without expanding any repetitions.
            if (
                prior is not None
                and prior.key == key
                and prior.N <= budget.operators
                and prior.F <= budget.flows
                and prior.C <= budget.comparisons
                and prior.P <= budget.paths
            ):
                counts = prior
            else:
                counts = _measure(text, arguments, key, budget)
            del key
        budget.check_expand(counts)
        if rules != current_rules():
            raise ValueError("operator registry changed during preflight")
        return counts
    except RecursionError as exc:
        raise ValueError("Flow preflight stack exceeded") from exc
