"""Block protocols. Each ordered call has a separate control plane and data plane."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from heapq import heappop, heappush
from math import prod

from .contracts import Failure, MessageKey, Record, freeze, sort_key
from .mesh import Incompatible, Index, bounds, require


def align(n, unit=1):
    require(unit > 0, "alignment", unit)
    return (n + unit - 1) // unit * unit


def encoded(elements, bits, fmt=None, columns=None):
    """Each encoding row starts a new group. Pad the row only for fixed groups."""
    fmt = fmt or {}
    bits = fmt.get("bits", bits)
    width = columns or elements or 1
    group = fmt.get("group", width)
    require(bits > 0 and group > 0 and width > 0, "encoding", (bits, group, width))

    def row(n):
        if not n:
            return 0
        groups = (n + group - 1) // group
        if fmt.get("pad"):
            n = groups * group
        payload = (n * bits + 7) // 8
        meta = sum(fmt.get(k, 0) for k in ("scale", "zero", "index"))
        return align(payload + groups * meta, fmt.get("row_alignment", 1))

    rows, tail = divmod(elements, width)
    return align(rows * row(width) + row(tail), fmt.get("alignment", 1))


def intersection(a, b):
    """Fast contiguous intersections, fall back to exact ordered coordinates for strided masks."""
    if a.runs == b.runs or a.covers(b):
        return Index(b.runs)
    if b.covers(a):
        return Index(a.runs)
    if len(a.runs) == len(b.runs) == 1 and a.runs[0][2] == b.runs[0][2] == 1:
        lo = max(a.runs[0][0], b.runs[0][0])
        hi = min(a.runs[0][1], b.runs[0][1])
        return Index(((lo, max(lo, hi), 1),))
    owned = set(a)
    return Index.gather(i for i in b if i in owned)


def pieces(sources, need, local, reduce=False):
    """Map disjoint requested boxes to owners, preferring an already local replica."""
    result = {}
    for rank in sorted(sources, key=lambda r: r != local):
        axes = sources[rank]
        require(len(axes) == len(need), "shape", (rank, local))
        box = tuple(intersection(a, b) for a, b in zip(axes, need))
        if any(i.valid == 0 for i in box):
            continue
        if not reduce:
            if box in result.values():
                continue
            for prior in result.values():
                require(not all(intersection(x, y).valid for x, y in zip(box, prior)),
                        "overlapping_source", (rank, local), box)
        result[rank] = box
    expected = prod(i.valid for i in need)
    sizes = [prod(i.valid for i in box) for box in result.values()]
    matches = sizes == [expected] * len(sources) if reduce and expected else sum(sizes) == expected
    require(matches, "no_source", local, sizes, expected)
    return freeze(result)


def ordered(deps):
    graph = TopologicalSorter(deps)
    try:
        graph.prepare()
    except CycleError as e:
        raise Incompatible("cycle", "dependencies", tuple(e.args[1])) from e
    result, heap = [], []
    while graph.is_active():
        for item in graph.get_ready():
            heappush(heap,(sort_key(item),item))
        _, current = heappop(heap)
        result.append(current)
        graph.done(current)
    return tuple(result)


@dataclass(frozen=True)
class Request(Record):
    kind: str
    position: tuple
    members: tuple
    size: int = 0
    parts: tuple = ()
    matrix: Mapping = field(default_factory=dict)
    inverse: str = "identity"
    purpose: str = "collective"
    generation: int = 0
    after: tuple = ()
    inputs: tuple = ()
    outputs: tuple = ()
    attributes: Mapping = field(default_factory=dict)

    @property
    def group(self):
        return self.purpose, self.members, self.generation


@dataclass(frozen=True)
class Message(Record):
    key: MessageKey
    payload: int
    wire: int
    path: tuple
    reduce: bool
    after: tuple
    credit: object
    protocol: str
    offset: int
    shard: int
    route: object = None

    @property
    def link_bytes(self):
        return len(self.path) * self.wire


@dataclass(frozen=True)
class ExchangePlan(Record):
    request: Request
    serial: int
    rule: Mapping
    messages: tuple
    union: tuple = ()
    skipped: bool = False
    control: tuple = ()

    def volume(self, rank, control=False):
        msgs = self.control if control else self.messages
        return (sum(m.wire for m in msgs if m.key.source == rank),
                sum(m.wire for m in msgs if m.key.destination == rank))


@dataclass(frozen=True)
class ExchangePlans(Record):
    calls: tuple
    bindings: Mapping
    migration: tuple = ()
    source: str = "synthetic"

    @property
    def messages(self):
        return tuple(m for c in self.calls for m in c.control + c.messages)

    def check(self, receives):
        expected = {m.key: m.wire for m in self.messages}
        require(len(expected) == len(self.messages), "duplicate_message", "exchange")
        for key, size in expected.items():
            require(key in receives, "missing_receive", (key.group, key.call, key.round, key.block), key)
            require(receives[key] == size, "receive_size", key, receives[key], size)
        require(len(receives) == len(expected), "unexpected_receive", "exchange")
        return True


class CallCursor:
    """Submission state is per rank. A reverse-ready call never occupies the channel."""
    def __init__(self):
        self.next = Counter()
        self.waiting = defaultdict(dict)

    def offer(self, rank, call):
        key = rank, call.request.group
        require(rank in key[1][1] and call.serial >= self.next[key]
                and call.serial not in self.waiting[key], "cursor", key, call.serial)
        self.waiting[key][call.serial] = call
        ready = []
        while self.next[key] in self.waiting[key]:
            ready.append(self.waiting[key].pop(self.next[key]))
            self.next[key] += 1
        return tuple(ready)


class ExchangeRule:
    def __init__(self, declaration):
        self.rule = freeze(declaration)

    def plan(self, demand, group=None, path=None, serial=0):
        members = getattr(group, "members", group) or demand.members
        require(tuple(members) == demand.members and len(set(members)) == len(members) > 0,
                "collective_mismatch", demand.position)
        rule = self.rule
        builder = _Packets(demand, serial, rule, path)
        active = demand.attributes.get("bitmap", {})
        union = ()
        control = ()
        if active:
            require(set(active) == set(members) and len({len(v) for v in active.values()}) == 1,
                    "collective_mismatch", demand.position)
            union = tuple(any(column) for column in zip(*(active[r] for r in members)))
            builder.tree(members, (len(union)+7)//8, 0, "bitmap")
            control = tuple(builder.messages)
            builder = _Packets(demand, serial, rule, path)
        skip = bool(active and not any(union) and rule.get("allow_skip"))
        if not skip and len(members) > 1:
            builder.emit()
        return ExchangePlan(demand, serial, rule, builder.messages, union, skip, control)


class _Packets:
    def __init__(self, request, serial, rule, path):
        self.request, self.serial, self.rule, self.path = request, serial, rule, path
        self.messages = []
        self.history = defaultdict(list)
        self.rounds = defaultdict(list)
        self.blocks = Counter()
        self.width = rule.get("channels", 1)
        self.depth = min(rule.get("credits", 1), rule.get("depth", rule.get("credits", 1)))
        require(min(self.width, self.depth) > 0, "channel", request.position)

    def send(self, src, dst, size, step, shard=0, reduce=False, kind="data", deps=()):
        if src == dst or not size and not self.rule.get("empty"):
            return
        control = kind != "data"
        spec = self.rule.get("control", {}) if control else self.rule
        block = spec.get("block_bytes", size or 1)
        require(block > 0 and size >= 0, "block", self.request.position)
        for offset in range(0, size or 1, block):
            n = min(size - offset, block)
            tag = step, src, dst, kind
            index = self.blocks[tag]
            self.blocks[tag] += 1
            channel = index % self.width
            protocol = spec.get("protocol", kind)
            wire = encoded(n, 8, spec.get("format"))
            wire = align(wire + spec.get("header", 0) + spec.get("metadata", 0),
                         spec.get("alignment", 1))
            group = self.request.group
            if kind == "bitmap":
                group = ("bitmap", *group)
            attempt, wave = self.request.position[:2]
            key = MessageKey(group, attempt, wave or 0, self.request.kind, self.serial, step,
                             channel, src, dst, kind, index)
            route = None
            if callable(self.path):
                route = self.path(src, dst, wire, channel)
                if isinstance(route, Failure):
                    raise Incompatible(route.reason, route.location, route.actual,
                                       pending=route.status == "PENDING")
                links = tuple(edge for hop in route.hops for edge in hop.edges)
            else:
                paths = self.path or {}
                links = paths.get((src, dst, channel), paths.get((src, dst), ((src, dst),)))
            require(links, "unreachable", key)
            prev = self.history[src, dst, channel]
            credit = prev[-self.depth] if len(prev) >= self.depth else None
            prev.append(key)
            self.messages.append(Message(key, n, wire, links, reduce, deps, credit,
                                         protocol, offset, shard, route))
            self.rounds[step, dst, shard].append(key)

    def ring(self, members, parts, step, mode):
        p = len(members)
        for i in range(p-1):
            for j, src in enumerate(members):
                shard = (j - i - int(mode == "ReduceScatter")) % p
                prior = self.rounds[step + i - 1, src, shard]
                self.send(src, members[(j+1) % p], parts[shard], step+i, shard,
                          mode == "ReduceScatter", deps=tuple(prior))
        return step + p - 1

    def tree(self, members, size, step, kind="data"):
        edges = self.rule.get("edges") or tuple((members[(i-1)//2], members[i])
                                               for i in range(1, len(members)))
        parents = {child: parent for parent, child in edges}
        require(len(edges) == len(parents) == len(members)-1
                and set(parents).union(parents.values()).issubset(members), "tree", members)
        children = defaultdict(list)
        for parent, child in edges:
            children[parent].append(child)
        leaves_first = ordered({m: children[m] for m in members})
        done = defaultdict(list)
        next_step = defaultdict(lambda: step)
        for src in leaves_first:
            if src in parents:
                dst = parents[src]
                current = max(next_step[src], next_step[dst])
                self.send(src, dst, size, current, reduce=True, kind=kind, deps=tuple(done[src]))
                done[dst].extend(self.rounds[current, dst, 0])
                next_step[dst] = current + 1
        for src in reversed(leaves_first):
            for dst in children[src]:
                current = next_step[src]
                self.send(src, dst, size, current, kind=kind, deps=tuple(done[src]))
                done[dst] = self.rounds[current, dst, 0]
                next_step[dst] = current + 1
        return max(next_step.values(), default=step)

    def hierarchical(self, members):
        domains = self.rule["domains"]
        width = len(domains[0])
        require(sorted(r for row in domains for r in row) == sorted(members)
                and all(len(g) == width for g in domains), "domains", members)
        parts = divide(self.request.size, width)
        for team in domains:
            self.ring(team, parts, 0, "ReduceScatter")
        local_end = len(self.messages)
        end = width-1
        for i, rail in enumerate(zip(*domains)):
            if self.rule.get("outer") == "tree":
                end = max(end, self.tree(rail, parts[i], width-1))
            else:
                pieces = divide(parts[i], len(rail))
                step = self.ring(rail, pieces, width-1, "ReduceScatter")
                end = self.ring(rail, pieces, step, "AllGather")
        outer_end = len(self.messages)
        for team in domains:
            self.ring(team, parts, end, "AllGather")
        # A new partition changes shard numbering. Explicitly carry the predecessor
        # set over the two phase boundaries using the same physical rail owner.
        for begin, stop, offset in ((0,local_end,outer_end),(local_end,outer_end,len(self.messages))):
            prior = defaultdict(list)
            for packet in self.messages[begin:stop]:
                prior[packet.key.destination].append(packet.key)
            for i in range(stop,offset):
                packet = self.messages[i]
                dependencies = (*packet.after,*prior[packet.key.source])
                self.messages[i] = replace(packet,after=tuple(dict.fromkeys(dependencies)))

    def emit(self):
        r, algo = self.request, self.rule.get("algorithm", "ring")
        team = r.members
        p = len(team)
        if r.kind == "Finalize":
            return
        mode = {"Expand": "AllGather", "Context": "AllGather",
                "GradientSum": "AllReduce"}.get(r.kind, r.kind)
        if mode in ("P2P", "AllToAll", "Direct", "Sparse"):
            count_bytes = self.rule.get("count_bytes", 4 if mode in ("AllToAll", "Direct") else 0)
            for offset in range(1, p):
                for j, src in enumerate(team):
                    dst = team[(j + offset) % p]
                    if count_bytes:
                        self.send(src, dst, count_bytes, offset-1, kind="count")
            for offset in range(1, p):
                for j, src in enumerate(team):
                    dst = team[(j + offset) % p]
                    amount = r.matrix.get((src, dst), 0)
                    if mode == "P2P" and (src, dst) not in r.matrix:
                        continue
                    deps = tuple(k for (step, target, _), keys in self.rounds.items()
                                 if count_bytes and step < p-1 and target == dst for k in keys)
                    self.send(src, dst, amount, offset-1 + (p-1 if count_bytes else 0),
                              reduce=mode == "Direct", deps=deps)
            return
        require(mode in ("AllReduce", "AllGather", "ReduceScatter"), "primitive", mode)
        if algo == "tree" and mode == "AllReduce":
            self.tree(team, r.size, 0)
        elif algo == "hierarchical" and mode == "AllReduce":
            self.hierarchical(team)
        else:
            require(algo in ("ring", "auto"), "algorithm", r.position, algo)
            parts = r.parts or divide(r.size, p)
            require(len(parts) == p and sum(parts) == r.size, "collective_mismatch", r.position)
            step = 0
            if mode != "AllGather":
                step = self.ring(team, parts, 0, "ReduceScatter")
            if mode != "ReduceScatter":
                self.ring(team, parts, step, "AllGather")


def divide(size, p):
    return tuple(hi-lo for lo, hi in (bounds(size, p, i) for i in range(p)))
