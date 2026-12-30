"""Block protocols. Each ordered call has a separate control plane and data plane."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import field, replace
from graphlib import CycleError, TopologicalSorter
from heapq import heappop, heappush
from math import prod
from operator import attrgetter

from ..common.contracts import Failure, Incompatible, MessageKey, FrozenRecord, freeze, require, sort_key
from ..common.encoding import align, byte_size, encoded
from .mesh import Index, bounds


def intersection(a, b):
    """Fast contiguous intersections, fall back to exact ordered coordinates for strided masks."""
    if a.covers(b):
        return Index(b.runs)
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
    if reduce and expected:
        matches = bool(sources) and sizes == [expected] * len(sources)
    else:
        matches = sum(sizes) == expected
    require(matches, "no_source", local, sizes, expected)
    return freeze(result)


def prepare_graph(graph, location):
    try:
        graph.prepare()
    except CycleError as exc:
        raise Incompatible("cycle",location,tuple(exc.args[1])) from exc


def ready(graph, preference):
    """Yield one admissible node at a time so dynamic priority can observe the previous choice."""
    heap = []
    while graph.is_active():
        for item in graph.get_ready():
            heappush(heap,(preference(item),item))
        current = heappop(heap)[1]
        yield current
        graph.done(current)


def ordered(deps, preference=sort_key, location="dependencies"):
    """Stable topological order shared by exchange, base IR, schedule and binding."""
    graph = TopologicalSorter(deps)
    prepare_graph(graph,location)
    key = sort_key if preference is sort_key else lambda item: (preference(item),sort_key(item))
    return tuple(ready(graph,key))


class Request(FrozenRecord):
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

    group = property(attrgetter("purpose", "members", "generation"))


class Message(FrozenRecord):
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


class ExchangePlan(FrozenRecord):
    request: Request
    serial: int
    rule: Mapping
    messages: tuple
    union: tuple = ()
    skipped: bool = False
    control: tuple = ()

    def regions(self, material):
        """Prove exact row-major coverage before exposing any packet to a reader."""
        req = self.request
        target = material.shard
        boxes = req.attributes.get("pieces", {}).get(target.rank)
        if (not boxes or not target.indices or self.rule.get("publish") is not True
                or req.kind not in ("P2P", "AllGather") or self.rule.get("format")
                or "wire_format" in req.attributes or self.control or any(i.pad for i in target.indices)):
            return ()
        rows, *tail = target.indices
        stride = byte_size(tuple(i.valid for i in tail), target.version.dtype)
        intervals = []
        for rank, box in boxes.items():
            if (not stride or not box[0].valid or tuple(tail) != box[1:] or len(box[0].runs) != 1
                    or len(rows.runs) != 1 or box[0].runs[0][2] != rows.runs[0][2]):
                return ()
            offset = rows.inverse(next(iter(box[0]))) * stride
            size = box[0].valid * stride
            if rank == target.rank:
                source = next(m for m in req.inputs if m.shard.rank == rank)
                if source.shard.indices != box:
                    return ()
                intervals.append((offset, offset+size, source))
                continue
            for packet in self.messages:
                key = packet.key
                owner = req.members[packet.shard] if req.parts else key.source
                if key.destination == target.rank and owner == rank and key.kind == "data":
                    lo = offset + packet.offset
                    if packet.reduce or packet.offset + packet.payload > size:
                        return ()
                    intervals.append((lo, lo+packet.payload, key))
        end = 0
        for lo, hi, _ in sorted(intervals, key=lambda i:i[0]):
            if lo != end:
                return ()
            end = hi
        return intervals if end == rows.valid * stride else ()

    def launches(self):
        """Materialize protocol barriers as independently metered physical calls."""
        phases = self.rule.get("phases")
        if not phases:
            return (self,)
        if self.skipped:
            return (replace(self, rule=phases[0]),)
        req, calls = self.request, []
        after = req.after
        packets = defaultdict(list)
        for msg in self.messages:
            packets[msg.key.call].append(msg)
        for i, rule in enumerate(phases):
            last = i == len(phases)-1
            serial = self.serial+i
            position = req.position if last else (*req.position, "phase", i)
            attrs = dict(req.attributes, logical_position=req.position, phase_index=i)
            if last and req.inputs:
                attrs["reduction_inputs"] = req.inputs
            if "precision_endpoints" in attrs:
                side = "send" if not i else "receive" if last else None
                attrs["precision_endpoints"] = {k:v for k,v in attrs["precision_endpoints"].items() if k[1]==side}
            physical = replace(req, position=position, after=after, attributes=attrs,
                               inputs=() if i else req.inputs, outputs=req.outputs if last else ())
            require(packets[serial], "empty_phase", position)
            calls.append(ExchangePlan(physical, serial, rule, packets[serial], self.union,
                                      control=() if i else self.control))
            after = (position,)
        return calls


class ExchangePlans(FrozenRecord):
    calls: tuple
    bindings: Mapping
    migration: tuple = ()
    source: str = "synthetic"

    @property
    def messages(self):
        return tuple(m for c in self.calls for m in c.control + c.messages)


class ExchangeRule:
    def __init__(self, declaration):
        self.rule = freeze(declaration)

    def plan(self, demand, group=None, path=None, serial=0, *, resolve=None):
        members = demand.members if group is None else tuple(getattr(group, "members", group))
        team = set(members)
        require(members == demand.members and len(team) == len(members) > 0
                and all(type(r) is int and r >= 0 for r in members)
                and all(type(n) is int and n >= 0 for n in demand.parts), "collective_mismatch", demand.position)
        for pair, size in demand.matrix.items():
            require(isinstance(pair, tuple) and len(pair) == 2 and all(type(r) is int and r in team for r in pair)
                    and type(size) is int and size >= 0, "collective_mismatch", demand.position, (pair, size))
        rule = self.rule
        if "phases" in rule:
            common = dict(rule)
            phases = common.pop("phases")
            algorithm = common.get("algorithm", "ring")
            count = {"ring":2, "auto":2, "tree":2, "hierarchical":3}.get(algorithm)
            require(demand.kind in ("AllReduce", "GradientSum") and isinstance(phases, tuple)
                    and len(phases) == count, "phases", demand.position)
            fields = {"block_bytes", "row_bytes", "alignment", "header", "metadata", "protocol", "path",
                      "channels", "credits", "depth", "service", "buffers", "publish", "links", "barrier"}
            require(all(isinstance(p, Mapping) and p.keys() <= fields for p in phases), "phase", demand.position)
            rule = dict(common, phases=[dict(common, **p) for p in phases])
        for phase in (*rule.get("phases", (rule,)), rule.get("control", {})):
            require(isinstance(phase, Mapping)
                    and all(type(phase.get(k, 1)) is int and phase.get(k, 1) > 0
                            for k in ("row_bytes", "block_bytes", "channels", "alignment", "credits", "depth"))
                    and all(type(phase.get(k, 0)) is int and phase.get(k, 0) >= 0
                            for k in ("header", "metadata", "count_bytes")), "phase", demand.position)
        builder = _Packets(demand, serial, rule, path, resolve)
        active = demand.attributes.get("bitmap", {})
        union = ()
        control = ()
        if active:
            require(type(rule.get("allow_skip", False)) is bool and isinstance(active, Mapping)
                    and active.keys() == team and all(type(rank) is int for rank in active)
                    and all(isinstance(bits, (tuple, bytes)) for bits in active.values())
                    and all(type(b) in (bool, int) and b in (0, 1) for bits in active.values() for b in bits)
                    and len({len(v) for v in active.values()}) == 1,
                    "collective_mismatch", demand.position)
            union = tuple(any(column) for column in zip(*(active[r] for r in members)))
            builder.tree(members, (len(union)+7)//8, 0, "bitmap")
            control = tuple(builder.messages)
            builder = _Packets(demand, serial, rule, path, resolve)
        skip = bool(active and not any(union) and rule.get("allow_skip")
                    or rule.get("phases") and (not demand.size or len(members) == 1))
        if not skip and len(members) > 1:
            builder.emit()
        return ExchangePlan(demand, serial, rule, builder.messages, union, skip, control)


def packet_bytes(size, request, rule, kind):
    spec = rule if kind == "data" else rule.get("control", {})
    # Tensor encoding already happened at the shard boundary.
    wire = size if kind == "data" and "wire_format" in request.attributes else encoded(size, 8, spec.get("format"))
    return align(wire + spec.get("header", 0) + spec.get("metadata", 0), spec.get("alignment", 1))


class _Packets:
    def __init__(self, request, serial, rule, path, resolve):
        self.request, self.serial = request, serial
        self.resolve = resolve or (lambda spec: spec.get("links", path))
        self.phases = iter(rule.get("phases", ()))
        self.messages = []
        self.rounds = defaultdict(list)
        self.blocks = Counter()
        self.boundary, self.prior = 0, {}
        self.configure(next(self.phases, rule))

    def configure(self, rule):
        self.rule, self.path = rule, self.resolve(rule)
        self.history = defaultdict(list)
        self.width = rule.get("channels", 1)
        credits = rule.get("credits", 1)
        depth = rule.get("depth", credits)
        self.depth = min(credits, depth)

    def advance(self, sizes, *, repartition=False):
        if repartition:
            # Shard numbers change between rails, so carry every arrival on the physical owner.
            self.prior = defaultdict(list)
            for packet in self.messages[self.boundary:]:
                self.prior[packet.key.destination].append(packet.key)
            self.boundary = len(self.messages)
        rule = next(self.phases, None)
        if rule is not None:
            rule["handoff"] = dict(sizes)
            self.serial += 1
            self.configure(rule)

    def send(self, src, dst, size, step, shard=0, reduce=False, kind="data", deps=()):
        if src == dst or not size and not self.rule.get("empty"):
            return
        spec = self.rule if kind == "data" else self.rule.get("control", {})
        block = spec.get("block_bytes", size or 1)
        row = spec.get("row_bytes", 1)
        require(block > 0 and size >= 0 and row > 0 and block % row == 0 and size % row == 0,
                "block", self.request.position)
        codec = self.request.attributes.get("wire_format", spec.get("format")) or {}
        if spec.get("publish") and block < size and isinstance(codec, Mapping) and codec.get("fuse"):
            # A fused producer cannot expose a tile until the entire scale group is determined.
            rows = codec.get("group_rows", 1) if codec.get("scale_bytes", 4) else 1
            require(rows > 0 and block % (rows * row) == 0, "scale_publication",
                    self.request.position, block, rows * row)
        if src in self.prior:
            deps = tuple(dict.fromkeys((*deps,*self.prior[src])))
        group = self.request.group
        if kind == "bitmap":
            group = ("bitmap", *group)
        attempt, wave = self.request.position[:2]
        wave = self.request.attributes.get("wave", wave)
        for offset in range(0, size or 1, block):
            n = min(size - offset, block)
            tag = step, src, dst, kind
            index = self.blocks[tag]
            self.blocks[tag] += 1
            channel = index % self.width
            protocol = spec.get("protocol", kind)
            wire = packet_bytes(n, self.request, self.rule, kind)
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

    def tree(self, members, size, step, kind="data", split=False):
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
        if split:
            self.advance({leaves_first[-1]: size})
        for src in reversed(leaves_first):
            for dst in children[src]:
                current = next_step[src]
                self.send(src, dst, size, current, kind=kind, deps=tuple(done[src]))
                done[dst] = self.rounds[current, dst, 0]
                next_step[dst] = current + 1
        return max(next_step.values(), default=step)

    def hierarchical(self, members):
        domains = self.rule.get("domains")
        require(isinstance(domains, tuple) and domains and all(isinstance(g, tuple) for g in domains)
                and len({len(g) for g in domains}) == 1
                and Counter(r for g in domains for r in g) == Counter(members), "domains", members)
        outer = self.rule.get("outer", "ring")
        require(outer in ("ring", "tree"), "algorithm", self.request.position, outer)
        width = len(domains[0])
        parts = self.divide(self.request.size, width)
        for team in domains:
            self.ring(team, parts, 0, "ReduceScatter")
        owners = {r:n for team in domains for r,n in zip(team, parts)}
        self.advance(owners,repartition=True)
        end = width-1
        for i, rail in enumerate(zip(*domains)):
            if outer == "tree":
                end = max(end, self.tree(rail, parts[i], width-1))
            else:
                pieces = self.divide(parts[i], len(rail))
                step = self.ring(rail, pieces, width-1, "ReduceScatter")
                end = self.ring(rail, pieces, step, "AllGather")
        self.advance(owners,repartition=True)
        for team in domains:
            self.ring(team, parts, end, "AllGather")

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
            prior = defaultdict(list)
            rounds = p-1 if count_bytes else 0
            for step in range(rounds):
                for j, src in enumerate(team):
                    dst = team[(j + step + 1) % p]
                    self.send(src, dst, count_bytes, step, kind="count")
                    prior[dst].extend(self.rounds[step, dst, 0])
            if mode == "P2P" or (mode == "Sparse" and not self.rule.get("empty")):
                # Preserve ring round and sender order without probing absent edges.
                index = {rank: i for i, rank in enumerate(team)}
                pairs = sorted(((index[dst] - index[src]) % p, index[src], dst)
                               for src, dst in r.matrix if src != dst)
            else:
                pairs = ((offset, j, team[(j + offset) % p]) for offset in range(1, p) for j in range(p))
            reduce = mode == "Direct" or r.attributes.get("reduction") == "sum"
            for offset, j, dst in pairs:
                src = team[j]
                self.send(src, dst, r.matrix.get((src, dst), 0), rounds + offset - 1,
                          reduce=reduce, deps=tuple(prior[dst]))
            return
        require(mode in ("AllReduce", "AllGather", "ReduceScatter"), "primitive", mode)
        if algo == "tree" and mode == "AllReduce":
            self.tree(team, r.size, 0, split=True)
        elif algo == "hierarchical" and mode == "AllReduce":
            self.hierarchical(team)
        else:
            require(algo in ("ring", "auto"), "algorithm", r.position, algo)
            parts = r.parts or self.divide(r.size, p)
            require(len(parts) == p and sum(parts) == r.size, "collective_mismatch", r.position)
            step = 0
            if mode != "AllGather":
                step = self.ring(team, parts, 0, "ReduceScatter")
            if mode == "AllReduce":
                self.advance(zip(team, parts))
            if mode != "ReduceScatter":
                self.ring(team, parts, step, "AllGather")

    def divide(self, size, p):
        unit = self.rule.get("row_bytes", 1)
        require(unit > 0 and size % unit == 0, "block", self.request.position)
        return tuple((hi-lo)*unit for lo, hi in (bounds(size//unit, p, i) for i in range(p)))
