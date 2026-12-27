"""Message demands derived from global positions and inverse maps, before numbering."""
from collections import Counter, defaultdict
from dataclasses import field
from collections.abc import Mapping
from fractions import Fraction
from math import prod

from ..common.contracts import FrozenRecord, require
from .exchange import Request
from .mesh import split_axis


class Pattern(FrozenRecord):
    requests: tuple
    inverse: Mapping
    stages: tuple = ()
    statistics: Mapping = field(default_factory=dict)


class _Sequence:
    def __init__(self, members, prefix):
        self.team = tuple(members)
        self.prefix = prefix
        self.requests = []

    def step(self, name, matrix=None, mode="P2P", *, members=None, size=0, parts=(), undo="identity", **attrs):
        prior = (self.requests[-1].position,) if self.requests else ()
        position = (*self.prefix, len(self.requests), name)
        self.requests.append(Request(mode, position, self.team if members is None else members,
                                     sum(parts) if parts else size, parts, matrix or {}, undo,
                                     purpose=name, after=prior, attributes=attrs))


def _transpose(matrix):
    return {(j, i): size for (i, j), size in matrix.items()}


def _row_exchange(owners, rows, width, prefix, forward, backward, statistics=None, **inverse):
    seq = _Sequence(sorted(set(owners)), prefix)
    matrix = {k:len(v)*width for k,v in rows.items()}
    seq.step(forward, matrix)
    seq.step(backward, _transpose(matrix), **inverse)
    return Pattern(seq.requests, rows, statistics=statistics or {})


def window_exchange(documents, owners, width, row_bytes, prefix=(0, 0)):
    """Maximal contiguous runs need a single backward halo each. Never cross a document."""
    rows = defaultdict(set)
    for start, stop in documents:
        require(width > 0 and start < stop, "window", (start, stop))
        for i in range(start, stop):
            dst = owners[i]
            if i != start and dst == owners[i-1]:
                continue
            for j in range(max(start, i-width+1), i):
                src = owners[j]
                if src != dst:
                    rows[src, dst].add(j)
    indices = {k: tuple(sorted(v)) for k, v in rows.items()}
    return _row_exchange(owners, indices, row_bytes, prefix, "window", "dKV", reduction="sum")


def compression_exchange(documents, owners, ratio, row_bytes, prefix=(0, 0)):
    """The first row's owner constructs each complete compression group."""
    groups = []
    rows = defaultdict(list)
    for start, stop in documents:
        count = (stop-start)//ratio
        groups.append(count)
        for i in range(start, start+count*ratio, ratio):
            for j in range(i, i+ratio):
                if owners[j] != owners[i]:
                    rows[owners[j], owners[i]].append(j)
    return _row_exchange(owners, rows, row_bytes, prefix, "complete", "unpack", {"groups":groups})


def shared_kv(mesh, source, consumers, queries, size, prefix=(0, 0)):
    """Send one shared library per destination stage. Fold gradients once per query."""
    paths = {}
    remote = {}
    fanout = {}
    gradients = defaultdict(list)
    seen = set()
    for rank, layer, query in queries:
        require(layer in consumers, "consumer", layer)
        src, dst = mesh.kv_path(rank, source, layer)
        require((layer, query) not in seen, "duplicate_gradient", rank, query)
        seen.add((layer, query))
        gradients[src].append(query)
        paths[layer, rank] = src, dst
        if src != dst:
            remote[src, dst] = size
        if rank != dst:
            fanout[dst, rank] = size
    members = sorted({v for pair in (*remote, *fanout) for v in pair} | set(gradients))
    seq = _Sequence(members, prefix)
    for name, matrix in (("library", remote), ("fanout", fanout),
                         ("dTP", _transpose(fanout)), ("dLibrary", _transpose(remote))):
        if matrix:
            seq.step(name, matrix, reduction="sum" if name.startswith("d") else None)
    return Pattern(seq.requests, gradients, statistics={"paths": paths})


def context(layout, members, rows, heads, kv_heads, width, byte=2, factors=None,
            replicate=False, inverse=None, tail="equal", prefix=(0, 0), visible=None):
    team = tuple(members)
    p = len(team)
    h, c = factors or ((p, 1) if layout == "ulysses" else (1, p))
    require(prod((h, c)) == p and min(h, c) > 0, "cp_factors", team)
    require(layout in ("gather","ring","ulysses","hierarchical"), "cp", layout)
    if h > 1 and kv_heads == 1:
        require(replicate and inverse == "sum", "single_kv_inverse", team)
    head_sizes = [split_axis(heads, h, i, tail).valid for i in range(h)]
    kv_sizes = ([1]*h if kv_heads == 1 else
                [split_axis(kv_heads, h, i, tail).valid for i in range(h)])
    seq = _Sequence(team, prefix)
    stages = []
    mapping = {}
    heads_forward = {}
    output = {}
    if h > 1:
        for j in range(c):
            local = team[j*h:(j+1)*h]
            for src in local:
                for i, dst in enumerate(local):
                    q = rows[src] * width * byte
                    heads_forward[src,dst] = q*(head_sizes[i]+kv_sizes[i])
                    output[dst,src] = q*head_sizes[i]
                    mapping[src,dst] = (sum(head_sizes[:i]), head_sizes[i], kv_sizes[i])
        seq.step("heads", heads_forward, "AllToAll", replicated=replicate)
    collect = []
    if c > 1:
        for i in range(h):
            group = team[i::h]
            parts = tuple(sum(rows[r] for r in team[j*h:(j+1)*h])*kv_sizes[i]*width*byte
                          for j in range(c))
            position = (*prefix, len(seq.requests), "sequence", i)
            prior = (seq.requests[0].position,) if heads_forward else ()
            ring = layout in ("ring", "hierarchical")
            collect.append(Request("AllGather", position, group, sum(parts), parts, inverse="ReduceScatter",
                                   purpose="sequence", after=prior,
                                   attributes={"consume_per_block": ring, "buffers": 2 if ring else 1}))
            for j, dst in enumerate(group):
                for step in range(c):
                    src = group[(j-step) % c]
                    pairs = None if visible is None else visible[src,dst]
                    if pairs != 0:
                        stages.append((dst, src, step if ring else c-1, pairs,
                                       ("max","sum","weighted"), "dQ", "dKV"))
        seq.requests.extend(collect)
    if heads_forward:
        seq.step("output", output, "AllToAll", wait_all=tuple(r.position for r in collect))
        seq.step("dOutput", _transpose(output), "AllToAll")
    for request in collect:
        seq.step("dKV",mode="ReduceScatter",members=request.members,parts=request.parts,
                 undo="AllGather",rebuild_mask=True)
    if heads_forward:
        seq.step("dHeads", _transpose(heads_forward), "AllToAll", reduction=inverse)
    return Pattern(seq.requests, mapping, stages)


def table(mesh, name, references, frozen=False, dense=False, prefix=(0,0)):
    conf = mesh.config["tables"][name]
    size = conf["row_bytes"]
    merged = mesh.lookup_requests(name, references)
    ids, reply, spread = Counter(), Counter(), Counter()
    gradients = defaultdict(list)
    union = defaultdict(set)
    for (src, owner, row), refs in merged.items():
        ids[src,owner] += conf.get("id_bytes",4)
        reply[owner,src] += size
        for dst in mesh.groups[src,"TP"]:
            if src != dst:
                spread[src,dst] += size
        group = mesh.table_replicas(name, owner, row)
        union[group].add(row)
        gradients[row].extend(refs)
    seq = _Sequence(mesh.physical, prefix)
    seq.step("row_ids",ids,"AllToAll")
    seq.step("rows",reply)
    seq.step("distribute",spread)
    stages = [("expand",key,tuple(v)) for key,v in merged.items()]
    if not frozen:
        seq.step("row_grad",_transpose(reply),reduction="sum")
        for group, rows in union.items():
            if len(group) == 1:
                continue
            size_sync = size*(mesh.table_rows(name,group[0]).valid if dense else len(rows))
            if not dense:
                width = conf.get("id_bytes",4)
                messages = Counter((owner,dst) for _,owner,row in merged if owner in group and row in rows
                                   for dst in group if dst!=owner)
                seq.step("row_union",{k:n*width for k,n in messages.items()},"AllToAll")
            seq.step("row_sync",mode="AllReduce",members=group,size=size_sync,rows=tuple(sorted(rows)),missing="zero")
    stats = {"weights":{r:mesh.table_rows(name,r).extent*size for r in mesh.physical},
             "gradients":{} if frozen else gradients}
    return Pattern(seq.requests, merged, stages, stats)


def dispatch(members, slots, row_bytes, mode="direct", weighted="source",
             fanout=False, domains=(), gate_bytes=4, prefix=(0,0)):
    """One ordered (position, slot, sender, expert, owner) entry per logical route."""
    require(weighted in ("source","destination"), "gate", weighted)
    require(type(fanout) is bool and all(type(n) is int and n > 0 for n in (row_bytes, gate_bytes)),
            "dispatch_layout", prefix)
    if mode == "hierarchical":
        require(Counter(r for group in domains for r in group) == Counter(members), "dispatch_layout", prefix)
    seq = _Sequence(members, prefix)
    triples, matrix, counts, distinct = Counter(), Counter(), Counter(), Counter()
    inverses = {}
    by_expert = Counter()
    by_replica = Counter()
    by_target = Counter()
    seen = set()
    gateways, relay = Counter(), Counter()
    domain = {r: tuple(g) for g in domains for r in g}
    for pos, slot, src, expert, dst in slots:
        require((pos,slot) not in inverses, "duplicate_gradient", (pos,slot))
        require(src in members and dst in members, "dispatch", (src,dst))
        inverses[pos,slot] = (src,dst,expert,by_replica[dst,expert])
        by_replica[dst,expert] += 1
        by_expert[expert] += 1
        by_target[dst] += 1
        triples[src,dst,expert] += 1
        counts[src,dst] += 1
        first = (pos,dst) not in seen
        distinct[src,dst] += int(first)
        if first or not fanout:
            matrix[src,dst] += row_bytes
        seen.add((pos,dst))
        if mode == "hierarchical":
            gateway = domain[dst][0] if src not in domain[dst] else src
            if (pos,src,gateway) not in seen:
                gateways[src,gateway] += row_bytes
                seen.add((pos,src,gateway))
            if first or not fanout:
                relay[gateway,dst] += row_bytes
    if mode == "collect":
        unique = Counter(src for pos,src in {(pos,src) for (pos,_),(src,*_) in inverses.items()})
        totals = Counter(src for src,_,_,_ in inverses.values())
        data = tuple(unique[src]*row_bytes for src in members)
        parts = tuple(n+totals[src]*(4+gate_bytes) for src,n in zip(members,data))
        seq.step("collect",mode="AllGather",parts=parts,undo="ReduceScatter")
    elif mode == "hierarchical":
        seq.step("gateway",gateways,"AllToAll")
        seq.step("relay",relay,"AllToAll")
    else:
        require(mode == "direct","dispatch",mode)
        seq.step("dispatch",matrix,"AllToAll")
    weights = [("gates","dg",{pair:n*gate_bytes for pair,n in counts.items()})] if weighted=="destination" else []
    name, volume = ("z",distinct) if weights else ("y",counts)
    weights.append((name,"d"+name,_transpose({pair:n*row_bytes for pair,n in volume.items()})))
    for forward,_,payload in weights:
        seq.step(forward,payload)
    for _,backward,payload in reversed(weights):
        seq.step(backward,_transpose(payload))
    if mode == "hierarchical":
        seq.step("dRelay",_transpose(relay),reduction="sum")
        seq.step("dGateway",_transpose(gateways),reduction="sum")
    elif mode == "collect":
        seq.step("dCollect",mode="ReduceScatter",parts=data)
    else:
        seq.step("dx",_transpose(matrix),reduction="sum")
    stages = []
    for (pos,slot),(src,dst,expert,ordinal) in inverses.items():
        rank = src if weighted == "source" else dst
        stages.append((rank,pos,slot,"dy",("gates","dz"),dst))
        stages.append((rank,pos,slot,"dg",("y","dz"),src))
    mean = Fraction(len(inverses),len(members))
    stats = dict(triples=triples,rows=by_target,experts=by_expert,
                 peak=max(by_target.values())/mean if mean else None,
                 weighting=weighted)
    if mode != "direct" or fanout or gate_bytes != 4:
        stats["protocol"] = dict(mode=mode, fanout=fanout, domains=domains, gate_bytes=gate_bytes)
    return Pattern(seq.requests,inverses,stages,stats)


def bind_dispatch(patterns, routes, implicit):
    """Bind explicit dispatch protocols to actual slots. A two-part prefix
    identifies a layer only when the wave contains a single routed layer.
    """
    result, assigned = [], {}
    for pattern in patterns:
        require(isinstance(pattern, Pattern), "schema", "patterns")
        if "weighting" not in pattern.statistics:
            require(all(q.purpose not in ("dispatch", "gateway", "collect") for q in pattern.requests),
                    "dispatch_layout", "patterns")
            result.append(pattern)
            continue
        require(pattern.requests, "dispatch_layout", "patterns")
        prefix = pattern.requests[0].position[:-2]
        matches = [key for key in routes if key[:len(prefix)] == prefix]
        require(len(prefix) in (2, 3) and len(matches) == 1, "dispatch_layout", prefix)
        key, = matches
        expected = dispatch(*routes[key], prefix=prefix, weighted=pattern.statistics["weighting"],
                            **pattern.statistics.get("protocol", {}))
        require(pattern == expected, "dispatch_layout", prefix, pattern, expected)
        if key in assigned:
            require(assigned[key] == pattern, "dispatch_layout", prefix)
            continue
        assigned[key] = pattern
        result.append(pattern)
    if implicit:
        result.extend(dispatch(*spec, prefix=key) for key, spec in routes.items() if key not in assigned)
    return result, {k: p.statistics["weighting"] for k, p in assigned.items()}
