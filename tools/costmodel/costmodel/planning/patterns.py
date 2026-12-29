"""Message demands derived from global positions and inverse maps, before numbering."""
from collections import Counter, defaultdict
from dataclasses import field
from collections.abc import Mapping
from fractions import Fraction

from ..common.contracts import FrozenRecord, require
from .exchange import Request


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


def window_exchange(documents, owners, width, row_bytes, prefix=(0, 0)):
    """Maximal contiguous runs need a single backward halo each. Never cross a document."""
    require(all(type(n) is int and n > 0 for n in (width, row_bytes)), "window", prefix)
    rows = defaultdict(set)
    for start, stop in documents:
        require(type(start) is type(stop) is int and 0 <= start < stop <= len(owners), "window", (start, stop))
        for i in range(start, stop):
            dst = owners[i]
            if i != start and dst == owners[i-1]:
                continue
            for j in range(max(start, i-width+1), i):
                src = owners[j]
                if src != dst:
                    rows[src, dst].add(j)
    indices = {k: tuple(sorted(v)) for k, v in rows.items()}
    seq = _Sequence(sorted(set(owners)), prefix)
    matrix = {pair: len(ids) * row_bytes for pair, ids in indices.items()}
    seq.step("window", matrix)
    seq.step("dKV", _transpose(matrix), reduction="sum")
    return Pattern(seq.requests, indices)


def table(mesh, name, references, frozen=False, dense=False, prefix=(0,0)):
    conf = mesh.config["tables"][name]
    size = conf["row_bytes"]
    width = conf.get("id_bytes", 4)
    team = tuple(r for r in mesh.physical if (name, r) in mesh.tables)
    references = tuple(references)
    require(all((name, r) in mesh.tables for r, _, _ in references), "table_owner", name)
    merged = mesh.lookup_requests(name, references)
    ids, reply, spread = Counter(), Counter(), Counter()
    gradients = defaultdict(list)
    union = defaultdict(set)
    stages = []
    for key, refs in merged.items():
        src, owner, row = key
        stages.append(("expand", key, refs))
        ids[src,owner] += width
        reply[owner,src] += size
        for dst in mesh.groups[src,"TP"]:
            if src != dst:
                spread[src,dst] += size
        if not frozen:
            group = mesh.table_replicas(name, owner, row)
            union[group].add((owner, row))
            gradients[row].extend(refs)
    seq = _Sequence(team, prefix)
    seq.step("row_ids",ids,"AllToAll")
    seq.step("rows",reply)
    seq.step("distribute",spread)
    if not frozen:
        seq.step("row_grad",_transpose(reply),reduction="sum")
        sizes = {}
        if dense and union and conf.get("row_map") is not None:
            # A remapped shard can share different rows with different replica groups.
            sizes = Counter(mesh.table_replicas(name, team[0], row) for row in range(conf["rows"]))
        for group, entries in union.items():
            if len(group) == 1:
                continue
            rows = tuple(sorted({row for _, row in entries}))
            if dense:
                count = sizes[group] if sizes else mesh.table_rows(name, group[0]).valid
            else:
                count = len(rows)
                owners = Counter(owner for owner, _ in entries)
                messages = {(src, dst): n * width for src, n in owners.items() for dst in group if src != dst}
                seq.step("row_union", messages, "AllToAll", members=group)
            seq.step("row_sync", mode="AllReduce", members=group, size=size*count, rows=rows, missing="zero")
    stats = {"weights":{r:mesh.table_rows(name,r).extent*size for r in team}, "gradients":gradients}
    return Pattern(seq.requests, merged, stages, stats)


def dispatch(members, slots, row_bytes, mode="direct", weighted="source",
             fanout=False, domains=(), gate_bytes=4, prefix=(0,0)):
    """One ordered (position, slot, sender, expert, owner) entry per logical route."""
    members = tuple(members)
    team = set(members)
    require(weighted in ("source","destination"), "gate", weighted)
    require(len(team) == len(members) > 0 and type(fanout) is bool
            and all(type(n) is int and n > 0 for n in (row_bytes, gate_bytes)),
            "dispatch_layout", prefix)
    if mode == "hierarchical":
        require(Counter(r for group in domains for r in group) == Counter(members), "dispatch_layout", prefix)
    seq = _Sequence(members, prefix)
    triples, counts, distinct = Counter(), Counter(), Counter()
    inverses, senders = {}, {}
    by_expert = Counter()
    by_replica = Counter()
    by_target = Counter()
    seen = set()
    gateways, relay = Counter(), Counter()
    domain = {r: tuple(g) for g in domains for r in g}
    for pos, slot, src, expert, dst in slots:
        require((pos,slot) not in inverses, "duplicate_gradient", (pos,slot))
        require(src in team and dst in team, "dispatch", (src,dst))
        require(senders.setdefault(pos, src) == src, "dispatch_layout", pos)
        inverses[pos,slot] = (src,dst,expert,by_replica[dst,expert])
        by_replica[dst,expert] += 1
        by_expert[expert] += 1
        by_target[dst] += 1
        triples[src,dst,expert] += 1
        counts[src,dst] += 1
        first = (pos,dst) not in seen
        distinct[src,dst] += int(first)
        seen.add((pos,dst))
        if mode == "hierarchical":
            gateway = domain[dst][0] if src not in domain[dst] else src
            if (pos,src,gateway) not in seen:
                gateways[src,gateway] += row_bytes
                seen.add((pos,src,gateway))
            if first or not fanout:
                relay[gateway,dst] += row_bytes
    if mode == "collect":
        unique = Counter(senders.values())
        totals = Counter(src for src,_,_,_ in inverses.values())
        data = tuple(unique[src]*row_bytes for src in members)
        parts = tuple(n+totals[src]*(4+gate_bytes) for src,n in zip(members,data))
        seq.step("collect",mode="AllGather",parts=parts,undo="ReduceScatter")
    elif mode == "hierarchical":
        seq.step("gateway",gateways,"AllToAll")
        seq.step("relay",relay,"AllToAll")
    else:
        require(mode == "direct","dispatch",mode)
        records = distinct if fanout else counts
        matrix = {pair:n*row_bytes for pair,n in records.items()}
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
