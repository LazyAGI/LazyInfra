"""Layout demands to group-wide exchange records, independent of readiness times."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from itertools import groupby, product
from math import lcm
from operator import itemgetter

from ..common.contracts import Failure, MaterializationId, freeze, require, value_key
from ..common.encoding import byte_size
from .exchange import ExchangePlans, ExchangeRule, Request, ordered, pieces
from .mesh import Index
from .symbol_precision import enabled, encode_requests


def variants(catalog, req):
    rules = catalog.exchanges(req, req.members)
    options = []
    for rule in rules:
        if (req.kind == "Accumulate" and req.kind not in rule.get("kinds", ())
                and rule.get("match", {}).get("kind") != req.kind):
            continue
        if req.kind not in rule.get("kinds", (req.kind,)):
            continue
        for block, path, channels in product(rule.get("blocks", (rule.get("block_bytes"),)),
                                              rule.get("paths", (rule.get("path"),)),
                                              rule.get("widths", (rule.get("channels", 1),))):
            options.append((rule["id"],rule["version"],block,path,channels))
    return tuple(options)


def select(req, catalog, choices):
    if "implementation" in req.attributes:
        return req.attributes["implementation"]
    local_sum = req.kind == "Accumulate" and req.attributes.get("row_sum")
    if req.kind == "Finalize" or (len(req.members) == 1 and req.kind not in ("H2D", "D2H") and not local_sum):
        return freeze({"id":"local", "version":1})
    options = variants(catalog, req)
    key = next((k for k in (req.position,req.purpose,req.kind,"*") if k in choices), None)
    selected = tuple(choices[key]) if key is not None else ()
    allowed = options
    if selected:
        prefix = tuple(map(value_key, selected))
        allowed = [o for o in options if tuple(map(value_key, o[:len(selected)])) == prefix]
    require(allowed,"incompatible" if options else "missing_implementation",req.position,
            selected,options,pending=not options)
    require(len(allowed)==1,"unbound",req.position,required=allowed,pending=True)
    name, version, block, path, channels = allowed[0]
    spec = dict(catalog.rules[name,version], path=path, channels=channels)
    if block is not None:
        spec["block_bytes"] = block
    if req.attributes.get("row_sum"):
        wire = req.attributes.get("wire_format", {})
        dtype = wire["format"].upper() if "format" in wire else req.attributes["dtype"]
        unit = byte_size((), dtype)
        spec["row_bytes"] = lcm(unit, spec.get("row_bytes", 1))
        for rule in spec.get("phases", (spec,)):
            service = rule.get("service", spec.get("service", {}))
            require(service and service.get("resources", True) and
                    ("resources" not in service or service.get("peaks")),
                    "missing_service", req.position, pending=True)
            require(rule.get("row_bytes", spec["row_bytes"]) % unit == 0 and
                    rule.get("block_bytes", spec.get("block_bytes", unit)) % unit == 0,
                    "block", req.position, required=unit, pending=True)
    return freeze(spec)


def _position(s, demand):
    target = s.calls[demand.target]
    return (s.graph.metadata.get("attempt",0), target.wave, target.stage, target.phase,
            target.layer, demand.target[0], demand.port, demand.scope,
            demand.block.value, demand.members, demand.kind)


def _gradient(s, series, training):
    demand = series[0].demand
    name = s.calls[demand.target].node.attrs["name"]
    outputs = {t.result.shard.rank:t.result for t in series}
    inputs = tuple(dict.fromkeys(x for t in series for x in t.sources))
    owners = s.parameters[name, demand.target[-1]]
    config = training.get("gradients", {})
    sync = config.get("sync","delayed")
    direct = name in config.get("direct",())
    require(sync in ("delayed","microbatch"), "sync", name)
    pos = _position(s,demand)
    batches = range(s.mesh.dims["M"]) if sync == "microbatch" else (None,)
    obj = s.graph.parameters[name]
    dtype = config.get("dtype",obj.dtype)
    stages = []
    for wave in batches:
        selected = tuple(m for m in inputs if wave is None or m.shard.version.positions[0] == wave)
        attrs = {"name":name,"sync":sync,"dtype":dtype,"wave":wave,"contributors":owners.contributors}
        seen = set()
        for material in selected:
            identity = (material.shard.rank,material.shard.version.positions[0])
            require(identity not in seen,"duplicate_gradient",pos,identity)
            seen.add(identity)
        require(len(seen) == len(owners.contributors)*(s.mesh.dims["M"] if wave is None else 1),
                "gradient_coverage",pos,len(seen))
        groups = {s.parameters[name,r].expansion for r in owners.contributors}
        partials = {}
        for group in sorted(groups):
            sizes = tuple(byte_size((s.parameters[name,r].resident.valid,),dtype) for r in group)
            local = tuple(m for m in selected if m.shard.rank in group)
            matrix = {(src, dst): size for src in group for dst, size in zip(group, sizes)} if direct else {}
            position = (*pos,wave,"shard",group)
            request = Request("Direct" if direct else "ReduceScatter", position,group,sum(sizes),
                              sizes,matrix,purpose="gradient",inputs=local,
                              attributes=attrs)
            stages.append(request)
            for rank in group:
                partials[rank] = position
        for group in sorted({s.parameters[name,r].replicas for r in partials}):
            rank = group[0]
            position = (*pos,wave,"replica",group)
            n = s.parameters[name,rank].resident.valid
            # Same-shard replicas must agree even with uneven sharding.
            require(all(s.parameters[name,r].resident.valid == n for r in group),
                    "gradient_coverage",position)
            stages.append(Request("AllReduce",position,group,byte_size((n,),dtype),
                                  purpose="replica",after=tuple(dict.fromkeys(partials[r] for r in group)),
                                  attributes=attrs))
    # Pure TP replicas did not contribute to the sum. Send the unique result to them.
    before = tuple(t.position for t in stages if t.purpose=="replica")
    missing = set(outputs)-set(owners.contributors)
    if missing:
        matrix = {}
        for rank in sorted(missing):
            group = s.mesh.groups[rank,"TP"]
            origin = next((r for r in group if r in owners.contributors),None)
            require(origin is not None,"gradient_coverage",name,rank)
            matrix[origin,rank] = byte_size((s.parameters[name,rank].resident.valid,),dtype)
        ranks = tuple(sorted({rank for pair in matrix for rank in pair}))
        stages.append(Request("P2P",(*pos,"replicate"),ranks,matrix=matrix,
                              purpose="broadcast_gradient",after=before,attributes={"name":name}))
        before = (stages[-1].position,)
    stages.append(Request("Finalize",(*pos,"final"),tuple(outputs),purpose="accumulate",
                          after=before,
                          outputs=tuple(outputs.values()),attributes={"name":name,"sync":sync}))
    return stages


def bucketize(requests, groups):
    requests = list(requests)
    if not groups:
        return requests
    groups = tuple(map(tuple, groups))
    owners = {name: i for i, names in enumerate(groups) for name in names}
    require(len(owners) == sum(map(len, groups)), "bucket_group", groups)
    batches = defaultdict(list)
    for req in requests:
        if req.purpose == "gradient" and req.attributes["name"] in owners:
            group = owners[req.attributes["name"]]
            batches[group, req.members, req.attributes["wave"]].append(req)
    require(len({k[0] for k in batches}) == len(groups), "bucket_group", groups)
    merged, replaced = {}, {}
    for (group, _, _), batch in batches.items():
        names = groups[group]
        actual = tuple(r.attributes["name"] for r in batch)
        require(len(actual) == len(names) and set(actual) == set(names)
                and len({r.attributes["dtype"] for r in batch}) == 1
                and all(r.kind == "ReduceScatter" and len(r.parts) == len(r.members) for r in batch),
                "bucket_group", names)
        anchor = batch[0]
        segments = tuple(r.parts for r in batch)
        parts = tuple(map(sum, zip(*segments)))
        inputs = tuple(m for r in batch for m in r.inputs)
        attrs = dict(anchor.attributes, bucket=actual, segments=segments)
        merged[anchor.position] = replace(anchor, size=sum(parts), parts=parts, inputs=inputs, attributes=attrs)
        replaced.update(dict.fromkeys((r.position for r in batch[1:]), anchor.position))
    result = []
    for req in requests:
        if req.position not in replaced:
            req = merged.get(req.position, req)
            after = tuple(replaced.get(p, p) for p in req.after)
            result.append(replace(req, after=after) if after != req.after else req)
    return result


def _first_use(recovery, requests):
    """Return per-member reader ordinals and submission-only group predecessors."""
    sharded = recovery.sharded
    waves = sharded.mesh.dims["M"]
    uses = defaultdict(dict)
    groups = defaultdict(list)
    before = defaultdict(dict)
    by_position = {r.position:r for r in requests}
    for position, constraints in sharded.mesh.config.get("submit_after",{}).items():
        require(position in by_position and all(p in by_position for p in constraints),
                "call",position,constraints)
        before[position].update(dict.fromkeys(constraints))

    # Repeated expert layers share a communication cursor. Number returns in
    # backward order so the first layer cannot reserve DMA ahead of its own dY.
    for pattern in sharded.mesh.config.get("patterns", ()):
        if "weighting" not in pattern.statistics:
            continue
        # dispatch() emits one inverse per forward exchange, in reverse order.
        for request in pattern.requests[len(pattern.requests) // 2:]:
            if len(request.position) == 5:
                attempt, wave, layer, _, _ = request.position
                groups[request.group, attempt, wave].append((-layer, request.position))

    @cache
    def first_reader(material):
        readers = []
        for kind,index,_ in recovery.readers.get(material,()):
            if kind=="transfer":
                indirect = first_reader(recovery.transfers[index].result)
                if indirect is not None:
                    readers.append(indirect)
                continue
            call = recovery.calls[index]
            local = sharded.calls[call.local]
            backward = local.phase == "backward" or call.purpose == "replay"
            unit = 2*waves if local.wave is None else 2*local.wave + int(backward)
            readers.append((unit,index))
        return min(readers,default=None)

    try:
        for request in requests:
            if request.kind not in ("Expand","H2D"):
                continue
            for output in request.outputs:
                first = first_reader(output)
                if first is None:
                    continue
                rank = output.shard.rank
                groups[request.group,rank].append((first,request.position))
                uses[request.position][rank] = first[1]
    finally:
        # The recursive cache otherwise holds its own closure and the recovery graph.
        del first_reader
    for queue in groups.values():
        previous = ()
        for _, batch in groupby(sorted(queue, key=itemgetter(0)), key=itemgetter(0)):
            current = [position for _, position in batch]
            for position in current:
                before[position].update(dict.fromkeys(previous))
            previous = current
    return uses,before


class CommunicationPlanner:
    def __init__(self, machine=None):
        self.machine = machine

    def requests(self, recovery):
        s = recovery.sharded
        cfg = s.mesh.config
        groups = defaultdict(list)
        for transfer in recovery.transfers:
            d = transfer.demand
            key = (d.target[0], d.sources) if d.kind == "GradientSum" else _position(s,d)
            groups[key,d.kind].append(transfer)
        reqs = []
        for (pos,kind), series in groups.items():
            if kind == "GradientSum":
                reqs.extend(_gradient(s,series,cfg))
            else:
                reqs.append(self._transfer(s,series,pos))
        reqs = bucketize(reqs,cfg.get("gradients",{}).get("buckets",()))
        libraries = defaultdict(dict)
        for call in recovery.calls:
            for (key,port),material in call.writes.items():
                local = s.calls[key]
                group = local.choice.declaration.get("collect",{}).get(port)
                if group is None:
                    continue
                team = s.mesh.group(local.rank,group,local.wave).members
                libraries[(key[:2],port,team,call.purpose,call.group)][local.rank] = material
        for ((node,wave),port,team,purpose,scope),materials in libraries.items():
            items = tuple(materials[r] for r in team)
            dtype = items[0].shard.version.dtype
            sizes = tuple(byte_size(tuple(a.valid for a in m.shard.indices), dtype) for m in items)
            index = Index(tuple(run for m in items for run in m.shard.indices[0].runs))
            values = tuple(MaterializationId(replace(m.shard,indices=(index,*m.shard.indices[1:])),
                                             "device","collect-"+purpose,m.ordinal) for m in items)
            position = (s.graph.metadata.get("attempt",0),wave,"library",node,port,team,purpose,scope)
            reqs.append(Request("AllGather",position,team,sum(sizes),sizes,inputs=items,outputs=values,
                                purpose="library",inverse="ReduceScatter",
                                attributes={"target":(node,wave,team[0])}))
        for key, local in s.calls.items():
            for src,move in local.choice.declaration.get("transfers",()):
                rank = src[-1]
                from ..hardware.performance import stages
                attrs = dict(source=rank,destination=local.rank)
                service, = stages(rank,(dict(move,**attrs),),cfg["training"],cfg["hardware"],local.phase)
                if service["discrete"].get("transport") == "dma":
                    engine = service["discrete"]["engines"]
                    if self.machine:
                        for endpoint in (s.calls[src],local):
                            device = self.machine.devices[endpoint.device]
                            require(device.get("dma",{}).get(engine), "missing_service", move["name"],
                                    (endpoint.rank, engine), pending=True)
                    service["discrete"].update(engines={(rank,engine):1,(local.rank,engine):1})
                impl = dict(id=move["name"],version=1,service=service,scope="packet")
                target = key[0]
                pos = 0,local.wave,move.get("ordinal",target),target,src,move["name"]
                reqs.append(Request("P2P",pos,(rank,local.rank),move["bytes"],purpose=move["name"],
                                    matrix={(rank,local.rank):move["bytes"]},
                                    attributes=dict(endpoints=(src,key),target=key,implementation=impl)))
            traits = local.node.traits
            if local.choice.declaration.get("kernel"):
                continue
            if "tp_reduce_bytes" in traits:
                group = s.mesh.groups[local.rank,"TP"]
                if local.rank != group[0]:
                    continue
                require(len(group) == local.node.attrs["columns"], "gram_group", key)
                n = traits["tp_reduce_bytes"]
            elif "reduce_bytes" in traits and local.rank == 0:
                group = s.mesh.physical
                n = traits["reduce_bytes"]
            else:
                continue
            if len(group) > 1:
                position = (s.graph.metadata.get("attempt",0),None,local.stage,"update",
                            local.layer,key[0],local.op,group)
                reqs.append(Request("AllReduce",position,group,n,purpose=local.op,
                                    attributes={"effect":key[0], "publish":traits.get("publish", False)}))
        for pattern in cfg.get("patterns",()):
            reqs.extend(pattern.requests)
        reqs.extend(cfg.get("requests",()))
        if enabled(s.graph):
            reqs = encode_requests(recovery, reqs)
        return self._dependencies(recovery, reqs)

    @staticmethod
    def _dependencies(recovery, requests):
        # Recovery emits producers before their readers, including replayed calls.
        previous = {m: (q.position,) for q in requests for m in q.outputs}
        originals = {}
        calls = recovery.calls if previous and any(q.inputs for q in requests) else ()
        for call in calls:
            deps = (*call.reads.values(),*call.after)
            local = recovery.sharded.calls[call.local]
            if local.node.traits.get("wait_forward") and local.node.forward is not None:
                key = (local.node.forward.index,local.wave,local.rank)
                deps += originals.get(key,())
            prior = tuple(dict.fromkeys(p for m in deps for p in previous.get(m, ())))
            if not prior:
                continue
            for material in call.writes.values():
                previous.setdefault(material, prior)
            if call.purpose == "original":
                originals[call.local] = tuple(call.writes.values())
        uses, submit_after = _first_use(recovery, requests)
        result = []
        for req in requests:
            before = dict.fromkeys((*req.after, *(p for m in req.inputs for p in previous.get(m, ())),
                                    *req.attributes.get("wait_all", ())))
            fields = {}
            if req.position in uses:
                fields["first_use"] = uses[req.position]
            if submit_after.get(req.position):
                fields["submit_after"] = tuple(submit_after[req.position])
            after = tuple(before)
            if fields or req.after != after:
                req = replace(req, after=after, attributes=dict(req.attributes, **fields))
            result.append(req)
        return result

    @staticmethod
    def _transfer(s, series, pos):
        d = series[0].demand
        team = d.members
        items = tuple(dict.fromkeys(m for t in series for m in t.sources))
        results = tuple(t.result for t in series)
        by_rank = {m.shard.rank:m.shard.indices for m in items}
        dtype = d.block.shard.version.dtype
        sizes, matrix = (), {}
        attrs = {"port":d.port, "scope":d.scope, "target":d.target, "name":d.block.parameter}
        n = byte_size(d.block.shape,dtype)
        if d.scope[:1] == ("rows",):
            attrs.update(row_sum=True, dtype=dtype, shape=d.block.shape)
            require(len(results) == len(team), "collective_mismatch", pos, pending=True)
        if d.kind == "Expand":
            layout = s.parameters
            fmt = s.mesh.config.get("formats",{}).get(d.block.parameter,{}).get("wire")
            sizes = tuple(byte_size((layout[d.block.parameter,r].resident.valid,),dtype,fmt) for r in team)
        elif d.kind in ("AllGather","ReduceScatter","AllReduce","P2P"):
            slices = {}
            for t in series:
                dst = t.result.shard.rank
                overlap = pieces(by_rank,t.result.shard.indices,dst,d.kind in ("ReduceScatter","AllReduce"))
                slices[dst] = overlap
                for src, box in overlap.items():
                    amount = byte_size(tuple(a.valid for a in box),dtype)
                    matrix[src,dst] = 1 if dtype=="effect" else amount
            attrs["pieces"] = slices
            if d.kind == "ReduceScatter":
                require(set(team) == slices.keys() == by_rank.keys(), "collective_mismatch", pos)
                sizes = tuple(matrix.get((team[0], rank), 0) for rank in team)
            elif d.kind == "AllGather":
                maxima = defaultdict(int)
                for (src, _), amount in matrix.items():
                    maxima[src] = max(maxima[src], amount)
                sizes = tuple(map(maxima.__getitem__, team))
        elif d.kind == "Context":
            sizes = tuple(byte_size(tuple(a.valid for a in by_rank[r]),dtype)
                          if r in by_rank else 0 for r in team)
        return Request(d.kind,pos,team,sum(sizes) if sizes else n,sizes,matrix,d.inverse,d.kind,inputs=items,outputs=results,
                       attributes=attrs)

    def _path(self, rule):
        if self.machine is None or rule.get("scope")=="packet":
            return rule.get("links")
        devices = tuple(self.machine.devices)

        def resolve(src, dst, wire, channel):
            fixed = rule.get("path")
            if isinstance(fixed, Mapping):
                endpoint = f"{src}>{dst}"
                require(endpoint in fixed, "unreachable", endpoint)
                fixed = fixed[endpoint]
            if isinstance(fixed, tuple):
                require(fixed, "path", (src, dst))
                fixed = fixed[channel % len(fixed)]
            options = self.machine.paths(devices[src],devices[dst],wire,fixed)
            return options if isinstance(options,Failure) else options[0]
        return resolve

    def launches(self, request, rule, serial):
        return tuple(ExchangeRule(rule).plan(request, resolve=self._path, serial=serial).launches())

    def number(self, requests, catalog, algorithms=None, migration=(), source="synthetic", bindings=None):
        positions = {}
        for req in requests:
            require(positions.setdefault(req.position,req)==req, "collective_mismatch", req.position)
        # The cursor constrains submission. Only the original data barriers in
        # Request.after may become waits for transmission or consumer completion.
        order = ordered({k:(*r.after,*r.attributes.get("submit_after",()))
                         for k,r in positions.items()})
        counts = defaultdict(int)
        plans, links = [], {}
        for key in order:
            require(key in positions,"call",key)
            req = positions[key]
            serial = counts[req.group]
            spec = bindings[key] if bindings is not None else select(req,catalog,algorithms or {})
            calls = self.launches(req, spec, serial)
            counts[req.group] += len(calls)
            plans.extend(calls)
            for output in req.outputs:
                require(output not in links,"duplicate_source",key)
                links[output] = len(plans)-1
        return ExchangePlans(plans,links,migration,source)
