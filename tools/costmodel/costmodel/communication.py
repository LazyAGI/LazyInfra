"""Layout demands to group-wide exchange records, independent of readiness times."""
from collections import defaultdict
from dataclasses import replace
from itertools import product
from math import prod

from .contracts import Failure, MaterializationId, freeze
from .exchange import ExchangePlans, ExchangeRule, Request, encoded, ordered, pieces
from .mesh import Incompatible, Index, require


BITS = {"bool": 8, "effect": 0, "FP8": 8, "FP16": 16, "BF16": 16,
        "FP32": 32, "FP64": 64, "int32": 32, "int64": 64, "uint32": 32,
        "uint64": 64, "int8": 8, "uint8": 8}


def byte_size(shape, dtype, fmt=None):
    if dtype == "effect":
        return 0
    if dtype not in BITS and not (fmt and fmt.get("bits")):
        raise Incompatible("format", dtype, pending=True)
    return encoded(prod(shape), BITS.get(dtype), fmt, shape[-1] if shape else None)


def _blocks(material):
    return tuple(a.valid for a in material.shard.indices)


def variants(catalog, req):
    rules = catalog.exchanges(req, req.members)
    options = []
    for rule in rules:
        if req.kind not in rule.get("kinds", (req.kind,)):
            continue
        for block, path, channels in product(rule.get("blocks", (rule.get("block_bytes"),)),
                                              rule.get("paths", (rule.get("path"),)),
                                              rule.get("widths", (rule.get("channels", 1),))):
            options.append((rule["id"],rule["version"],block,path,channels))
    return tuple(options)


def select(req, catalog, choices):
    if len(req.members) == 1 or req.kind=="Finalize":
        return freeze({"id":"local", "version":1})
    options = variants(catalog, req)
    key = next((k for k in (req.position,req.purpose,req.kind,"*") if k in choices), None)
    selected = tuple(choices[key]) if key is not None else ()
    allowed = [o for o in options if o[:len(selected)] == selected]
    if not allowed:
        raise Incompatible("missing_implementation" if not options else "incompatible",
                           req.position, selected, options, pending=not options)
    if len(allowed) > 1:
        raise Incompatible("unbound", req.position, required=allowed, pending=True)
    name, version, block, path, channels = allowed[0]
    spec = dict(catalog.rules[name,version], path=path, channels=channels)
    if block is not None:
        spec["block_bytes"] = block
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
            matrix = {(src,dst):sizes[i] for src in group for i,dst in enumerate(group)}
            position = (*pos,wave,"shard",group)
            request = Request("Direct" if direct else "ReduceScatter", position,group,sum(sizes),
                              sizes,matrix if direct else {},purpose="gradient",inputs=local,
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
    current = list(requests)
    for names in groups:
        candidates = defaultdict(list)
        for req in current:
            if req.purpose == "gradient" and req.attributes["name"] in names:
                candidates[req.members,req.attributes["wave"],req.kind].append(req)
        require(candidates,"bucket_group",names)
        replacements = {}
        for key, batch in candidates.items():
            require({r.attributes["name"] for r in batch} == set(names)
                    and len({r.attributes["dtype"] for r in batch}) == 1
                    and key[-1] == "ReduceScatter", "bucket_group",names)
            anchor = batch[0]
            parts = tuple(map(sum,zip(*(r.parts for r in batch))))
            inputs = tuple(m for r in batch for m in r.inputs)
            attrs = dict(anchor.attributes,bucket=tuple(names),segments=tuple(r.parts for r in batch))
            current[current.index(anchor)] = replace(anchor, size=sum(parts), parts=parts,
                                                      inputs=inputs,attributes=attrs)
            for req in batch[1:]:
                replacements[req.position] = anchor.position
                current.remove(req)
        current = [replace(r,after=tuple(replacements.get(p,p) for p in r.after)) for r in current]
    return current


def _unit(mesh, local, purpose):
    """First-use order within the chosen pipeline. Replays belong to the backward unit."""
    wave = local.wave
    backward = local.phase == "backward" or purpose == "replay"
    method = mesh.config.get("pipeline","free")
    waves = mesh.dims["M"]
    if wave is None:
        return 2*waves
    if method == "gpipe":
        return 2*waves-1-wave if backward else wave
    if method == "1f1b":
        warm = min(waves, mesh.dims["P"]-local.stage[0]-1)
        if backward:
            return min(warm+2*wave+1, waves+wave)
        return max(wave,2*wave-warm)
    # A stable tie-break for free/conditional units, with no device wait attached.
    return 2*wave+int(backward)


def _first_use(recovery, requests):
    """Return per-member reader ordinals and submission-only group predecessors."""
    sharded = recovery.sharded
    uses = defaultdict(dict)
    groups = defaultdict(list)
    before = defaultdict(dict)
    by_position = {r.position:r for r in requests}
    for position, constraints in sharded.mesh.config.get("submit_after",{}).items():
        require(position in by_position and all(p in by_position for p in constraints),
                "call",position,constraints)
        before[position].update(dict.fromkeys(constraints))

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
            readers.append((_unit(sharded.mesh,local,call.purpose),index))
        return min(readers,default=None)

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
    for queue in groups.values():
        previous = []
        current = []
        last = None
        for first,position in sorted(queue,key=lambda item:item[0]):
            if first!=last:
                previous,current = current,[]
                last = first
            before[position].update(dict.fromkeys(previous))
            current.append(position)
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
            key = _position(s,d),d.kind
            if d.kind == "GradientSum":
                key = (d.target[0], d.sources),d.kind
            groups[key].append(transfer)
        reqs = []
        for (_,kind), series in groups.items():
            if kind == "GradientSum":
                reqs.extend(_gradient(s,series,cfg))
            else:
                reqs.append(self._transfer(s,series))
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
            sizes = tuple(byte_size(_blocks(m),dtype) for m in items)
            index = Index(tuple(run for m in items for run in m.shard.indices[0].runs))
            values = tuple(MaterializationId(replace(m.shard,indices=(index,*m.shard.indices[1:])),
                                             "device","collect-"+purpose,m.ordinal) for m in items)
            position = (s.graph.metadata.get("attempt",0),wave,"library",node,port,team,purpose,scope)
            reqs.append(Request("AllGather",position,team,sum(sizes),sizes,inputs=items,outputs=values,
                                purpose="library",inverse="ReduceScatter",
                                attributes={"target":(node,wave,team[0])}))
        for key, local in s.calls.items():
            if local.rank != 0 or local.op not in ("GramSum","NormOverflow","Publish"):
                continue
            if local.op == "GramSum":
                width = local.node.attrs["columns"]
                group = s.mesh.groups[0,"TP"]
                require(len(group)==width,"gram_group",key)
                n = local.node.work.counts["elements"]*4
            else:
                group = s.mesh.physical
                n = 5 if local.op == "NormOverflow" else 1
            if len(group) > 1:
                position = (s.graph.metadata.get("attempt",0),None,local.stage,"update",
                            local.layer,key[0],local.op,group)
                reqs.append(Request("AllReduce",position,group,n,purpose=local.op,
                                    attributes={"effect":key[0]}))
        for pattern in cfg.get("patterns",()):
            reqs.extend(pattern.requests)
        reqs.extend(cfg.get("requests",()))
        return self._dependencies(recovery, reqs)

    @staticmethod
    def _dependencies(recovery, requests):
        produced = {m:q.position for q in requests for m in q.outputs}
        called = {m:c for c in recovery.calls for m in c.writes.values()}
        cache = {}

        def previous(m):
            if m not in cache:
                if m in produced:
                    cache[m] = (produced[m],)
                elif m in called:
                    call = called[m]
                    deps = (*call.reads.values(),*call.after)
                    local = recovery.sharded.calls[call.local]
                    if local.op=="LossGrad" and local.node.forward is not None:
                        key = (local.node.forward.index,local.wave,local.rank)
                        deps += tuple(m for t in recovery.calls if t.local==key
                                      and t.purpose=="original" for m in t.writes.values())
                    cache[m] = tuple(dict.fromkeys(k for origin in deps for k in previous(origin)))
                else:
                    cache[m] = ()
            return cache[m]

        uses,submit_after = _first_use(recovery,requests)
        result = []
        for req in requests:
            before = dict.fromkeys((*req.after,*(p for m in req.inputs for p in previous(m)),
                                    *req.attributes.get("wait_all",())))
            fields = dict(req.attributes)
            if req.position in uses:
                fields["first_use"] = uses[req.position]
            if submit_after.get(req.position):
                fields["submit_after"] = tuple(submit_after[req.position])
            result.append(replace(req,after=tuple(before),attributes=fields))
        return result

    @staticmethod
    def _transfer(s, series):
        d = series[0].demand
        pos = _position(s,d)
        team = d.members
        items = tuple(dict.fromkeys(m for t in series for m in t.sources))
        results = tuple(t.result for t in series)
        by_rank = {m.shard.rank:m.shard.indices for m in items}
        dtype = d.block.shard.version.dtype
        sizes, matrix = (), {}
        attrs = {"port":d.port, "scope":d.scope, "target":d.target, "name":d.block.parameter}
        n = byte_size(d.block.shape,dtype)
        if d.kind == "Expand":
            layout = s.parameters
            fmt = s.mesh.config.get("formats",{}).get(d.block.parameter,{}).get("wire")
            sizes = tuple(byte_size((layout[d.block.parameter,r].resident.valid,),dtype,fmt) for r in team)
            n = sum(sizes)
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
                sizes = tuple(next(matrix[src,r] for src in team) for r in team)
            elif d.kind == "AllGather":
                sizes = tuple(max((n for (src,_),n in matrix.items() if src == r),default=0) for r in team)
            if sizes:
                n = sum(sizes)
        elif d.kind == "Context":
            sizes = tuple(byte_size(tuple(a.valid for a in by_rank[r]),dtype)
                          if r in by_rank else 0 for r in team)
            n = sum(sizes)
        return Request(d.kind,pos,team,n,sizes,matrix,d.inverse,d.kind,inputs=items,outputs=results,
                       attributes=attrs)

    def _path(self, rule):
        if self.machine is None:
            return rule.get("links")
        devices = tuple(self.machine.devices)

        def resolve(src, dst, wire, channel):
            fixed = rule.get("path")
            if isinstance(fixed, tuple):
                fixed = fixed[channel % len(fixed)]
            options = self.machine.paths(devices[src],devices[dst],wire,fixed)
            return options if isinstance(options,Failure) else options[0]
        return resolve

    def expand(self, recovery, algorithms=None):
        try:
            return self.number(self.requests(recovery),recovery.sharded.catalog,algorithms or {},
                               recovery.sharded.mesh.migrations,recovery.source)
        except Incompatible as exc:
            return replace(exc.failure, work=recovery.sharded.graph.work)

    def number(self, requests, catalog, algorithms=None, migration=(), source="synthetic"):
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
            counts[req.group] += 1
            spec = select(req,catalog,algorithms or {})
            plan = ExchangeRule(spec).plan(req, path=self._path(spec),serial=serial)
            for output in req.outputs:
                require(output not in links,"duplicate_source",key)
                links[output] = len(plans)
            plans.append(plan)
        return ExchangePlans(plans,links,migration,source)
