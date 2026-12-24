"""Ordered physical groups, position maps and decision-visible CP allocation."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from math import prod

from .contracts import Failure, Record, freeze


class Incompatible(ValueError):
    def __init__(self, reason, location, actual=None, required=None, pending=False):
        status = "PENDING" if pending else "REJECTED"
        self.failure = Failure(status, reason, str(location), actual=actual, required=required)
        super().__init__(str(self.failure))


def require(condition, reason, location, actual=None, required=None):
    if not condition:
        raise Incompatible(reason, location, actual, required)


def bounds(size, degree, index):
    require(type(size) is int and size >= 0 and degree > 0 and 0 <= index < degree,
            "bounds", "slice", (size, degree, index))
    q, h = divmod(size, degree)
    start = index*q + min(index, h)
    return start, start + q + int(index < h)


@dataclass(frozen=True)
class Index(Record):
    """Ordered half-open runs. The inverse is defined only on visible coordinates."""
    runs: tuple
    pad: int = 0

    @classmethod
    def full(cls, size):
        return cls(((0, size, 1),))

    @classmethod
    def gather(cls, indices):
        runs = []
        for i in indices:
            if runs and runs[-1][1] == i:
                runs[-1] = (runs[-1][0], i+1, 1)
            else:
                runs.append((i, i+1, 1))
        return cls(runs)

    def __iter__(self):
        return chain.from_iterable(range(*run) for run in self.runs)

    @property
    def valid(self):
        return sum(len(range(*run)) for run in self.runs)

    @property
    def extent(self):
        return self.valid + self.pad

    def inverse(self, global_index):
        offset = 0
        for run in self.runs:
            group = range(*run)
            if global_index in group:
                return offset + group.index(global_index)
            offset += len(group)
        raise KeyError(global_index)

    def covers(self, other):
        if self.runs == other.runs:
            return True
        if len(self.runs) == 1 and self.runs[0][2] == 1:
            a, b, _ = self.runs[0]
            return all(a <= start and stop <= b for start, stop, _ in other.runs)
        owned = set(self)
        return all(i in owned for i in other)


def split_axis(size, degree, i, tail="equal", block=1, block_tail=False, location="axis"):
    start, stop = bounds(size, degree, i)
    require(tail in ("equal", "uneven", "pad"), "tail_mode", location, tail)
    require(size % degree == 0 or tail != "equal", "uneven", location, size, degree)
    length = stop-start
    physical = (size+degree-1)//degree if tail == "pad" else length
    require(type(block) is int and block > 0, "block", location, block)
    require(not physical % block or block_tail, "encoding_tail", location, physical, block)
    return Index(((start, stop, 1),), (-physical) % block + physical-length)


def split_positions(size, degree, i, pattern="continuous", shift=0):
    a, b = bounds(size, degree, i)
    if pattern == "continuous":
        return Index(((a, b, 1),))
    if pattern == "interleaved":
        return Index(((i, size, degree),))
    if pattern == "stagger":
        return Index.gather((x+shift) % size for x in range(a, b))
    if pattern == "mirror":
        # Pair the two ends, assigning any extra rows to the first shards.
        left = sum((bounds(size, degree, j)[1]-bounds(size, degree, j)[0]+1)//2 for j in range(i))
        right = size-(a-left)
        return Index(((left, left+(b-a+1)//2, 1), (right-(b-a)//2, right, 1)))
    require(isinstance(pattern, tuple) and len(pattern) == degree and
            sorted(chain.from_iterable(pattern)) == list(range(size)), "inverse", "positions", pattern)
    return Index.gather(pattern[i])


@dataclass(frozen=True)
class Slot(Record):
    wave: int
    index: int
    members: tuple
    samples: tuple
    durations: tuple = ()


@dataclass(frozen=True)
class Migration(Record):
    wave: int
    member: int
    before: tuple
    after: tuple
    kinds: tuple = ("create_group", "metadata", "indices", "data", "preserve_live")


def _waves(d, config):
    if not config.get("waves"):
        require(d["G"] == d["D"]*d["b"]*d["M"], "batch", "G", d["G"], d["D"]*d["b"]*d["M"])
        slots = []
        for m in range(d["M"]):
            for r in range(d["D"]):
                start = (m*d["D"]+r)*d["b"]
                slots.append(Slot(m, r, range_tuple(r*d["C"], d["C"]), range_tuple(start, d["b"])))
        return slots, ()
    count = d["D"]*d["C"]
    peaks = config.get("peaks", ())
    visible = config.get("visible", ())
    require(len(visible) == d["G"], "batch", "visible", len(visible), d["G"])
    require(len(peaks) == d["P"] and all(len(p) == count for p in peaks), "peaks", "waves")
    changes, candidates, last = [], {}, {}
    for index,item in enumerate(visible):
        require(type(item["length"]) is int and item["length"]>0,"length",index,item["length"])
        require("observed" not in item or item["observed"] < config.get("attempt",0),
                "visibility",index,item.get("observed"))
    for wave, groups in enumerate(config["waves"]):
        members = [i for g in groups for i in g["members"]]
        require(sorted(members) == list(range(count)), "cp_members", wave, members)
        for k, group in enumerate(groups):
            team = group["members"]
            lo = group.get("min_length",0)
            hi = group.get("max_length",lo)
            require(0 <= lo <= hi,"length",(wave,k),(lo,hi))
            require(team and type(group["quota"]) is int and group["quota"] >= 0, "quota", (wave, k))
            candidates[wave, k] = group
            for i in team:
                if i in last and last[i] != team:
                    changes.append(Migration(wave, i, last[i], team))
                last[i] = team
    quota = sum(g["quota"] for g in candidates.values())
    require(quota == d["G"], "quota", "waves", quota, d["G"])

    def estimate(item, team):
        terms = []
        for p, stage in enumerate(peaks):
            work = item["work"]
            if isinstance(work, tuple):
                work = work[p]
            for kind, amount in work.items():
                rate = sum(stage[j].get(kind, 0) for j in team)
                require(amount >= 0 and rate > 0, "peaks", (p, kind), rate)
                terms.append(Fraction(str(amount)) / Fraction(str(rate)))
        require(terms, "work", "visible")
        return max(terms)

    allocations = defaultdict(list)
    durations = defaultdict(list)
    for sample in sorted(range(len(visible)), key=lambda i: (-estimate(visible[i], (0,)), i)):
        item = visible[sample]
        legal = []
        for key, g in candidates.items():
            if (len(allocations[key]) < g["quota"] and
                    g.get("min_length", 0) <= item["length"] <= g.get("max_length", item["length"])):
                delta = estimate(item, g["members"])
                legal.append((sum(durations[key])+delta, key, delta))
        require(legal, "no_slot", ("sample", sample), item["length"])
        total, key, delta = min(legal)
        allocations[key].append(sample)
        durations[key].append(delta)
    return [Slot(*key, g["members"], allocations[key], durations[key]) for key, g in candidates.items()], changes


def range_tuple(start, size):
    return tuple(range(start, start+size))


def _permutation(values, size, reason, location):
    require(len(values) == size and all(type(i) is int for i in values)
            and sorted(values) == list(range(size)), reason, location, values, size)


def _axes(dimensions, ids):
    groups = {}
    for axis, width in enumerate(dimensions):
        stride = prod(dimensions[axis+1:])
        for j, rank in enumerate(ids):
            base = j - (j//stride % width)*stride
            groups[rank, axis] = ids[base:base+width*stride:stride]
    return groups


@dataclass(frozen=True)
class RankGroup(Record):
    kind: str
    members: tuple
    ordinal: int


@dataclass(frozen=True)
class Mesh(Record):
    dims: Mapping
    config: Mapping
    physical: tuple
    coordinates: Mapping
    groups: Mapping
    stages: tuple
    slots: tuple
    migrations: tuple
    expert_map: Mapping
    tables: Mapping

    @classmethod
    def build(cls, config):
        cfg = freeze(config)
        d = {k:cfg.get(k, 1) for k in ("P","D","C","T","F","U","E","J","b","M")}
        size = d["D"]*d["C"]
        per = size*d["T"]
        d["N"] = cfg.get("N", d["P"]*per)
        d["R"] = cfg.get("R", size//max(1,d["F"]))
        d["K"] = cfg.get("K", per//max(1,d["U"]*d["E"]*d["J"]))
        d["G"] = cfg.get("G", d["D"]*d["b"]*d["M"])
        for key, v in d.items():
            require(type(v) is int and v >= 1, "degree", key, v)
        require(d["N"] == d["P"]*per, "mesh_size", "N", d["N"], d["P"]*per)
        require(d["F"]*d["R"] == size, "sharding", "F*R", d["F"]*d["R"], size)
        shape = tuple(d[k] for k in "KJEU")
        require(prod(shape) == per, "expert_mesh", "KJEU", prod(shape), per)
        ids = cfg.get("mapping", tuple(range(d["N"])))
        _permutation(ids, d["N"], "mapping", "physical")
        raw = _axes(tuple(d[k] for k in "PDCT"), ids)
        groups = {}
        coord = {}
        for rank in ids:
            for j, name in enumerate(("PP","DP","CP","TP")):
                groups[rank, name] = raw[rank,j]
            groups[rank,"SP"] = groups[rank,"TP"]
            coord[rank] = tuple(raw[rank,j].index(rank) for j in range(4))
        tables = {}
        expert_map = {}
        for p in range(d["P"]):
            stage = ids[p*per:(p+1)*per]
            ordered = cfg.get("shard_order",{}).get(p,stage)
            require(sorted(ordered)==sorted(stage),"shard_owner",p,ordered)
            for j,member in enumerate(ordered):
                require(coord[member][-1]==j%d["T"],"shard_owner",p,member)
            ordinary = _axes((d["R"], d["F"], d["T"]), ordered)
            experts = cfg.get("expert_order", {}).get(p, stage)
            require(sorted(experts)==sorted(stage), "expert_owner", ("expert_order",p), experts)
            ex = _axes(shape, experts)
            domain = _axes((d["K"]*d["J"], d["U"]*d["E"]), experts)
            for rank in stage:
                groups[rank,"F"] = ordinary[rank,1]
                groups[rank,"R"] = ordinary[rank,0]
                groups[rank,"dispatch"] = domain[rank,1]
                for j, name in enumerate("KJEU"):
                    groups[rank,name] = ex[rank,j]
            for name, t in cfg.get("tables",{}).items():
                if t.get("stage",0) != p:
                    continue
                l, r = t["L"], t["Rt"]
                require(l > 0 and r > 0 and l*r == per, "table_mesh", name, l*r, per)
                tg = _axes((r,l),stage)
                rows = t["rows"]
                require(rows >= 0, "rows", name, rows)
                mapping = t.get("row_map")
                if mapping is not None:
                    require(len(mapping)==r, "table_owner", name)
                    for replica in mapping:
                        require(len(replica)==l, "table_owner", name)
                        _permutation(tuple(chain.from_iterable(replica)), rows, "table_owner", name)
                for i, rank in enumerate(stage):
                    replica, shard = divmod(i, l)
                    groups[rank,"L."+name] = tg[rank,1]
                    groups[rank,"Rt."+name] = tg[rank,0]
                    tables[name,rank] = (Index.gather(mapping[replica][shard]) if mapping is not None
                                         else split_axis(rows,l,shard,"uneven"))
        for name, t in cfg.get("tables",{}).items():
            require(0 <= t.get("stage",0) < d["P"], "stage", name)
        for layer, placement in cfg.get("expert_map",{}).items():
            require(len(placement)==d["E"], "expert_owner", layer)
            _permutation(tuple(chain.from_iterable(placement)),cfg.get("experts",384),"expert_owner",layer)
            expert_map[layer] = placement
        if not expert_map:
            require(cfg.get("experts",384) % d["E"] == 0, "uneven", "experts")
        for (rank, kind), members in groups.items():
            if kind in ("TP","U") and members[0]==rank and len(members)>1:
                domains = cfg.get(kind+"_domains",cfg.get("domains",()))
                require(any(set(members).issubset(domain) for domain in domains),
                        "high_speed", kind, members, domains)
        layers = cfg.get("layers", d["P"])
        virtual = cfg.get("virtual",1)
        ns = d["P"]*virtual
        require(virtual > 0 and layers >= ns,"stage","layers",layers,ns)
        cuts = (0,*cfg.get("cuts",tuple(bounds(layers,ns,j)[0] for j in range(1,ns))),layers)
        require(len(cuts)==ns+1 and all(a<b for a,b in zip(cuts,cuts[1:])), "stage","cuts",cuts)
        stages = [(s % d["P"],s // d["P"]) for s,(a,b) in enumerate(zip(cuts,cuts[1:]))
                  for _ in range(a,b)]
        slots, migrations = _waves(d,cfg)
        if cfg.get("waves"):
            d["M"] = len(cfg["waves"])
        mesh = cls(d,cfg,ids,coord,groups,stages,slots,migrations,expert_map,tables)
        mesh.validate_heads()
        return mesh

    def group(self, rank, kind, wave=None):
        members = self.groups[rank,kind]
        if kind == "CP" and wave is not None:
            stage, _, _, tp = self.coordinates[rank]
            members = tuple(self.rank(stage, i, tp) for i in self.slot(rank,wave).members)
        return RankGroup(kind,members,members.index(rank))

    def rank(self, stage, member, tp):
        return self.physical[(stage*self.dims["D"]*self.dims["C"]+member)*self.dims["T"]+tp]

    def slot(self, rank, wave):
        p, d, c, t = self.coordinates[rank]
        return next(s for s in self.slots if s.wave==wave and d*self.dims["C"]+c in s.members)

    def validate_heads(self):
        cfg = self.config
        single = cfg.get("kv_heads") == 1
        for width in {len(s.members) for s in self.slots}:
            factors = cfg.get("cp_factors",(width,1) if cfg.get("cp")=="ulysses" else (1,width))
            require(len(factors)==2 and min(factors)>0 and prod(factors)==width,
                    "cp_factors","CP",factors,width)
            if single and (self.dims["T"]>1 or factors[0]>1):
                require(cfg.get("kv_inverse")=="sum" and cfg.get("kv_mode") in ("replicate","repeat"),
                        "single_kv_inverse","KV",cfg.get("kv_inverse"),"sum")
            for key, degree in (("heads", self.dims["T"]*factors[0]),("kv_heads",factors[0]),
                                ("output_groups",self.dims["T"]),("vocab",self.dims["T"]),
                                ("intermediate",self.dims["U"])):
                if key in cfg and not (key=="kv_heads" and single):
                    split_axis(cfg[key],degree,0,cfg.get("tails",{}).get(key,"equal"),location=key)

    def expert_ids(self, rank, layer):
        ordinal = self.group(rank,"E").ordinal
        if layer in self.expert_map:
            return self.expert_map[layer][ordinal]
        count = self.config.get("experts",384)
        return tuple(split_axis(count,self.dims["E"],ordinal,location=("layer",layer)))

    def expert_destinations(self, rank, layer, expert):
        for target in self.groups[rank,"E"]:
            if expert in self.expert_ids(target,layer):
                return self.groups[target,"U"]
        raise Incompatible("expert_owner",layer,expert)

    def table_rows(self, name, rank):
        if (name,rank) not in self.tables:
            raise Incompatible("missing_table", name, rank, pending=True)
        return self.tables[name,rank]

    def table_target(self, name, requester, row):
        self.table_rows(name,requester)
        for owner in self.groups[requester,"L."+name]:
            try:
                self.table_rows(name,owner).inverse(row)
                return owner
            except KeyError:
                pass
        raise Incompatible("table_owner",name,row)

    def table_replicas(self, name, rank, row):
        self.table_rows(name,rank)
        return tuple(self.table_target(name,member,row) for member in self.groups[rank,"Rt."+name])

    def lookup_requests(self, name, requests):
        # Keep actual references distinct even when a single reply can be shared.
        grouped = defaultdict(list)
        for requester, row, reference in requests:
            owner = self.table_target(name,requester,row)
            grouped[requester,owner,row].append(reference)
        return freeze(grouped)

    def dispatcher(self, rank, holdings, hidden):
        group = self.groups[rank,"TP"]
        for member in group:
            if holdings.get(member) == (0,hidden):
                return member, ()
        cursor = 0
        chosen = []
        for start, end, member in sorted((*holdings[m],m) for m in group if m in holdings):
            require(start==cursor and end>start,"hidden_gap",rank,(start,end),cursor)
            chosen.append(member)
            cursor = end
        require(cursor==hidden and chosen,"hidden_gap",rank,cursor,hidden)
        first = next(m for m in group if m in chosen)
        return first, tuple(m for m in chosen if m!=first)

    def route_slots(self, rank, layer, holdings, hidden, experts):
        """Keep token slot order, including multiple routes into one destination."""
        owner,parts = self.dispatcher(rank,holdings,hidden)
        slots = tuple((slot,expert,self.expert_destinations(owner,layer,expert))
                      for slot,expert in enumerate(experts))
        return owner,parts,slots

    def kv_path(self, rank, source_layer, consumer_layer):
        source = self.stages[source_layer][0]
        destination = self.stages[consumer_layer][0]
        _, d, c, t = self.coordinates[rank]
        origin = t if self.config.get("kv_mode")=="repeat" else self.config.get("kv_source",0)
        require(0 <= origin < self.dims["T"],"kv_source",rank,origin)
        member = d*self.dims["C"]+c
        return self.rank(source,member,origin),self.rank(destination,member,origin)

    def kv_gradients(self, source_layer, contributions):
        by_source = defaultdict(list)
        seen = set()
        for rank, consumer_layer, query_key in contributions:
            require((consumer_layer,query_key) not in seen,"duplicate_gradient",rank,query_key)
            seen.add((consumer_layer,query_key))
            owner,_ = self.kv_path(rank,source_layer,consumer_layer)
            by_source[owner].append(query_key)
        return freeze(by_source)

def visible_load(pack, stages, window=128):
    """Decision-time work per stage. Coefficients include all required forward and VJP terms.

    No route table is passed here. Unknown experts use six uniformly distributed
    routes per valid position. Attention uses a document-local visibility bound.
    """
    valid = len(pack.valid)
    require(window>0,"length","window",window)
    # Sliding windows must not count keys in the previous document.
    pairs = 0
    left = 0
    doc = 0
    for right, pos in enumerate(pack.valid):
        while pos >= pack.documents[doc][1]:
            doc += 1
        while pack.valid[left] < max(pack.documents[doc][0],pos-window+1):
            left += 1
        pairs += right-left+1
    units = {"positions":valid, "routes":6*valid, "window_pairs":pairs,
             "supervised":sum(w>0 for _,_,w in pack.labels),
             "patches":sum(prod(image.grid) for image in pack.images),
             "image_pairs":sum(prod(image.grid)**2 for image in pack.images),
             "merged":sum(len(image.merge) for image in pack.images)}
    work = []
    for stage in stages:
        costs = {}
        for resource, terms in stage.items():
            total = 0
            for metric, multiplier in terms.items():
                require(metric in units and multiplier>=0,"visibility",metric)
                total += units[metric]*multiplier
            costs[resource] = total
        work.append(costs)
    return freeze(dict(length=pack.capacity,work=work))
