"""Ordered physical groups, position maps and decision-visible CP allocation."""
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from fractions import Fraction
from functools import cached_property
from itertools import chain, product
from math import prod
from types import MappingProxyType

from ..common.contracts import FrozenRecord, freeze, require
from ..common.units import ratio
from ..hardware.performance import primitive_duration


def _positive(value):
    return type(value) is int and value > 0


def bounds(size, degree, index):
    require(type(size) is int and size >= 0 and _positive(degree) and type(index) is int and 0 <= index < degree,
            "bounds", "slice", (size, degree, index))
    q, h = divmod(size, degree)
    start = index*q + min(index, h)
    return start, start + q + int(index < h)


class Index(FrozenRecord):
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
            span = range(*self.runs[0])
            return all(not part or part[0] in span and part[-1] in span
                       for part in (range(*run) for run in other.runs))
        return set(self).issuperset(other)


def split_axis(size, degree, i, tail="equal", block=1, block_tail=False, location="axis"):
    start, stop = bounds(size, degree, i)
    require(tail in ("equal", "uneven", "pad"), "tail_mode", location, tail)
    require(size % degree == 0 or tail != "equal", "uneven", location, size, degree)
    length = stop-start
    physical = (size+degree-1)//degree if tail == "pad" else length
    require(_positive(block) and type(block_tail) is bool, "block", location, (block, block_tail))
    require(not physical % block or block_tail, "encoding_tail", location, physical, block)
    return Index(((start, stop, 1),), (-physical) % block + physical-length)


def split_positions(size, degree, i, pattern="continuous", shift=0):
    a, b = bounds(size, degree, i)
    if pattern == "continuous":
        return Index(((a, b, 1),))
    if pattern == "interleaved":
        return Index(((i, size, degree),))
    if pattern == "stagger":
        require(type(shift) is int, "inverse", "shift", shift)
        if a == b:
            return Index(())
        start = (a + shift) % size
        end = start + b - a
        runs = ((start, min(size, end), 1),)
        return Index((*runs, (0, end - size, 1)) if end > size else runs)
    if pattern == "mirror":
        # Pair the two ends, assigning any extra rows to the first shards.
        q, extra = divmod(size,degree)
        left = i*((q+1)//2) + (min(i,extra) if q%2==0 else 0)
        right = size-(a-left)
        return Index(((left, left+(b-a+1)//2, 1), (right-(b-a)//2, right, 1)))
    require(isinstance(pattern, tuple) and len(pattern) == degree and all(isinstance(p, tuple) for p in pattern),
            "inverse", "positions", pattern)
    _permutation(tuple(chain.from_iterable(pattern)), size, "inverse", "positions")
    return Index.gather(pattern[i])


class Slot(FrozenRecord):
    wave: int
    index: int
    members: tuple
    samples: tuple
    durations: tuple = ()


class Migration(FrozenRecord):
    wave: int
    member: int
    before: tuple
    after: tuple
    kinds: tuple = ("create_group", "metadata", "indices", "data", "preserve_live")


def _waves(d, config):
    if not config.get("waves"):
        require(d["G"] == d["D"]*d["b"]*d["M"], "batch", "G", d["G"], d["D"]*d["b"]*d["M"])
        return [Slot(m,r,range_tuple(r*d["C"],d["C"]),range_tuple((m*d["D"]+r)*d["b"],d["b"]))
                for m in range(d["M"]) for r in range(d["D"])], ()
    count = d["D"]*d["C"]
    peaks = config.get("peaks", ())
    visible = config.get("visible", ())
    require(len(visible) == d["G"], "batch", "visible", len(visible), d["G"])
    require(len(peaks) == d["P"] and all(len(p) == count for p in peaks), "peaks", "waves")
    def resources(stages):
        result = {}
        for p, stage in enumerate(stages):
            require(isinstance(stage, Mapping), "work", p)
            for resource, value in stage.items():
                require(type(value) in (int, float, Fraction) and value >= 0, "peaks", (p, resource), value)
                if value:
                    result[p, resource] = ratio(value)
        return result

    speeds = [resources(stages) for stages in zip(*peaks)]
    reference = {k: v for device in reversed(speeds) for k, v in device.items()}
    attempt = config.get("attempt", 0)
    work = []
    for index, item in enumerate(visible):
        require(_positive(item["length"]), "length", index, item["length"])
        if "observed" in item:
            observed = item["observed"]
            require(type(observed) is int and type(attempt) is int and 0 <= observed < attempt,
                    "visibility", index, observed)
        stages = item["work"]
        if isinstance(stages, Mapping):
            stages = (stages,) * d["P"]
        require(isinstance(stages, tuple) and len(stages) == d["P"] and any(stages), "work", index)
        amounts = resources(stages)
        require(amounts.keys() <= reference.keys(), "peaks", index)
        work.append(amounts)

    changes, candidates, last, rates = [], {}, {}, {}
    for wave, groups in enumerate(config["waves"]):
        members = [i for g in groups for i in g["members"]]
        _permutation(members, count, "cp_members", wave)
        for k, group in enumerate(groups):
            team = group["members"]
            lo = group.get("min_length",0)
            hi = group.get("max_length",lo)
            require(type(lo) is type(hi) is int and 0 <= lo <= hi,"length",(wave,k),(lo,hi))
            require(team and type(group["quota"]) is int and group["quota"] >= 0, "quota", (wave, k))
            candidates[wave, k] = group
            speed = rates[wave, k] = Counter()
            for i in team:
                speed.update(speeds[i])
                if i in last and last[i] != team:
                    changes.append(Migration(wave, i, last[i], team))
                last[i] = team
    quota = sum(g["quota"] for g in candidates.values())
    require(quota == d["G"], "quota", "waves", quota, d["G"])

    allocated = {key: {} for key in candidates}
    totals = Counter()

    def assign(sample):
        # Preserve the greedy choice. Only visit occupants of full slots if
        # no direct placement works, then move along the shortest free path.
        pending = deque([(None, (sample,))])
        path = {}
        while pending:
            previous, occupants = pending.popleft()
            for i in occupants:
                length = visible[i]["length"]
                options = []
                for key, group in candidates.items():
                    if key in path or not group.get("min_length", 0) <= length <= group.get("max_length", length):
                        continue
                    if not work[i].keys() <= rates[key].keys():
                        continue
                    delta = primitive_duration(work[i], rates[key])
                    if len(allocated[key]) < group["quota"]:
                        options.append((totals[key] + delta, key, delta))
                    else:
                        path[key] = i, previous, delta
                        pending.append((key, allocated[key]))
                if not options:
                    continue
                _, key, delta = min(options)
                path[key] = i, previous, delta
                while key is not None:
                    mover, prior, duration = path[key]
                    allocated[key][mover] = duration
                    totals[key] += duration
                    if prior is not None:
                        totals[prior] -= allocated[prior].pop(mover)
                    key = prior
                return
        require(False, "no_slot", ("sample", sample), visible[sample]["length"])

    for sample in sorted(range(len(work)), key=lambda i: -primitive_duration(work[i], reference)):
        assign(sample)
    return [Slot(*key, group["members"], tuple(allocated[key]), tuple(allocated[key].values()))
            for key, group in candidates.items()], changes


def range_tuple(start, size):
    return tuple(range(start, start+size))


def _permutation(values, expected, reason, location):
    domain = range(expected) if type(expected) is int else expected
    require(len(values) == len(domain) and all(type(i) is int for i in values)
            and sorted(values) == sorted(domain), reason, location, values, expected)


def _owners(shards):
    """Invert a validated permutation without expanding uniform tables."""
    owners = [None] * sum(map(len, shards))
    for i, rows in enumerate(shards):
        for row in rows:
            owners[row] = i
    return tuple(owners)


def _axes(dimensions, ids, names):
    groups = {}
    for axis, (name, width) in enumerate(zip(names, dimensions)):
        if name is None:
            continue
        stride = prod(dimensions[axis+1:])
        for start in range(0, len(ids), width * stride):
            stop = start + width * stride
            for offset in range(stride):
                members = ids[start + offset:stop:stride]
                for rank in members:
                    groups[rank, name] = members
    return groups


class RankGroup(FrozenRecord):
    kind: str
    members: tuple
    ordinal: int


class Mesh(FrozenRecord):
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
    def build(cls, config, routers=None, packs=()):
        if routers:
            counts = {layer: e for layer, (e, _) in routers.items()}
            supplied = config.get("experts", counts)
            require(supplied == counts or type(supplied) is int and set(counts.values()) == {supplied},
                    "expert_count", "experts", supplied, counts)
            config = dict(config, experts=counts)
        cfg = freeze(config)
        if "positions" in cfg:
            pattern = cfg["positions"]
            require(cfg.get("pattern", pattern) == pattern, "conflict", "positions", pattern, cfg.get("pattern"))
            config = dict(cfg)
            config["pattern"] = config.pop("positions")
            cfg = freeze(config)
        d = {k:cfg.get(k, 1) for k in ("P","D","C","T","F","U","E","J","b","M")}
        require(type(cfg.get("SP", False)) is bool, "schema", "SP")
        for key in (*d, "N", "R", "K", "G", "layers", "virtual"):
            require(_positive(cfg.get(key, 1)), "degree", key, cfg.get(key))
        if cfg.get("waves"):
            d["M"] = len(cfg["waves"])
            require(cfg.get("M", d["M"]) == d["M"], "batch", "M", cfg.get("M"), d["M"])
        size = d["D"]*d["C"]
        per = size*d["T"]
        d["N"] = cfg.get("N", d["P"]*per)
        d["R"] = cfg.get("R", size//d["F"])
        d["K"] = cfg.get("K", per//(d["U"]*d["E"]*d["J"]))
        d["G"] = cfg.get("G", d["D"]*d["b"]*d["M"])
        require(d["N"] == d["P"]*per, "mesh_size", "N", d["N"], d["P"]*per)
        require(d["F"]*d["R"] == size, "sharding", "F*R", d["F"]*d["R"], size)
        shape = tuple(d[k] for k in "KJEU")
        require(prod(shape) == per, "expert_mesh", "KJEU", prod(shape), per)
        ids = cfg.get("mapping", tuple(range(d["N"])))
        _permutation(ids, d["N"], "mapping", "physical")
        axes = ("PP", "DP", "CP", "TP")
        shape_pdct = tuple(d[k] for k in "PDCT")
        groups = _axes(shape_pdct, ids, axes)
        groups.update({(rank,"SP"):groups[rank,"TP"] for rank in ids})
        coord = dict(zip(ids, product(*map(range, shape_pdct)), strict=True))
        tables = {}
        expert_map = cfg.get("expert_map", {})
        for name in ("shard_order", "expert_order"):
            for stage in cfg.get(name, {}):
                require(type(stage) is int and 0 <= stage < d["P"], "stage", name, stage)
        for name, t in cfg.get("tables", {}).items():
            stage = t.get("stage", 0)
            require(type(stage) is int and 0 <= stage < d["P"], "stage", name, stage)
        for p in range(d["P"]):
            stage = ids[p*per:(p+1)*per]
            ordered = cfg.get("shard_order",{}).get(p,stage)
            if ordered is not stage:
                _permutation(ordered, stage, "shard_owner", p)
                for j, member in enumerate(ordered):
                    require(coord[member][-1]==j%d["T"],"shard_owner",p,member)
            groups.update(_axes((d["R"], d["F"], d["T"]), ordered, ("R", "F", None)))
            experts = cfg.get("expert_order", {}).get(p, stage)
            if experts is not stage:
                _permutation(experts, stage, "expert_owner", p)
            groups.update(_axes(shape, experts, "KJEU"))
            groups.update(_axes((d["K"]*d["J"], d["U"]*d["E"]), experts, (None, "dispatch")))
            for name, t in cfg.get("tables",{}).items():
                if t.get("stage",0) != p:
                    continue
                l, r = t["L"], t["Rt"]
                require(_positive(l) and _positive(r) and l*r == per, "table_mesh", name, (l,r), per)
                groups.update(_axes((r, l), stage, ("Rt."+name, "L."+name)))
                rows = t["rows"]
                require(type(rows) is int and rows >= 0, "rows", name, rows)
                mapping = t.get("row_map")
                if mapping is not None:
                    require(len(mapping)==r, "table_owner", name)
                    for replica in mapping:
                        require(len(replica)==l, "table_owner", name)
                        _permutation(tuple(chain.from_iterable(replica)), rows, "table_owner", name)
                for i, rank in enumerate(stage):
                    replica, shard = divmod(i, l)
                    tables[name,rank] = (Index.gather(mapping[replica][shard]) if mapping is not None
                                         else split_axis(rows,l,shard,"uneven"))
        counts = cfg.get("experts", {})
        if not isinstance(counts, Mapping):
            counts = dict.fromkeys(expert_map or (0,), counts)
        require(expert_map.keys() <= counts.keys(), "expert_owner", "expert_map")
        for layer, count in counts.items():
            require(type(count) is int and count > 0, "expert_count", layer)
            if layer in expert_map:
                placement = expert_map[layer]
                require(len(placement) == d["E"], "expert_owner", layer)
                _permutation(tuple(chain.from_iterable(placement)), count, "expert_owner", layer)
            else:
                require(count % d["E"] == 0, "uneven", layer)
        for kind in ("TP", "U"):
            domains = cfg.get(kind+"_domains", cfg.get("domains", ()))
            require(all(type(i) is int for domain in domains for i in domain), "high_speed", kind, domains)
            available = tuple(map(frozenset, domains))
            for rank in ids:
                members = groups[rank, kind]
                if members[0] == rank and len(members) > 1:
                    require(any(domain.issuperset(members) for domain in available),
                            "high_speed", kind, members, domains)
        layers = cfg.get("layers", d["P"])
        virtual = cfg.get("virtual",1)
        ns = d["P"]*virtual
        require(layers >= ns,"stage","layers",layers,ns)
        cuts = (0,*cfg.get("cuts",tuple(bounds(layers,ns,j)[0] for j in range(1,ns))),layers)
        require(len(cuts)==ns+1 and all(type(a) is int and a < b for a,b in zip(cuts,cuts[1:])),
                "stage","cuts",cuts)
        stages = [(s % d["P"],s // d["P"]) for s,(a,b) in enumerate(zip(cuts,cuts[1:]))
                  for _ in range(a,b)]
        if packs and cfg.get("waves"):
            if "visible" not in cfg and "work_terms" in cfg:
                choices = [0] * d["P"]
                for layer, (_, k) in (routers or {}).items():
                    choices[stages[layer][0]] += k
                cfg = freeze(dict(cfg, visible=[visible_load(p, cfg["work_terms"], choices) for p in packs]))
            visible = cfg.get("visible", ())
            require(len(visible) == len(packs) and all(item["length"] == p.capacity for item, p in zip(visible, packs)),
                    "length", "visible")
        slots, migrations = _waves(d,cfg)
        mesh = cls(d,cfg,ids,coord,groups,stages,slots,migrations,expert_map,tables)
        mesh.validate_heads()
        return mesh

    def group(self, rank, kind, wave=None):
        members = self.groups[rank,kind]
        if kind == "CP" and wave is not None and self.config.get("waves"):
            stage, _, _, tp = self.coordinates[rank]
            members = tuple(self.rank(stage, i, tp) for i in self.slot(rank,wave).members)
        return RankGroup(kind,members,members.index(rank))

    def rank(self, stage, member, tp):
        return self.physical[(stage*self.dims["D"]*self.dims["C"]+member)*self.dims["T"]+tp]

    @cached_property
    def _wave_slots(self):
        return MappingProxyType({(s.wave, i): s for s in self.slots for i in s.members})

    def slot(self, rank, wave):
        require(type(wave) is int and 0 <= wave < self.dims["M"], "bounds", "wave", wave)
        _, d, c, _ = self.coordinates[rank]
        if not self.config.get("waves"):
            return self.slots[wave * self.dims["D"] + d]
        return self._wave_slots[wave, d * self.dims["C"] + c]

    def validate_heads(self, heads=None, kv_heads=None):
        cfg = self.config
        if heads is not None:
            cfg = dict(cfg, heads=heads, kv_heads=kv_heads)
        for key in ("heads", "kv_heads"):
            if key in cfg:
                require(_positive(cfg[key]), "degree", key, cfg[key])
        require(cfg.get("kv_mode") in (None, "replicate", "repeat"), "kv_mode", "KV", cfg.get("kv_mode"))
        source = cfg.get("kv_source", 0)
        require(type(source) is int and 0 <= source < self.dims["T"], "kv_source", "KV", source)
        single = cfg.get("kv_heads") == 1
        for width in {len(s.members) for s in self.slots}:
            factors = cfg.get("cp_factors",(width,1) if cfg.get("cp")=="ulysses" else (1,width))
            require(isinstance(factors, tuple) and len(factors)==2 and all(map(_positive, factors)) and prod(factors)==width,
                    "cp_factors","CP",factors,width)
            if single and (self.dims["T"]>1 or factors[0]>1):
                require(cfg.get("kv_inverse")=="sum" and cfg.get("kv_mode") in ("replicate","repeat"),
                        "single_kv_inverse","KV",cfg.get("kv_inverse"),"sum")
            for key, degree in (("heads", self.dims["T"]*factors[0]),("kv_heads",factors[0]),
                                ("output_groups",self.dims["T"]),("vocab",self.dims["T"]),
                                ("intermediate",self.dims["U"])):
                if key in cfg and not (key=="kv_heads" and single):
                    split_axis(cfg[key],degree,0,cfg.get("tails",{}).get(key,"equal"),location=key)

    def expert_count(self, layer):
        counts = self.config.get("experts", {})
        return counts[layer] if isinstance(counts, Mapping) else counts

    def expert_ids(self, rank, layer):
        ordinal = self.groups[rank,"E"].index(rank)
        if layer in self.expert_map:
            return self.expert_map[layer][ordinal]
        width = self.expert_count(layer) // self.dims["E"]
        return range_tuple(ordinal * width, width)

    @cached_property
    def _expert_owners(self):
        return MappingProxyType({k: _owners(v) for k, v in self.expert_map.items()})

    def expert_destinations(self, rank, layer, expert):
        count = self.expert_count(layer)
        require(type(expert) is int and 0 <= expert < count, "expert_owner", layer, expert)
        team = self.groups[rank, "E"]
        owner = self._expert_owners[layer][expert] if layer in self.expert_map else expert // (count // len(team))
        return self.groups[team[owner], "U"]

    def table_rows(self, name, rank):
        require((name,rank) in self.tables,"missing_table",name,rank,pending=True)
        return self.tables[name,rank]

    @cached_property
    def _table_owners(self):
        owners = {}
        for name, rank in self.tables:
            mapping = self.config["tables"][name].get("row_map")
            team = self.groups[rank, "L."+name]
            if mapping is not None and rank == team[0]:
                replica = self.groups[rank, "Rt."+name].index(rank)
                owners[name, rank] = _owners(mapping[replica])
        return MappingProxyType(owners)

    def table_target(self, name, requester, row):
        self.table_rows(name, requester)
        spec = self.config["tables"][name]
        require(type(row) is int and 0 <= row < spec["rows"], "table_owner", name, row)
        team = self.groups[requester, "L."+name]
        if spec.get("row_map") is not None:
            return team[self._table_owners[name, team[0]][row]]
        # Invert bounds(): the first remainder shards have one extra row.
        width, extra = divmod(spec["rows"], len(team))
        return team[row // (width + 1) if row < extra * (width + 1) else (row - extra) // width]

    def table_replicas(self, name, rank, row):
        owner = self.table_target(name, rank, row)
        if self.config["tables"][name].get("row_map") is None:
            return self.groups[owner,"Rt."+name]
        leaders = self.groups[self.groups[rank,"L."+name][0],"Rt."+name]
        return tuple(self.groups[r,"L."+name][self._table_owners[name,r][row]] for r in leaders)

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
            if start == end and 0 <= start <= hidden:
                continue
            require(start==cursor and end>start,"hidden_gap",rank,(start,end),cursor)
            chosen.append(member)
            cursor = end
        require(cursor==hidden and chosen,"hidden_gap",rank,cursor,hidden)
        first = next(m for m in group if m in chosen)
        return first, tuple(m for m in chosen if m!=first)

    def kv_path(self, rank, source_layer, consumer_layer):
        source = self.stages[source_layer][0]
        destination = self.stages[consumer_layer][0]
        _, d, c, t = self.coordinates[rank]
        mode = self.config.get("kv_mode")
        origin = t if mode == "repeat" else self.config.get("kv_source", 0 if mode == "replicate" else t)
        member = d*self.dims["C"]+c
        return self.rank(source,member,origin),self.rank(destination,member,origin)


def visible_load(pack, stages, choices, window=128):
    """Count structural routes per stage without consulting future assignments."""
    valid = len(pack.valid)
    require(window>0,"length","window",window)
    # Sliding windows must not count keys in the previous document.
    pairs = pack.window_pairs(window)
    units = {"positions":valid, "window_pairs":pairs,
             "supervised":sum(w>0 for _,_,w in pack.labels),
             "patches":sum(prod(image.grid) for image in pack.images),
             "image_pairs":sum(prod(image.grid)**2 for image in pack.images),
             "merged":sum(len(image.merge) for image in pack.images)}
    work = []
    require(len(stages) == len(choices), "visibility", "work_terms")
    for stage, k in zip(stages, choices):
        units["routes"] = valid * k
        costs = {}
        for resource, terms in stage.items():
            total = 0
            for metric, multiplier in terms.items():
                require(metric in units and multiplier>=0,"visibility",metric)
                total += units[metric]*multiplier
            costs[resource] = total
        work.append(costs)
    return freeze(dict(length=pack.capacity,work=work))
