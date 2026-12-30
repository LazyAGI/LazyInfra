"""Exact static drain for a periodic placement on a homogeneous mesh."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from math import lcm

from ..common.contracts import validate
from ..common.units import ratio
from ..hardware.performance import reserve_engines, stages, theoretical_step
from ..planning.columns import budget_options
from .services import NONE, USAGE, ServiceTemplate


class Profiles:
    """Intern by work, rate, launch geometry and relative resource addresses."""
    def __init__(self, machine, width, node_size=None):
        self.width = width
        self.device = machine.devices["g0"]
        self.slots = {"compute": self.device["capabilities"]["concurrency"], **self.device["dma"]}
        self.resources = {name[3:]: amount for name, amount in machine.capacities.items()
                          if name.startswith("g0.")}
        self.node_size = node_size
        self.device_ports = len(self.resources)
        if node_size:
            for key, amount in machine.capacities.items():
                if key.startswith("n0."):
                    self.resources[key[3:]] = amount
        self.indices = {k: i for i, k in enumerate(self.resources)}
        self.indices_slots = {k: i for i, k in enumerate(self.slots)}
        self.items = [([], None, [(2, 0, [])])]
        self.prices = {}

    def price(self, rank, stage):
        declaration = stage["discrete"]
        requests = []
        for name, value in stage["totals"].items():
            device, resource = name.split(".", 1)
            if device.startswith("n"):
                validate(self.node_size and int(device[1:]) == rank // self.node_size, "nonlocal node", "repeat", name)
                address = self.width
            else:
                address = int(device[1:]) - rank + self.width
            index = address*len(self.resources) + self.indices[resource]
            requests.append((index, value, stage["effective"][name], stage["peaks"][name]))
        identity = (tuple(requests), tuple(declaration.items()), stage.get("launch_ns", 0))
        cached = self.prices.get(identity)
        if cached is not None:
            return cached
        launch, duration, tail = theoretical_step(stage)
        steps = []
        if launch:
            steps.append((1, launch, []))
        demands = [(i, ratio(n)/duration) for i, n, *_ in requests if n]
        steps.append((2, duration, demands))
        if tail:
            steps.append((3, tail, []))
        slots = Counter()
        reserve_engines(rank, [declaration], slots)
        needs = [(self.indices_slots[k], amount) for (_, k), amount in slots.items()]
        if count := declaration.get("slots"):
            needs.append((self.indices_slots["compute"], count))
        grid = None
        if "blocks" in declaration:
            grid = tuple(declaration[key] for key in ("blocks", "threads", "registers", "shared",
                                                       "sm", "cooperative", "exclusive_sm"))
            if declaration.get("uniform_cta"):
                grid += (True,)
        index = self.prices[identity] = len(self.items)
        self.items.append((needs, grid, steps))
        return index

    def hardware(self):
        device = self.device
        return dict(slots=list(self.slots.values()), capacity=list(self.resources.values()),
                    resources=list(self.resources), engines=list(self.slots),
                    **(dict(node_resources=(self.device_ports, self.node_size)) if self.node_size else {}),
                    device=(device["sm_count"], device["warp_width"], device["register_unit"],
                            device["shared_unit"], device["register_scope"] == "warp",
                            [device["sm_limits"][key] for key in USAGE],
                            [device["block_limits"].get(key, NONE) for key in USAGE]))


def _groups(teams, width, count):
    for (size, stride, _), endpoints in teams.items():
        period = lcm(size*stride, width)
        validate(len(endpoints) == width, "missing endpoint", "repeat", len(endpoints), width)
        for start in range(0, period, size*stride):
            for lane in range(stride):
                members = range(start+lane, start+size*stride, stride)
                yield period//width, [rank//width*count + endpoints[rank%width] for rank in members]


def native_input(prepared, plan, world):
    base, schedule = plan.base, plan.schedule
    c = base.columns
    width = len(plan.ranks)
    validate(world % width == 0 and not schedule.gate_parents and not plan.multiqueue,
             "unsupported schedule", "repeat")
    hw = prepared.task["hardware"]
    node_size = base.training["gpus_per_node"] if hw.get("shared_node_nic") or hw.get("node_pcie_GBps") else None
    profiles = Profiles(prepared.machine, width, node_size)

    @lru_cache(maxsize=65536)
    def variant_price(rank, phase, declaration, work, l2, endpoints, ctas, loop_grids, gemm_grid):
        flops, volume, vector = work
        op = dict(declaration, flops=flops, bytes=volume, vector_flops=vector)
        if l2 is not None:
            op["l2_bytes"] = l2
        if endpoints is not None:
            op["endpoint_bytes"] = endpoints
        if ctas is not None:
            op["parallel_ctas"] = ctas
        if loop_grids is not None:
            op["loop_grids"] = loop_grids
        if gemm_grid is not None:
            op["gemm_grid"] = gemm_grid
        service, = stages(rank, (op,), prepared.task["placement"], hw, phase)
        return profiles.price(rank, service)

    rows, storage = [], []
    teams = defaultdict(dict)
    static = Counter()
    replica_rows, workspace, material, sizes = [], {}, {}, []
    adjustment = Counter()
    keys = tuple(c.keys)
    for i, key in enumerate(keys):
        template = ServiceTemplate(c.handle, i)
        rank = key.rank
        validate(len(template.stages) <= 1 and not template.expression, "dynamic service", "repeat", i)
        price = 0
        if template.stages:
            stage, = template.stages
            price = profiles.price(rank, stage)
            primitive = stage["key"]["primitive"]
            scalar = primitive.get("vector_flops", 0)
            nominal = primitive.get("flops", 0)+scalar
            static[rank] += nominal
            if buffers := primitive.get("replica_material"):
                material[i] = buffers
            if scratch := primitive.get("replica_workspace"):
                workspace[i] = scratch
            if variants := primitive.get("replica_work"):
                ids = []
                validate(len(variants) == world//width, "replica_count", key)
                # Cache the resolved operation, excluding only the tables
                # of other ranks' alternatives and allocation descriptors.
                declaration = tuple((k, v) for k, v in primitive.items()
                                    if not k.startswith(("replica_", "member_")))
                traffic = primitive.get("replica_l2")
                endpoints = primitive.get("replica_endpoints")
                ctas = primitive.get("replica_ctas")
                grids = primitive.get("replica_loop_grids")
                gemms = primitive.get("replica_grid")
                for copy, work in enumerate(variants):
                    flops, volume, vector = work
                    if not (flops or volume or vector or endpoints or (traffic and traffic[copy])):
                        # Empty owner slots and absent transfers reserve no engines.
                        # A zero-byte endpoint still joins a collective rendezvous.
                        ids.append(0)
                        adjustment[copy*width+rank] -= nominal
                        continue
                    ids.append(variant_price(rank, stage["key"]["stage"], declaration, work,
                                             traffic[copy] if traffic else None,
                                             endpoints[copy] if endpoints else None,
                                             ctas[copy] if ctas else None,
                                             grids[copy] if grids else None, gemms[copy] if gemms else None))
                    adjustment[copy*width+rank] += flops+vector-nominal
                replica_rows.append((i, ids))
            if template.attrs.get("runtime", {}).get("joint"):
                serial = template.attrs["serial"]
                team = teams[primitive["group_size"], primitive["stride"], serial]
                validate(rank not in team, "duplicate endpoint", "repeat", i)
                team[rank] = i
        local, global_deps = [], []
        for parent in plan.predecessors[key]:
            # Norm and update are the only all-device fences in placed regions.
            if parent.stage == "barrier" and key.stage in ("barrier", "optimizer"):
                global_deps.append(c.index[parent])
            else:
                local.append(c.index[parent])
        activity = {"compute": 0, "collective": 1, "p2p": 1, "copy": 2}.get(template.kind, NONE)
        if template.stages and primitive.get("domain") == "host":
            activity = 2
        rows.append((rank, price, activity, local, global_deps))
    variant_price.cache_clear()
    initial = set(plan.storage.initial)
    pinned = Counter()
    for sid, obj in plan.storage.objects.items():
        if sid.domain == "host" and sid in initial and not obj.release and obj.expression is None:
            pinned[sid.device] += obj.size
            # Retain the storage ordinal without charging the device allocator.
            storage.append((sid.device, 0, None, []))
            continue
        validate(sid.domain == "device" and obj.expression is None, "dynamic storage", "repeat", sid)
        acquire = None if sid in initial or obj.acquire is None else c.index[obj.acquire]
        if acquire in workspace and obj.category == "workspace":
            actual = workspace[acquire]
            validate(max(actual) == obj.size, "replica_workspace", acquire)
            sizes.append((len(storage), actual))
        if acquire in material and obj.category in ("activation", "adjoint", "ce"):
            actual = material[acquire]
            validate(max(actual) == obj.size, "replica_material", acquire)
            sizes.append((len(storage), actual))
        storage.append((sid.device, obj.size, acquire, [c.index[x] for x in obj.release]))
    data = dict(width=width, repeat=world//width, depth=schedule.devices[0].depth,
                profiles=profiles.items, groups=list(_groups(teams, width, len(rows))), rows=rows,
                order=list(memoryview(schedule.order).cast("I")), storage=storage,
                limit=budget_options(True)["limit"], static=[static[r] for r in range(width)],
                **(dict(profile_rows=replica_rows, storage_bytes=sizes,
                        rank_static=[static[r%width]+adjustment[r] for r in range(world)])
                   if replica_rows or sizes else {}),
                **(dict(pinned_host=[pinned[r] for r in range(width)]) if pinned else {}),
                **profiles.hardware())
    if world > width and len(rows) > 1 and (width < base.training["cp"] or replica_rows or sizes):
        from ..planning.periodic import dispatch
        data["dispatch"] = dispatch(prepared, plan, data)
    if hw.get("submission_connections", 1) > 1:
        data["submission_connections"] = hw["submission_connections"]
        if "dispatch" not in data:
            data["streams"] = list(schedule.lanes)
    return data


def execute(data):
    import _lazyinfra_costmodel as native
    if data.get("submission_connections", 1) > 1:
        validate(getattr(native, "submission_connections", 0) == 1, "version", "native.submission_connections",
                 required="rebuild native extension")
    if "dispatch" in data:
        validate(getattr(native, "repeated_dispatch", 0) == 1, "version", "native.repeated_dispatch",
                 required="rebuild native extension")
    if data.get("profile_rows") or data.get("storage_bytes"):
        validate(getattr(native, "repeated_variants", 0) == 1, "version", "native.repeated_variants",
                 required="rebuild native extension")
    shared_from, node_size = data.get("node_resources", (len(data["resources"]), 1))
    if "node_resources" in data:
        validate(getattr(native, "repeated_node_resources", 0) == 1, "version", "native.repeated_node_resources",
                 required="rebuild native extension")
    result = native.simulate_repeated(data)
    validate(result["starts"] == result["finishes"] == len(data["rows"])*data["repeat"],
             "incomplete", "repeat")
    totals = {}
    for index, work in result["consumed"].items():
        rank, resource = divmod(index, len(data["resources"]))
        owner = f"n{rank//node_size}" if resource >= shared_from else f"g{rank}"
        totals[f"{owner}.{data['resources'][resource]}"] = Fraction(work)
    result["consumed"] = totals
    return result
