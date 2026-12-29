"""Exact static drain for a periodic placement on a homogeneous mesh."""
from collections import Counter, defaultdict
from fractions import Fraction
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
    node_size = base.training["gpus_per_node"] if prepared.task["hardware"].get("shared_node_nic") else None
    profiles = Profiles(prepared.machine, width, node_size)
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
            if variants := primitive.get("replica_work"):
                ids = []
                validate(len(variants) == world//width, "replica_count", key)
                for copy, (flops, volume, vector) in enumerate(variants):
                    if not (flops or volume or vector) and not primitive.get("replica_endpoints"):
                        # Empty owner slots and absent transfers reserve no engines.
                        # A zero-byte endpoint still joins a collective rendezvous.
                        ids.append(0)
                        adjustment[copy*width+rank] -= nominal
                        continue
                    op = dict(primitive, flops=flops, bytes=volume, vector_flops=vector)
                    if endpoints := primitive.get("replica_endpoints"):
                        op["endpoint_bytes"] = endpoints[copy]
                    service, = stages(rank, (op,), prepared.task["placement"], prepared.task["hardware"],
                                      stage["key"]["stage"])
                    ids.append(profiles.price(rank, service))
                    adjustment[copy*width+rank] += flops+vector-nominal
                replica_rows.append((i, ids))
                if scratch := primitive.get("replica_workspace"):
                    workspace[i] = scratch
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
    return dict(width=width, repeat=world//width, depth=schedule.devices[0].depth,
                profiles=profiles.items, groups=list(_groups(teams, width, len(rows))), rows=rows,
                order=list(memoryview(schedule.order).cast("I")), storage=storage,
                limit=budget_options(True)["limit"], static=[static[r] for r in range(width)],
                **(dict(profile_rows=replica_rows, storage_bytes=sizes,
                        rank_static=[static[r%width]+adjustment[r] for r in range(world)])
                   if replica_rows else {}),
                **(dict(pinned_host=[pinned[r] for r in range(width)]) if pinned else {}),
                **profiles.hardware())


def execute(data):
    import _lazyinfra_costmodel as native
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
