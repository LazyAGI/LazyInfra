"""Owner-local storage and read-driven weight restoration for a single static step."""

from collections import defaultdict
from dataclasses import replace

from costmodel.ir.contracts import Phase, Spec, nbytes, ports, require


def partition(spec, mesh, group, axis=None):
    """Partition the TP-local operand, preserving any independent pending reductions."""
    degree = getattr(mesh, group)
    layout = {g: p for g, p in spec.layout.items() if p == "P" and g != group}
    if axis is None:
        dims = [spec.size(mesh)]
        axis = 0
        alignment = 1
    else:
        dims = list(spec.local(mesh))
        axis %= len(dims)
        alignment = mesh.gtp_alignment
        require(
            alignment or dims[axis] % degree == 0,
            f"GTP axis {axis} of {dims} is not divisible by {degree}, specify gtp_alignment for padding",
        )
    block = degree * max(alignment, 1)
    dims[axis] = ((dims[axis] + block - 1) // block) * block
    layout[group] = f"S{axis}"
    return Spec(tuple(dims), spec.dtype, layout, stage=spec.stage)


def owner_set(training, key, parameters):
    requested = training.get(key, [])
    require(
        isinstance(requested, list) and all(isinstance(k, str) for k in requested),
        f"{key} expects a list of owner IDs",
    )
    if requested == ["*"]:
        return set(parameters)
    require(set(requested) <= parameters.keys(), f"unknown owner in {key}")
    return set(requested)


class Weights:
    """An owner has one validated operand spec. Only the lifetime of a restoration varies."""

    def __init__(self, builder):
        self.b = builder
        self.mesh = builder.mesh
        self.operands = {}
        self.cache = {}
        self.usage = {}
        self.unsharded = owner_set(builder.training, "unsharded", builder.model["parameters"])
        self.retain = owner_set(builder.training, "retain_forward", builder.model["parameters"])
        self.release = owner_set(
            builder.training, "release_after_recompute", builder.model["parameters"]
        )
        require(not self.release & self.retain, "conflicting recovery lifetimes")
        require(
            not (self.unsharded and self.mesh.zero == 3), "ZeRO-3 requires all owners to be partitioned"
        )

    def register(self, pid, spec, axis):
        b = self.b
        if pid in self.operands:
            original = self.operands[pid]
            require(replace(original, stage=spec.stage) == spec, f"incompatible shared layout for {pid}")
            return
        self.operands[pid] = spec
        owner = b.model["parameters"][pid]
        version = owner["version"]
        require(type(version) is int and version >= 0, "invalid parameter version")
        group = self.mesh.weight_group
        if pid in self.unsharded or (group == "gtp_remat" and axis is None):
            group = None
        if group != "gtp_remat":
            axis = None
        resident = partition(spec, self.mesh, group, axis) if group else spec
        degree = getattr(self.mesh, group) if group else 1
        b.specs[pid] = resident
        b.allocate(pid, "parameter")
        self.tag(pid, pid)
        count = resident.size(self.mesh)
        if self.mesh.zero in (1, 2):
            count = (count + self.mesh.dp - 1) // self.mesh.dp
        b.parameters[pid] = {
            "owner": owner["owner"],
            "shape": spec.shape,
            "version": version,
            "storage": pid,
            "compute": None,
            "copies": {},
            "restorations": [],
            "read_sites": defaultdict(int),
            "read_counts": defaultdict(int),
            "read_bytes": defaultdict(int),
            "shard": {
                "group": group,
                "degree": degree,
                "axis": axis % len(spec.shape) if axis is not None else None,
                "local": resident.local(self.mesh),
                "operand": spec.local(self.mesh),
                "payload_bytes": b.values[pid]["bytes"] * degree,
            },
            "needs_gradient": pid in b.required_params,
            "trainable": pid not in b.training.get("freeze", []),
            "optimizer_partition_elements": count if pid in b.required_params else 0,
        }

    def tag(self, pid, ref):
        b = self.b
        version = b.model["parameters"][pid]["version"]
        value = b.values[ref]
        value.update(parameter=pid, version=version)
        b.storage[value["storage"]]["version"] = version

    def restore(self, pid, scope, period, stage):
        b = self.b
        param = b.parameters[pid]
        shard = param["shard"]
        group = shard["group"]
        spec = self.operands[pid]
        # The source allocation identifies one exact TP slice and restore group.
        epoch = "Forward" if period == "Forward" else "Reverse"
        if pid in self.release and period == "Backward":
            epoch = "Backward"
        if not group or pid in self.retain:
            scope, epoch = None, "Retained"
        key = (pid, param["version"], b.values[pid]["storage"], scope, epoch, stage)
        if key in self.cache:
            return self.cache[key]
        if spec.stage != stage:
            source = self.restore(pid, scope, period, spec.stage)
            ref = f"{pid}.stage{stage}.{len(param['copies'])}"
            b.specs[ref] = replace(spec, stage=stage)
            b.emit(
                pid,
                Phase(
                    "SendWeight." + ref,
                    ("W",),
                    ("Copy",),
                    comm=("SendRecv", "pp", b.values[source]["bytes"], 1),
                ),
                {"W": source, "Copy": ref},
                period,
            )
            param["copies"][ref] = stage
            self.tag(pid, ref)
        elif group:
            index = len(param["restorations"])
            ref = f"{pid}.full{index}"
            b.specs[ref] = spec
            name = f"GatherWeight.{period}.{index}"
            b.emit(
                pid,
                Phase(name, ("Shard",), ("W",), comm=("AllGather", group, shard["payload_bytes"], 1)),
                {"Shard": pid, "W": ref},
                period,
            )
            self.tag(pid, ref)
            param["restorations"].append(ref)
            b.values[ref]["scope"] = scope
            b.values[ref]["epoch"] = epoch
        else:
            ref = pid
        self.cache[key] = ref
        return ref

    def account_padding(self, phase, comm):
        """Collectives touch padded payloads. Kernel accesses stay logical."""
        gather = comm["kind"] == "AllGather"
        access = phase["writes" if gather else "reads"][0]
        padding = comm["logical_bytes"] - access["bytes"]
        require(padding >= 0, "collective payload shorter than operand")
        if not padding:
            return
        access["padding_bytes"] = padding
        access["bytes"] += padding
        if gather:
            phase["write_bytes"] += padding
            dest = self.b.values[access["ref"]]
            self.b.storage[dest["storage"]]["capacity"] += padding
        else:
            phase["read_bytes"] += padding
            phase["comm_scratch_bytes"] = padding

    def bind_reads(self, nid, phase, refs, period):
        b = self.b
        node = b.nodes[nid]
        params = b.model["nodes"][nid]["params"]
        layer = node["layer"]
        for access in ports(phase.reads):
            if not access.when or not access.count or access.ref not in params:
                continue
            pid = params[access.ref]
            param = b.parameters[pid]
            ref = self.restore(pid, layer, period, node["stage"])
            refs[access.ref] = ref
            if period == "Forward":
                node["ports"][access.ref] = ref
                if param["compute"] is None:
                    param["compute"] = ref
            if layer not in self.usage:
                self.usage[layer] = {key: set() for key in ("Forward", "Recompute", "Backward")}
            self.usage[layer][period].add(pid)

    def finish_grad(self, pid, grad):
        b = self.b
        spec = b.specs[grad]
        shard = b.parameters[pid]["shard"]
        scatter = "dp" if self.mesh.zero == 2 else shard["group"]
        groups = [g for g, v in spec.layout.items() if v == "P"]
        if scatter:
            require(
                scatter in groups, f"{pid}: missing distinct-data gradient contributions on {scatter}"
            )
        # Reduce independent contributions first. Replica synchronization consumes the RS output.
        for group in sorted(groups, key=lambda g: 2 if g == "replica" else int(g == scatter)):
            if group == scatter:
                kind = "ReduceScatter"
                dest = partition(spec, self.mesh, group, shard["axis"])
                size = nbytes(dest.size(self.mesh), dest.dtype) * getattr(self.mesh, group)
            else:
                kind = "AllReduce"
                dest = spec.place(group, "R")
                size = b.values[grad]["bytes"]
            new = b.new_grad(pid, dest)
            b.emit(
                pid,
                Phase("Sync." + group, ("Partial",), ("Grad",), comm=(kind, group, size, 1)),
                {"Partial": grad, "Grad": new},
                "Wgrad",
            )
            grad, spec = new, dest
        return grad

    def accounting(self, gradients):
        b = self.b
        layers = {}
        pinned = set()
        max_slot = 0
        for name, uses in self.usage.items():
            required = uses["Recompute"] | uses["Backward"]
            row = {k.lower() + "_weights": sorted(v) for k, v in uses.items()}
            row["required_weights"] = sorted(required)
            for key, demand in (("forward", uses["Forward"]), ("reverse", required)):
                gathered = {p for p in demand if b.parameters[p]["shard"]["group"]}
                pinned.update(gathered & self.retain)
                temp = gathered - self.retain
                size = sum(b.parameters[p]["shard"]["payload_bytes"] for p in temp)
                row[key + "_buffer_bytes"] = size
                max_slot = max(max_slot, size)
            layers[name] = row
        for pid, p in b.parameters.items():
            p["gradient"] = gradients.get(pid)
            p["resident_gradient_bytes"] = b.values[gradients[pid]]["bytes"] if pid in gradients else 0
            p["optimizer_bytes"] = p["optimizer_partition_elements"] * 8
        for phase in b.phases.values():
            if phase["owner"] not in b.nodes:
                continue
            for read in phase["reads"]:
                pid = b.values[read["ref"]].get("parameter")
                if pid:
                    param = b.parameters[pid]
                    period = phase["period"]
                    param["read_sites"][period] += 1
                    param["read_counts"][period] += read["count"]
                    param["read_bytes"][period] += read["bytes"]
        sync = [p for p in b.phases.values() if p["name"].startswith("Sync.")]
        memory = {
            "slot_bytes": max_slot,
            "double_buffer_bytes": 2 * max_slot,
            "retained_weight_bytes": sum(b.parameters[p]["shard"]["payload_bytes"] for p in pinned),
            "resident_gradient_bytes": sum(
                b.values[gradients[p]]["bytes"] for p in b.parameters if p in gradients
            ),
            "optimizer_bytes": sum(p["optimizer_partition_elements"] * 8 for p in b.parameters.values()),
            "largest_gradient_input_bytes": max((p["read_bytes"] for p in sync), default=0),
            "max_comm_scratch_bytes": max(
                (p.get("comm_scratch_bytes", 0) for p in b.phases.values()), default=0
            ),
            "weight_gathers": sum(len(p["restorations"]) for p in b.parameters.values()),
        }
        return layers, memory
