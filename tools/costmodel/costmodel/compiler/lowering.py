"""Lower one logical graph to static per-rank specs, accesses and explicitly declared communication."""

from collections import Counter
from dataclasses import replace
from math import prod

from costmodel.compiler.recompute import replay
from costmodel.compiler.weights import Weights
from costmodel.ir.autograd import ModelIR
from costmodel.ir.contracts import (
    Mesh,
    Phase,
    Spec,
    communication_rules,
    cuda,
    nbytes,
    ports,
    require,
    strides,
)
from costmodel.ir.model import flatten, infer_node

from .gradients import GradientBinding, gradient


def communication(desc, mesh):
    kind, group, size, count = desc
    p = getattr(mesh, group)
    active = kind not in ("NoOp", "Slice") and p > 1 and count > 0 and size > 0
    if not active:
        return {
            "kind": "NoOp",
            "group": group,
            "logical_bytes": 0,
            "count": 0,
            "send_bytes": 0,
            "receive_bytes": 0,
            "active": False,
            "barrier": False,
        }
    traffic = size if kind == "SendRecv" else (size * (p - 1) + p - 1) // p
    if kind == "AllReduce":
        traffic *= 2
    return {
        "kind": kind,
        "group": group,
        "logical_bytes": size,
        "count": count,
        "send_bytes": traffic * count,
        "receive_bytes": traffic * count,
        "active": True,
        "barrier": kind != "SendRecv",
    }


def summarize(ir, memory):
    compute = Counter()
    totals = Counter()
    kinds = Counter()
    traffic = Counter()
    directions = {
        k: {"compute": Counter(), "read_bytes": 0, "write_bytes": 0, "send_bytes": 0, "phases": 0}
        for k in ("forward", "recompute", "backward")
    }
    saved = {}
    for pid, phase in ir["phases"].items():
        direction = phase["period"].lower()
        if direction != "forward" and not phase["name"].startswith(("GatherWeight.", "SendWeight.")):
            # Preserve port order in the portable IR even when multiple ports read the same value.
            refs = dict.fromkeys(read["ref"] for read in phase["reads"])
            refs.update(dict.fromkeys(phase["aliases"].values()))
            for ref in refs:
                origin = ir["values"][ref]["producer"]
                if origin == "input" or origin.endswith("/Forward"):
                    saved.setdefault(ref, []).append(pid)
        directional = directions["backward" if direction == "wgrad" else direction]
        directional["phases"] += 1
        directional["compute"].update(phase["compute"])
        compute.update(phase["compute"])
        for k in ("read_bytes", "write_bytes", "send_bytes"):
            totals[k] += phase[k]
            directional[k] += phase[k]
        comm = phase.get("communication")
        if comm and comm["active"]:
            kinds[comm["kind"]] += comm["count"]
            traffic[comm["group"]] += comm["send_bytes"]
    if ir["mesh"]["pp"] > 1:
        by_stage = {str(i): 0 for i in range(ir["mesh"]["pp"])}
        for p in ir["phases"].values():
            by_stage[str(p["stage"])] += p["send_bytes"]
        totals["send_bytes_per_stage"] = by_stage
    storages = {ir["values"][ref]["storage"] for ref in saved}
    summary = {
        **totals,
        "compute": dict(compute),
        "collectives": dict(kinds),
        "send_bytes_by_group": dict(traffic),
        **directions,
        "parameters": sum(prod(w["shape"]) for w in ir["parameters"].values()),
        "resident_weight_bytes": sum(ir["values"][i]["bytes"] for i in ir["parameters"]),
        "phases": len(ir["phases"]),
        "nodes": len(ir["nodes"]),
        **memory,
        "saved_candidate_bytes": sum(ir["storage"][sid]["capacity"] for sid in storages),
    }
    return summary, saved


class Lowering:
    def __init__(self, graph: ModelIR, mesh: Mesh, training):
        self.model = graph.forward
        self.backward = graph.backward
        self.seeds = graph.seeds
        self.mesh = mesh
        self.training = training
        self.specs = {}
        self.storage = {}
        self.values = {}
        self.parameters = {}
        self.required_params = set()
        self.phases = {}
        self.plans = {}
        self.nodes = {}
        self.counter = 0
        self.grad_targets = {}
        self.weights = Weights(self)
        self.policy_sites = {
            key: [] for rule in self.model["communications"] for key in communication_rules(*rule)
        }

    def new_grad(self, target, spec):
        ref = f"d{self.counter}"
        self.counter += 1
        self.specs[ref] = spec
        self.grad_targets[ref] = target
        return ref

    def allocate(self, key, producer, view=None):
        require(key not in self.values, f"multiple writes to {key}")
        spec = self.specs[key]
        v = spec.desc(self.mesh)
        if view:
            src = self.values[view["source"]]
            require(src["dtype"] == v["dtype"], "view dtype mismatch")
            sid = src["storage"]
            offset = src["offset"] + view["offset"]
            stride = view["strides"] or src["strides"]
            dense = strides(src["local"])
            if view["strides"] is not None and tuple(src["strides"]) != dense:
                # Successive slices retain the parent's batch stride and base.
                require(tuple(view["strides"]) == dense, "non-contiguous rank change requires Copy")
                stride = src["strides"]
                delta = view["offset"]
                offset = src["offset"]
                for step, physical in zip(dense, stride):
                    index, delta = divmod(delta, max(1, step))
                    offset += index * physical
            require(len(stride) == len(v["local"]), "view rank mismatch")
            if v["bytes"]:
                stop = 1 + offset + sum((n - 1) * s for n, s in zip(v["local"], stride))
                require(
                    nbytes(stop, v["dtype"]) <= self.storage[sid]["capacity"], "view exceeds storage"
                )
            v["alias_of"] = view["source"]
        else:
            sid = f"s{len(self.storage)}"
            offset = 0
            stride = strides(v["local"])
            self.storage[sid] = {"capacity": v["bytes"], "stage": spec.stage, "version": 0, "owner": key}
        v.update(producer=producer, storage=sid, offset=offset, strides=stride, uses=[], version=0)
        if key in self.grad_targets:
            v["gradient_of"] = self.grad_targets[key]
        self.values[key] = v

    def access(self, items, refs, pid, mode):
        result = []
        for a in ports(items):
            if not a.when or a.count == 0:
                continue
            require(type(a.count) is int and a.count > 0, "negative access count")
            key = refs[a.ref]
            require(key in self.values, f"{pid}: missing {a.ref} ({key})")
            v = self.values[key]
            elements = a.elements if a.elements is not None else prod(v["local"])
            require(elements >= 0, "negative access length")
            size = nbytes(elements, v["dtype"])
            result.append(
                {
                    "port": a.ref,
                    "ref": key,
                    "count": a.count,
                    "region": a.region,
                    "elements": elements,
                    "bytes": a.count * size,
                }
            )
            if mode == "read":
                v["uses"].append([pid, a.ref, mode])
        return result

    def emit(self, owner, phase, refs, period=None):
        if period is None:
            period = phase.name if phase.name in ("Forward", "Recompute") else "Backward"
        if owner in self.nodes:
            self.weights.bind_reads(owner, phase, refs, period)

        pid = f"{owner}/{phase.name}"
        require(pid not in self.phases, f"duplicate phase {pid}")
        reads = self.access(phase.reads, refs, pid, "read")
        for w in ports(phase.writes):
            if w.when and w.count:
                self.allocate(refs[w.ref], pid)
        writes = self.access(phase.writes, refs, pid, "write")
        aliases = {}
        for dest, view in phase.aliases.items():
            src = refs[view["source"]]
            self.allocate(refs[dest], pid, dict(view, source=src))
            self.values[src]["uses"].append([pid, view["source"], "alias"])
            aliases[refs[dest]] = src
        deps = {r["ref"] for r in reads} | set(aliases.values())
        require(not any(self.values[i]["producer"] == pid for i in deps), "cyclic phase")
        result = {
            "owner": owner,
            "name": phase.name,
            "period": period,
            "reads": reads,
            "writes": writes,
            "aliases": aliases,
            "dependencies": sorted(deps),
            "compute": phase.compute.copy(),
            "workspace": phase.workspace,
            "read_bytes": sum(a["bytes"] for a in reads),
            "write_bytes": sum(a["bytes"] for a in writes),
            "send_bytes": 0,
        }
        if phase.estimate:
            result["estimate"] = phase.estimate
        if phase.comm:
            comm = communication(phase.comm, self.mesh)
            group = comm["group"]
            if phase.comm[0] == "Slice":
                result["local_transform"] = "Slice"
            if comm["active"]:
                kind = comm["kind"]
                if owner in self.nodes:
                    site = self.model["nodes"][owner].get("communication", {})
                    require(
                        group == site.get("group") and kind in site.get(phase.name, ()),
                        f"{pid} has no explicit {kind} on {group}",
                    )
                else:
                    role = "weight" if phase.name.startswith(("GatherWeight", "SendWeight.")) else "grad"
                    key = (role, kind, group, period)
                    require(
                        key in self.policy_sites,
                        f"missing explicit declaration: comm {role}:{kind} on {group} for {period}",
                    )
                    comm["role"] = role
                    comm["communicator"] = group + "." + kind
                    self.policy_sites[key].append(pid)
                comm.update(source=[r["ref"] for r in reads], destination=[w["ref"] for w in writes])
                if comm["kind"] == "SendRecv":
                    comm["from_stage"] = self.specs[reads[0]["ref"]].stage
                    comm["to_stage"] = self.specs[writes[0]["ref"]].stage
                if owner in self.parameters and kind in ("AllGather", "ReduceScatter"):
                    self.weights.account_padding(result, comm)
                if kind in ("AllReduce", "ReduceScatter"):
                    p = getattr(self.mesh, group)
                    elems = prod(self.values[reads[0]["ref"]]["local"])
                    if owner in self.parameters and kind == "ReduceScatter":
                        elems = prod(self.values[writes[0]["ref"]]["local"]) * p
                    result["compute"] = cuda(((elems * (p - 1) + p - 1) // p) * comm["count"])
            result["communication"] = comm
            result["send_bytes"] = comm["send_bytes"]
        participants = [self.specs[a["ref"]].stage for a in reads + writes]
        if participants:
            result["stage"] = participants[0]
        elif aliases:
            result["stage"] = self.specs[next(iter(aliases))].stage
        else:
            result["stage"] = 0
        self.phases[pid] = result
        if owner in self.nodes:
            self.nodes[owner]["phases"].append(pid)

    def return_grad(self, pid, grad):
        src = self.specs[grad]
        stage = self.specs[pid].stage
        if src.stage == stage:
            return grad
        received = self.new_grad(pid, replace(src, stage=stage))
        self.emit(
            pid,
            Phase(
                "ReturnGrad." + grad,
                ("Grad",),
                ("Received",),
                comm=("SendRecv", "pp", src.desc(self.mesh)["bytes"], 1),
            ),
            {"Grad": grad, "Received": received},
            "Wgrad",
        )
        return received

    def bind(self, nid, node, need, dy):
        xs = [self.specs[k] if k else None for k in node["inputs"].values()]
        op = infer_node(node["path"], node, xs, self.mesh)
        refs = dict(node["inputs"])
        for k, pid in node["params"].items():
            axis = op.remat_axis if k == op.primary else None
            require(
                self.model["parameters"][pid].get("remat_axis", axis) == axis,
                "owner shard axis mismatch",
            )
            self.weights.register(pid, op.params[k], axis)
            refs[k] = pid
        for key, spec in zip(op.outputs, op.ys):
            vid = node["outputs"][key]
            require(
                tuple(self.model["values"][vid]["shape"]) == spec.shape, f"{nid}: global shape changed"
            )
            self.specs[vid] = spec
            refs[key] = vid
        for k, spec in op.aux.items():
            ref = node["aux"][k]
            self.specs[ref] = spec
            refs[k] = ref
        phase = op.forward(need, dy)
        boundary = {}
        if op.reverse:
            boundary = {"kind": op.communication, "reverse": op.reverse, **op.attrs}
        grad_specs = {}
        for key in need:
            if key in op.params:
                spec = replace(op.params[key], dtype="fp32")
                for group in op.grad_groups[key]:
                    spec = spec.place(group, "P")
            else:
                spec = gradient(self.specs[refs[key]])
                if key in op.grad_layout:
                    spec = replace(spec, layout=op.grad_layout[key].layout)
            grad_specs[key] = spec
        backward = tuple(op.backward(need, dy)) if need and not boundary else ()
        self.plans[nid] = {
            "refs": refs,
            "need": need,
            "dy": dy,
            "grads": grad_specs,
            "forward": phase,
            "backward": backward,
            "boundary": boundary,
        }
        self.nodes[nid] = {
            "op": node["op"],
            "layer": node.get("layer", self.model["entry"]),
            "stage": op.x.stage,
            "ports": refs.copy(),
            "need": need,
            "dy": dy,
            "phases": [],
        }
        if op.requires_rng:
            self.nodes[nid]["requires_rng"] = True
        for k in node["metadata"]:
            if refs[k]:
                self.values[refs[k]]["uses"].append([nid, k, "spec"])
        self.emit(nid, phase, refs)
        for k in node["aux"]:
            if refs[k] not in self.values:
                self.nodes[nid]["ports"].pop(k)

    def lower(self):
        mesh = self.mesh
        declared = {v["parallel_axis"] for v in self.model["nodes"].values()}
        for axis in ("cp", "pp", "ep", "etp"):
            require(getattr(mesh, axis) == 1 or axis in declared, f"no explicit boundary for {axis}")
        for key in self.model["inputs"]:
            v = self.model["values"][key]
            layout = {g: "S0" for g in mesh.data_axes if v["batch"] and getattr(mesh, g) > 1}
            if mesh.sequence and v["sequence_parallel"]:
                layout["tp"] = "S1" if len(v["shape"]) >= 3 else "S0"
            self.specs[key] = Spec(tuple(v["shape"]), v["dtype"], layout)
            self.allocate(key, "input")
        for nid, gradients in self.backward.items():
            params = self.model["nodes"][nid]["params"]
            self.required_params.update(params[k] for k in gradients["need"] if k in params)
        for nid, node in self.model["nodes"].items():
            try:
                gradients = self.backward[nid]
                self.bind(nid, node, gradients["need"], gradients["dy"])
            except ValueError as e:
                raise ValueError(f"{node['path']}:{node['line']}: {e}") from e

        for out in flatten(self.model["outputs"]):
            require(
                "P" not in self.specs[out].layout.values(),
                f"{out}: exported Partial, declare a reduction",
            )
        self.recomputed = replay(self)
        grads = GradientBinding(self).run(self.seeds)
        for name, v in self.values.items():
            if v["producer"] not in ("parameter", "input", "seed") and "gradient_of" not in v:
                require(
                    "P" not in v["layout"].values() or any(u[2] == "read" for u in v["uses"]),
                    f"{name}: unresolved Partial output",
                )
        policy = []
        for (role, kind, group, period), sites in sorted(self.policy_sites.items()):
            policy.append(
                {
                    "role": role,
                    "period": period,
                    "kind": kind,
                    "group": group,
                    "active": bool(sites),
                    "count": len(sites),
                    "read_bytes": sum(self.phases[pid]["read_bytes"] for pid in sites),
                    "write_bytes": sum(self.phases[pid]["write_bytes"] for pid in sites),
                    "reduce_ops": sum(sum(self.phases[pid]["compute"].values()) for pid in sites),
                    "sites": sites,
                    "send_bytes": sum(self.phases[pid]["send_bytes"] for pid in sites),
                    "barrier": any(self.phases[pid]["communication"]["barrier"] for pid in sites),
                }
            )
        usage, memory = self.weights.accounting(grads)
        ir = {
            "weight_usage": usage,
            "recomputed": self.recomputed,
            "groups": mesh.groups(),
            "schema": "flow.distributed.2",
            "entry": self.model["entry"],
            "mesh": {**vars(mesh), "gtp_remat": mesh.gtp_remat, "replica": mesh.replica},
            "training": self.training,
            "nodes": self.nodes,
            "values": self.values,
            "storage": self.storage,
            "phases": self.phases,
            "parameters": self.parameters,
            "gradients": grads,
            "policies": policy,
            "outputs": self.model["outputs"],
        }
        ir["summary"], ir["backward_reads"] = summarize(ir, memory)
        return ir
