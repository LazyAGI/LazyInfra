"""Instantiate pre-partitioned logical regions with repeated shapes and symmetric ranks."""
from collections import defaultdict
from dataclasses import replace

from ..common.contracts import InputError, StorageId, count, freeze, require
from ..hardware.specification import fields
from ..model.graph import MathWork
from .exchange import ExchangePlans, ExchangeRule, Request, ordered
from .pipeline import async_send, chunk_order
from .storage_plan import StorageObject, StoragePlan


def bind_regions(graph, task, catalog):
    """Bind an explicitly replicated single-stage region through ordinary kernel rules."""
    train = task.get("placement", {})
    fields(train, "region", ("pp", "world_size"), ("vpp", "cp", "wave_count", "expand_replicas"))
    if (graph.attempts or "placement" in graph.metadata or task.get("precision_policy")
            or task.get("precision_overrides") or graph.metadata.get("precision_instances")
            or any(type(train.get(k, 1)) is not int or train.get(k, 1) != 1
                   for k in ("pp", "vpp", "cp", "wave_count"))):
        raise InputError("unsupported_region", "placement")
    placement, precision, transfers, storage = {}, {}, {}, {}
    for node in graph.calls:
        if node.phase == "source":
            continue
        choices = [rule for rule in catalog.kernels(node, None) if "region" in rule]
        if not choices:
            continue
        if len(choices) != 1:
            raise InputError("ambiguous_region", node.id)
        rule, = choices
        fields(rule, "kernel", ("op","id","version","region","family"), ("match",))
        region = rule["region"]
        fields(region, "region", ("bytes","dtype"), ("storage","transfers"))
        phase = {"initialize":"setup","update":"optimizer"}.get(node.phase, node.phase)
        placement[node.id] = dict(layer=0, pp=0, vpp=0, phase=phase)
        output = node.outputs.entries[0][1]
        op = dict(name=node.op, shape=getattr(getattr(output, "spec", None), "shape", ()),
                  implementation=(rule["id"],rule["version"]), dtype=region["dtype"],
                  bytes=count(region["bytes"]), flops=node.work.flops or sum(node.work.counts.values()))
        precision[node.id] = dict(ops=(op,))
        transfers[node.id] = region.get("transfers", ())
        for move in transfers[node.id]:
            fields(move, "transfer", ("name","bytes","domain","collective","group_size","stride"))
            if (move["domain"] != "dp" or move["group_size"] != train["world_size"]
                    or move["stride"] != 1 or not count(move["bytes"])):
                raise InputError("placement", node.id)
        for name, size in region.get("storage", {}).items():
            if name in storage or name not in ("parameter_bytes","activation_bytes","gradient_bytes","optimizer_bytes"):
                raise InputError("storage", node.id, name)
            storage[name] = count(size)
    if "activation_bytes" not in storage or graph.parameters and "parameter_bytes" not in storage:
        raise InputError("storage", "region")
    return replace(graph, metadata=dict(graph.metadata, placement=placement, precision=precision,
                                       storage={0:storage}, transfers=transfers, replicas=train["world_size"], waves=(0,)))


class LocalTemplates:
    """Each placement declaration owns one node. Regions never contain elapsed times."""

    def __init__(self, graph, prepared, training):
        self.graph = graph
        self.source = prepared.snapshot.source
        self.training = training
        self.hardware = prepared.task.get("hardware", {})
        self.pp = training.get("pp", 1)
        self.vpp = training.get("vpp", 1)
        self.shapes = (graph, *graph.metadata.get("variants", ()))
        self.waves = graph.metadata["waves"]
        self.replicas = graph.metadata.get("replicas", 1)
        self.copies = self.replicas if training.get("expand_replicas") else 1
        require(self.pp * self.copies == len(prepared.machine.devices), "placement", "ranks")
        require(len(self.waves) == training.get("wave_count", 1), "placement", "waves")
        require(all(0 <= x < len(self.shapes) for x in self.waves), "topology_change", "shape")
        self.groups = [self._regions(variant) for variant in self.shapes]
        self.services = {}
        self.allocations = {}
        self.exchanges = []
        self.channels = {}

    def _regions(self, graph):
        meta = graph.metadata
        result = defaultdict(lambda: defaultdict(list))
        for node in graph.calls:
            location = meta["placement"].get(node.id)
            control = node.traits.get("control")
            if not location:
                require(node.phase == "source" or control or node.id in meta.get("inactive", ()),
                        "missing_placement", node.id)
                continue
            logical = location["pp"] + self.pp * location["vpp"]
            require(0 <= location["pp"] < self.pp and 0 <= location["vpp"] < self.vpp, "placement", node.id)
            precision = meta["precision"].get(node.id, {})
            transfers = meta["transfers"].get(node.id, ())
            layer = location["layer"]
            phase = location["phase"]
            require(phase in ("setup","forward","backward","sync","barrier","optimizer"), "phase", node.id)
            if not control:
                base = graph.calls[node.forward.index] if node.forward else node
                fused = precision.get("fused_into")
                if fused is not None:
                    require(all(meta["placement"][fused][k] == location[k] for k in ("phase","layer","pp","vpp"))
                            and meta["precision"][fused]["ops"],
                            "fusion", node.id)
                elif not base.traits.get("alias"):
                    require(precision.get("ops"), "missing_service", node.id)
                require(precision, "missing_service", node.id)
            result[logical, phase][layer].append((node.id, precision, transfers))
            if location.get("replay"):
                replay = precision.get("recompute", precision)
                moves = tuple(t for t in transfers if t.get("replay", True)
                              and t.get("domain") not in ("dp", "edp", "pp", "host"))
                result[logical, "recompute"][layer].append((node.id, replay, moves))
        for logical in range(self.pp * self.vpp):
            layers = result[logical, "backward"].keys()
            require(layers == result[logical, "forward"].keys()
                    and result[logical, "sync"].keys() <= layers, "missing_region", logical)
        return result

    def _storage(self, start, end, name, size, domain="device", device=None):
        if not size:
            return
        sid = StorageId(start.rank if device is None else device, domain, len(self.allocations))
        self.allocations[sid] = StorageObject(sid, name, size, start, (end,) if end else (), end is None)

    def _instruction(self, rank, meta, name, operations, parents, *, layer=None, lane=0,
                     purpose="original", attrs=None, cache=None):
        from ..hardware.performance import stages
        if cache is None or cache not in self.services:
            specs = freeze(stages(rank, operations, self.training, self.hardware, phase=meta[0])) if operations else ()
            work = MathWork(sum(op.get("flops", 0) for op in operations))
            if cache is not None:
                self.services[cache] = specs, work
        else:
            specs, work = self.services[cache]
        kind = "control" if not specs else "collective" if lane else "compute"
        details = dict(attrs or {}, schedule={"fixed": lane})
        key = self.builder._add(rank, name, purpose, meta, kind,
                                None if layer is None or layer < 0 else layer,
                                stages=specs, attrs=details, work=work)
        for parent in parents:
            if parent is not None:
                self.builder.edges[key][parent] = "data"
        return key

    def _region(self, rank, logical, phase, wave, layer, entries, previous, earlier):
        shape = self.waves[wave]
        meta = phase, wave, (logical % self.pp, logical // self.pp)
        memory = self.shapes[shape].metadata["storage"].get(layer, {})
        fetch, gather, body, publish, remote = [], [], [], [], []
        covered = []
        for node, precision, transfers in entries:
            covered.append(node)
            after = []
            gather.extend(precision.get("gather", ()))
            for move in transfers:
                before = move.get("timing") == "before"
                if move["domain"] == "pp":
                    remote.append(move)
                    continue
                wire = [*move.get("before", ()), move]
                decode = move.get("after", ())
                if before and move.get("prefetch"):
                    target = fetch if earlier and self.training.get(phase + "_prefetch") else gather
                    target.extend(wire)
                    gather.extend(decode)
                elif phase == "optimizer" and not before and self.training.get("overlap_param_gather"):
                    publish.extend((*wire, *decode))
                else:
                    (body if before else after).extend((*wire, *decode))
            body.extend(op for op in precision.get("ops", ()) if (wave or not op.get("after_first_wave"))
                        and (not wave or not op.get("once_per_step")))
            body.extend(after)
        cache = rank, logical, phase, layer, shape, bool(wave), tuple(covered), bool(fetch)
        start = None
        if fetch:
            start = self._instruction(rank, meta, "Fetch", fetch, (earlier,), layer=layer, lane=1,
                                      cache=("fetch", cache))
        overlap = phase == "sync" and self.training.get("overlap_grad_reduce")
        command = self._instruction(rank, meta, "Region", (*gather, *body), (previous, start), layer=layer,
                                    attrs=dict(covered=covered, shape=shape), cache=cache, lane=int(bool(overlap)))
        if publish:
            self.pending.append(self._instruction(rank, meta, "Gather", publish, (command,), layer=layer, lane=1))
        if start:
            materialize = self.builder.templates[start]
            schedule = dict(materialize.attrs["schedule"], fetch_for=command, scheduled=True)
            self.builder.templates[start] = replace(materialize, attrs={"schedule": schedule})
            self._storage(start, command, "prefetch", sum(t["bytes"] for t in fetch if "collective" in t))
        self._storage(command, command, "workspace", memory.get(phase + "_workspace_bytes", 0))
        if phase in ("forward", "backward"):
            key = phase, wave, layer
            require(key not in self.local, "duplicate_region", key)
            self.local[key] = command
            self.remote.extend((command, move) for move in remote)
            if phase == "backward":
                forward = self.local["forward", wave, layer]
                self._storage(forward, command, "activation", memory["activation_bytes"])
        return command

    def _rank(self, rank, stage):
        order = chunk_order(self.pp, self.vpp, len(self.waves), stage)
        chunks = range(stage, self.pp * self.vpp, self.pp)
        previous = self._instruction(rank, ("setup", 0, (stage, 0)), "Resident", (), (), purpose="control")
        layers = [layer for i in chunks for layer in self.groups[0][i, "forward"]]
        for name in ("parameter", "gradient", "optimizer", "retained_weight", "host"):
            size = sum(max(shape.metadata["storage"][i].get(name + "_bytes", 0) for shape in self.shapes)
                       for i in layers)
            self._storage(previous, None, name, size, "host" if name == "host" else "device")
        slots = [("setup", 0, i) for i in chunks]
        slots.extend(("forward" if kind == "F" else "backward", wave, i) for kind, wave, i in order)
        slots.extend(("optimizer", 0, i) for i in chunks)
        self.pending = []
        deferred = []
        for phase, wave, logical in slots:
            groups = self.groups[self.waves[wave]]
            first = earlier = None
            if phase == "optimizer" and deferred:
                for chunk, layer, entries in deferred:
                    parent = self.local["backward", len(self.waves)-1, layer] if self.training.get(
                        "overlap_grad_reduce") else previous
                    sync = self._region(rank, chunk, "sync", 0, layer, entries, parent, None)
                    self.pending.append(sync)
                    if not self.training.get("overlap_grad_reduce"):
                        previous = sync
                previous = self._instruction(rank, ("sync", 0, (stage, 0)), "Join", (),
                                             (previous, *self.pending), purpose="control")
                deferred.clear()
                self.pending.clear()
            if phase == "optimizer" and logical == stage:
                for entries in groups[0, "barrier"].values():
                    for node, precision, moves in entries:
                        meta = "sync", 0, (stage, 0)
                        local = self._instruction(rank, meta, "Region", (precision["ops"][stage],),
                                                  (previous,), attrs=dict(covered=(node,)))
                        previous = self._instruction(rank, meta, "Reduce", moves, (local,))
                        self.barriers[node].append((local, previous))
            for layer, entries in groups[logical, phase].items():
                if phase == "backward":
                    replay = groups[logical, "recompute"].get(layer, ())
                    entries = (*replay, *entries)
                    if wave == len(self.waves)-1 and layer in self.groups[0][logical, "sync"]:
                        deferred.append((logical, layer, self.groups[0][logical, "sync"][layer]))
                current = self._region(rank, logical, phase, wave, layer, entries, previous, earlier)
                earlier, previous = previous, current
                first = first or current
            if phase in ("forward", "backward"):
                require(first is not None, "missing_region", (phase, wave, logical))
                self.units[phase, wave, logical] = first, previous
        self._instruction(rank, ("update", 0, (stage, 0)), "Publish", (),
                          (previous, *self.pending), purpose="control", attrs=dict(traits=dict(publish=True)))

    def _transfer(self, parent, child, move, release):
        source, destination = parent.rank, child.rank
        origin, target = self.builder.templates[parent], self.builder.templates[child]
        size = move["bytes"]
        request = Request("P2P", (0, origin.wave), (source, destination), size, purpose=move["name"],
                          matrix={(source, destination): size})
        transfer = ExchangeRule({}).plan(request, serial=len(self.exchanges))
        self.exchanges.append(transfer)
        message, = transfer.messages
        attrs = dict(message=message.key)
        op = dict(move, source=source, destination=destination)
        send = self._instruction(source, (origin.phase, origin.wave, origin.stage), "Send",
                                 (*move.get("before", ()), op), (parent,), lane=1, purpose="send", attrs=attrs)
        receive = self._instruction(destination, (target.phase, target.wave, target.stage), "Receive",
                                    move.get("after", ()), (send,), purpose="receive", attrs=attrs)
        channel = request.group
        if channel in self.channels:
            self.builder.edges[send][self.channels[channel]] = "channel"
        self.channels[channel] = send
        self._storage(send, send, "send", size)
        self._storage(send, release, "receive", size, device=destination)
        self.builder.edges[child][receive] = "receive"
        return send

    def _pipeline(self):
        for parent, move in self.remote:
            t = self.builder.templates[parent]
            layer = move["target_layer"]
            child = self.local[t.phase, t.wave, layer]
            require(child.rank // self.copies == move["target_pp_rank"], "placement", child)
            self._transfer(parent, child, move, self.local["backward", t.wave, layer])
        for stage in range(self.pp):
            order = chunk_order(self.pp, self.vpp, len(self.waves), stage)
            for index, (kind, wave, logical) in enumerate(order):
                phase = "forward" if kind == "F" else "backward"
                target = logical + (1 if kind == "F" else -1)
                if not 0 <= target < self.pp * self.vpp:
                    continue
                last = self.units[phase, wave, logical][1]
                first = self.units[phase, wave, target][0]
                if first.rank == last.rank:
                    self.builder.edges[first][last] = "boundary"
                    continue
                spec = self.shapes[self.waves[wave]].metadata
                packet = spec.get("pipeline", {}).get(phase, {})
                op = dict(name="pipeline", bytes=packet.get("wire_bytes", spec["pipeline_bytes"]),
                          domain="pp", collective="p2p", group_size=2, stride=self.replicas,
                          before=packet.get("before", ()), after=packet.get("after", ()))
                send = self._transfer(last, first, op, first)
                if not async_send(self.training, stage, index) and index + 1 < len(order):
                    direction, next_wave, chunk = order[index+1]
                    following = self.units["forward" if direction == "F" else "backward", next_wave, chunk][0]
                    self.builder.edges[following][send] = "blocking_send"

    def emit(self, builder, task):
        self.builder = builder
        self.barriers = defaultdict(list)
        for copy in range(self.copies):
            self.units, self.local, self.remote = {}, {}, []
            for stage in range(self.pp):
                self._rank(stage * self.copies + copy, stage)
            self._pipeline()
        for members in self.barriers.values():
            for _, target in members:
                builder.edges[target].update({local:"barrier" for local, _ in members})
        storage = StoragePlan.indexed(self.allocations, {}, {}, (), {})
        exchanges = ExchangePlans(self.exchanges, {}, source=self.source)
        return builder.finish(task, self.training, storage, exchanges, self.graph, self.source,
                              ordered(builder.edges))
