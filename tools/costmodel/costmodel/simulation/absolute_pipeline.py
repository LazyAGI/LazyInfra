"""Build one update's pipeline DAG over synchronized groups of equivalent ranks."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil

from ..common.dag import full_times, graph
from ..common.units import NS_PER_MS, ratio
from ..hardware.performance import weighted_rates
from ..model.precision import PrecisionCompiler
from ..planning.pipeline import pipeline_order
from .event_kernel import EventQueue


def _warm_count(pp, vpp, waves, rank):
    distance = pp - rank - 1
    return min(waves, distance) if vpp == 1 else min(waves * vpp, 2 * distance + pp * (vpp - 1))


def _async_send(train, rank, index):
    if not train["overlap_p2p_comm"]:
        return False
    if train["overlap_p2p_comm_warmup_flush"]:
        return True
    pp, vpp, waves = train["pp"], train["vpp"], train["waves"]
    if vpp > 1 and waves > pp and waves % pp:
        full = waves - waves % pp
        if index < 2 * full * vpp:
            waves = full
        else:
            index -= 2 * full * vpp
            waves -= full
    warm = _warm_count(pp, vpp, waves, rank)
    return warm <= index < 2 * waves * vpp - warm


def chunk_order(pp, vpp, waves, rank):
    if vpp == 1:
        _, order = pipeline_order(pp, waves, rank, "1f1b")
        return [(direction, wave, rank) for direction, wave in order]
    # Drain a short final group separately so a later chunk never waits on
    # the first backward of a microbatch whose own forward is still queued.
    tail = waves % pp
    if tail and waves > pp:
        full = waves - tail
        return chunk_order(pp, vpp, full, rank) + [
            (kind, wave + full, logical)
            for kind, wave, logical in chunk_order(pp, vpp, tail, rank)]
    # Group by a physical pipeline's worth of microbatches, then change chunk.
    forward = []
    backward = []
    for first in range(0, waves, pp):
        for chunk in range(vpp):
            for wave in range(first, min(first + pp, waves)):
                forward.append(("F", wave, chunk * pp + rank))
                backward.append(("B", wave, (vpp - 1 - chunk) * pp + rank))
    warm = _warm_count(pp, vpp, waves, rank)
    order = forward[:warm]
    for i in range(len(forward) - warm):
        order.extend((forward[warm + i], backward[i]))
    return order + backward[len(forward) - warm:]


@dataclass(frozen=True)
class Service:
    label: str
    duration: int
    ports: tuple = ()
    once: bool = False
    after_first: bool = False
    hbm_bytes: int = 0
    segments: tuple = ()


def _ports(spec, links, rank):
    if spec["domain"] == "pp":
        return tuple((link, rank, "tx") for link in links) + tuple(
            (link, spec["target_pp_rank"], "rx") for link in links)
    if spec["domain"] == "host":
        return tuple((link, rank, spec["direction"]) for link in links)
    return tuple((link, rank, direction) for link in links for direction in ("tx", "rx"))


@dataclass
class BlockServices:
    fetch: list
    decode: list
    body: list
    publish: list


@dataclass
class WavePlan:
    blocks: list
    parts: dict
    send_ops: dict
    recv_ops: dict
    sends: dict


class Stage:
    """Services, memory and resource totals of one representative GPU in a PP group."""

    def __init__(self, rank, train, services, variants):
        self.rank = rank
        self.hbm_capacity = services.hbm_capacity
        pp, vpp, waves = train["pp"], train["vpp"], train["waves"]
        self.order = chunk_order(pp, vpp, waves, rank)
        self.chunks = defaultdict(list)
        self.parts = {}
        self.work = services.work_by_rank[rank]
        self.time = Counter()
        self.memory = Counter()
        self.waves = {}
        self.audit = []
        self.conversions = Counter()
        self.math = Counter()
        self.packed = "packed" in train
        self.memory["pipeline_bytes"] = 0
        persistent = []
        for index, (indices, workload) in enumerate(variants):
            # The first (longest) pack provides persistent state and the one
            # setup/sync/update chain. Other lengths only contribute wave work.
            blocks = [block for block in workload["blocks"] if block["pp_rank"] == rank]
            bundle = WavePlan(blocks, {}, {}, {}, {})
            self.indices = indices
            if not index:
                persistent = blocks
            for wave in indices:
                self.waves[wave] = bundle
            for i, block in enumerate(blocks):
                entries = block.get("precision_audit", ())
                if index:
                    entries = [e for e in entries if e["phase"] not in ("setup", "sync", "optimizer")]
                self._audit(block["layer"], entries)
                if not index:
                    chunk = block["vpp_rank"] * pp + rank
                    self.chunks[chunk].append(i)
                    for key in ("parameter_bytes", "gradient_bytes", "optimizer_bytes",
                                "retained_weight_bytes", "host_bytes"):
                        self.memory[key] += block.get(key, 0)
                    for phase in ("setup", "sync", "optimizer"):
                        self.parts[i, phase] = self._price(services, block[phase], phase, 1)
                for phase in ("forward", "recompute", "backward"):
                    bundle.parts[i, phase] = self._price(services, block[phase], phase, len(indices))
            if pp > 1:
                self._boundaries(services, pp, vpp, workload["pipeline_shape"], bundle)
        self._residency(train, persistent)

    def _audit(self, layer, entries):
        self.by_id = {}
        for record in entries:
            row = dict(record, pp_rank=self.rank, layer=layer, conversion_ns=0,
                       compute_ns=0, transfer_ns=0, conversion_step_bytes=0,
                       conversion_step_instructions=0)
            if self.packed and row["phase"] not in ("setup", "sync", "optimizer"):
                row["microbatch_indices"] = self.indices
            self.by_id[row["precision_id"]] = row
            self.audit.append(row)

    def _boundaries(self, services, pp, vpp, shape, bundle):
        compiler = PrecisionCompiler(services.policy)
        for direction, phase, delta in (("F", "forward", 1), ("B", "backward", -1)):
            chunks = [logical for kind, wave, logical in self.order
                      if kind == direction and wave in self.indices]
            sends = sum(0 <= logical + delta < pp * vpp for logical in chunks)
            receives = sum(0 <= logical - delta < pp * vpp for logical in chunks)
            tensor = dict(dtype="bf16", shape=shape)
            pack = compiler.transfer("pipeline", phase, tensor,
                                     send_shape=None if sends else (),
                                     receive_shape=None if receives else ())
            self._audit("pipeline", [pack["audit"]])
            packet = pack["wire_bytes"]
            self.memory["pipeline_bytes"] = max(self.memory["pipeline_bytes"],
                                                2 * packet + pack["workspace_bytes"])
            bundle.send_ops[direction] = [
                self._compute(services, "pipeline", op, sends) for op in pack["before"]]
            bundle.recv_ops[direction] = [
                self._compute(services, "pipeline", op, receives) for op in pack["after"]]
            if sends:
                spec = dict(name="pipeline", collective="p2p", bytes=packet,
                            group_size=2, domain="pp", target_pp_rank=(self.rank + delta) % pp,
                            precision_id=pack["audit"]["precision_id"])
                bundle.sends[direction] = self._transfer(services, phase, spec, sends,
                                                        category="pipeline")

    def _residency(self, train, persistent):
        # Pay the block's workspace while its saved activations are still live.
        peak = -1
        live = 0
        for direction, wave, logical in self.order:
            bundle = self.waves[wave]
            blocks = bundle.blocks
            phase = "forward" if direction == "F" else "backward"
            ids = self.chunks[logical]
            if direction == "B":
                ids = ids[::-1]
            for j, i in enumerate(ids):
                block = blocks[i]
                if direction == "F":
                    live += block["activation_bytes"]
                extra = 0
                if train[phase + "_prefetch"] and j + 1 < len(ids):
                    extra = blocks[ids[j + 1]][phase].get("prefetch_bytes", 0)
                workspace = block.get(phase + "_workspace_bytes", block["workspace_bytes"])
                total = live + workspace + extra
                if total > peak:
                    peak = total
                    self.peak_event = dict(phase=phase, wave=wave, layer=block["layer"])
                    self.memory["activation_bytes"] = live
                    self.memory["workspace_bytes"] = workspace
                    self.memory["prefetch_bytes"] = extra
                if direction == "B":
                    live -= block["activation_bytes"]
        if live:
            raise RuntimeError("unbalanced activation lifetime")
        for block in persistent:
            workspace = block.get("optimizer_workspace_bytes", 0)
            if workspace > peak:
                peak = workspace
                self.peak_event = dict(phase="optimizer", layer=block["layer"])
                self.memory["workspace_bytes"] = workspace
                self.memory["activation_bytes"] = self.memory["prefetch_bytes"] = 0

    def _compute(self, services, phase, op, count):
        once = op.get("once_per_step", False)
        after_first = op.get("after_first_wave", False)
        if once and after_first:
            raise ValueError("inconsistent wave schedule")
        first = int(phase in ("setup", "sync", "optimizer") or 0 in self.indices)
        repeats = first if once else count - (first if after_first else 0)
        row = self.by_id.get(op.get("precision_id"))
        if row is not None and after_first:
            row["gradient_accumulation_executions"] = repeats
            row["gradient_accumulation_ns"] = 0
        if not repeats:
            return Service(op["name"], 0, once=once, after_first=after_first)
        if row and (services.measured or services.catalog is not None):
            op = dict(op, inputs={k: v["result"]["encoding"] for k, v in row["inputs"].items()},
                      output_encoding=row["output_encoding"])
        ns, work, _ = services.price(phase, op, self.rank, False)
        self.time[phase + "_compute"] += repeats * ns
        self.work.update({name: value * repeats for name, value in work.items()})
        if "conversion" in op:
            self.conversions.update(service_ns=repeats * ns, bytes=repeats * op["bytes"],
                                    instructions=repeats * op["flops"], calls=repeats)
            if row is not None:
                row["conversion_ns"] += ns * repeats
                row["conversion_step_bytes"] += repeats * op["bytes"]
                row["conversion_step_instructions"] += repeats * op["flops"]
        else:
            key = services.compute_key(op)
            self.math[key] += repeats * op["flops"]
            if row is not None:
                if after_first:
                    row["gradient_accumulation_ns"] += ns * repeats
                else:
                    row["resource"] = key
                row["compute_ns"] += ns * repeats
        return Service(op["name"], ns, (("compute", self.rank),), once, after_first, work["hbm"])

    def _transfer(self, services, phase, comm, count, category=None):
        row = self.by_id.get(comm.get("precision_id"))
        if row is not None:
            comm = dict(comm, wire=row["wire"]["encoding"])
        ns, work, links = services.price(phase, comm, self.rank, True)
        self.work.update({name: value * count for name, value in work.items()})
        if comm["domain"] == "pp":
            # A single transfer reserves both ports. The receiver also writes
            # the payload to local HBM without incurring another link service.
            services.work_by_rank[comm["target_pp_rank"]]["hbm"] += work["hbm"] * count
        self.time[(category or phase) + "_comm"] += ns * count
        if row is not None:
            row["transfer_ns"] += ns * count
        return Service(comm["name"], ns, _ports(comm, links, self.rank), hbm_bytes=work["hbm"])

    def _price(self, services, spec, phase, count):
        parts = BlockServices([], [], [], [])
        transfers = defaultdict(list)
        for comm in spec["comm"]:
            transfers[comm.get("before_op", len(spec["ops"]))].append(comm)
        for i in range(len(spec["ops"]) + 1):
            for comm in transfers.pop(i, ()):
                service = self._transfer(services, phase, comm, count)
                if not service.duration:
                    continue
                if comm.get("timing") == "before" and phase in ("forward", "backward", "setup"):
                    parts.fetch.append(service)
                elif phase == "optimizer" and comm.get("timing") == "after":
                    parts.publish.append(service)
                else:
                    parts.body.append(service)
            if i == len(spec["ops"]):
                break
            op = spec["ops"][i]
            service = self._compute(services, phase, op, count)
            timing = op.get("timing")
            if timing == "before":
                parts.decode.append(service)
            elif timing == "pack":
                parts.fetch.append(service)
            elif timing == "after":
                parts.publish.append(service)
            else:
                # Collapse serial kernels only after pricing each separately.
                previous = parts.body[-1] if parts.body else None
                duration = service.duration
                hbm = service.hbm_bytes
                segments = ((duration, hbm),) if self.hbm_capacity and duration else ()
                if (previous and previous.ports == service.ports
                        and previous.once == service.once
                        and previous.after_first == service.after_first):
                    parts.body.pop()
                    duration += previous.duration
                    hbm += previous.hbm_bytes
                    segments = previous.segments + segments
                parts.body.append(replace(service, label="compute", duration=duration,
                                          hbm_bytes=hbm, segments=segments))
        if transfers:
            raise ValueError("invalid communication boundary")
        return parts

    def report(self, peaks):
        # Logical HBM traffic may hit cache. Do not claim it as mandatory work.
        limits = {k: self.math.get(k, n) / peaks[k] / NS_PER_MS for k, n in self.work.items()
                  if k in self.math or k in ("nvlink", "nic", "pcie")}
        memory = sum(v for k, v in self.memory.items() if k != "host_bytes")
        return dict(pp_rank=self.rank, work=dict(self.work), resource_lower_ms=limits,
                    memory=dict(self.memory), peak_memory_bytes=memory, peak_event=self.peak_event,
                    conversions=dict(self.conversions),
                    service_ms={k: v / NS_PER_MS for k, v in self.time.items()})


@dataclass
class _ActiveHBM:
    demand: dict
    remaining: Fraction
    since: int
    speed: Fraction = Fraction(1)


class _SharedHBM:
    """Logical bytes uniformly serviced over each kernel's solo duration."""

    def __init__(self, capacity):
        self.capacity = ratio(capacity)
        self.active = {}
        self.segments = {}

    def start(self, key, service, rank, queue):
        if not service or not service.hbm_bytes:
            queue.schedule(key, queue.time_ns + (service.duration if service else 0))
            return
        # Keep the same compute reservation through a coalesced sequence, but
        # change its HBM demand at each kernel boundary. A PP send includes
        # the remote write once, even on multi-link paths.
        endpoints = {rank, *(port[1] for port in service.ports)}
        segments = service.segments or ((service.duration, service.hbm_bytes),)
        self.segments[key] = (endpoints, iter(segments))
        self.advance(key, queue)

    def advance(self, key, queue):
        """Return True while another kernel holds the same reservation."""
        self.active.pop(key, None)
        if key not in self.segments:
            return False
        endpoints, segments = self.segments[key]
        part = next(segments, None)
        if part is None:
            del self.segments[key]
            return False
        duration, size = part
        if size:
            rate = ratio(size) / duration
            demand = dict.fromkeys(endpoints, rate)
            self.active[key] = _ActiveHBM(demand, Fraction(duration), queue.time_ns)
        queue.schedule(key, queue.time_ns + duration)
        return True

    def rebalance(self, queue):
        # Disjoint and unsaturated groups progress at their solo rates.
        load = Counter()
        for stage in self.active.values():
            load.update(stage.demand)
        saturated = {rank for rank, total in load.items() if total > self.capacity}
        speeds = {}
        if saturated:
            contenders = {key: stage.demand for key, stage in self.active.items()
                          if not saturated.isdisjoint(stage.demand)}
            capacities = {rank: self.capacity for rank in load}
            unit = [Fraction(1)] * len(contenders)
            speeds = dict(zip(contenders, weighted_rates(list(contenders.values()), capacities, unit, unit)))
        now = queue.time_ns
        for key, stage in self.active.items():
            speed = speeds.get(key, 1)
            if speed != stage.speed:
                stage.remaining -= (now - stage.since) * stage.speed
                stage.since, stage.speed = now, speed
                queue.schedule(key, now + ceil(stage.remaining / speed))


class PipelineGraph:
    def __init__(self, hbm_capacity=None):
        self.tasks = []
        self.ns = {}
        self.ports = {}
        self.services = {}
        self.hbm_capacity = hbm_capacity

    def add(self, label, rank, lane, parents=(), service=None):
        self.tasks.append(dict(id=label, rank=rank, lane=lane, parents=parents))
        self.ns[label] = service.duration if service else 0
        self.ports[label] = service.ports if service else ()
        if self.hbm_capacity is not None:
            self.services[label] = service
        return label

    def chain(self, prefix, rank, lane, parts, parents=(), *, wave=0):
        for j, part in enumerate(parts):
            if (part.once and wave) or (part.after_first and not wave):
                continue
            name = f"{prefix}/{j}.{part.label}"
            parents = (self.add(name, rank, lane, parents, part),)
        return parents

    def replay(self):
        """Reserve full-duplex ports in readiness order. Independent lanes can overlap."""
        nodes, _ = graph(self.tasks, self.ns, {})
        children = defaultdict(list)
        pending = {}
        for key, node in nodes.items():
            pending[key] = len(node.parents)
            for parent in node.parents:
                children[parent].append(key)
        ready = [key for key in nodes if not pending[key]]
        queue = EventQueue()
        shared = _SharedHBM(self.hbm_capacity) if self.hbm_capacity is not None else None
        scheduled, end, tail = {}, {}, {}
        while True:
            for key in sorted(ready):
                node = nodes[key]
                # Reserve once in readiness order. A queued task retains its
                # place even if sharing changes a predecessor's completion.
                if key not in scheduled:
                    ports = self.ports[key]
                    parents = set(node.parents)
                    parents.update(tail[p] for p in ports if p in tail)
                    scheduled[key] = replace(node, parents=tuple(sorted(parents)))
                    for port in ports:
                        tail[port] = key
                    blocked = [parent for parent in parents if parent not in end]
                    if blocked:
                        pending[key] = len(blocked)
                        for parent in blocked:
                            children[parent].append(key)
                        continue
                if shared:
                    shared.start(key, self.services[key], node.rank, queue)
                else:
                    queue.schedule(key, queue.time_ns + node.ns)
            if shared:
                shared.rebalance(queue)
            batch = queue.nextBatch()
            if batch is None:
                break
            ready = []
            finished = [notice.execution for notice in batch.notices]
            while finished:
                key = finished.pop()
                if shared and shared.advance(key, queue):
                    continue
                end[key] = batch.time_ns
                if shared:
                    node = scheduled[key]
                    start = max((end[p] for p in node.parents), default=0)
                    scheduled[key] = replace(node, ns=batch.time_ns - start)
                for child in children[key]:
                    pending[child] -= 1
                    if pending[child]:
                        continue
                    # A reserved zero-duration service releases with the port.
                    # Its successors join the same readiness tie-break.
                    if child in scheduled and not self.ns[child]:
                        finished.append(child)
                    else:
                        ready.append(child)
        if len(end) != len(nodes):
            raise RuntimeError("incomplete pipeline replay")
        starts, ends, path = full_times(scheduled, tuple(scheduled))
        if end != ends:
            raise RuntimeError("event replay and critical chain disagree")
        critical = [dict(id=k, start_ms=starts[k] / NS_PER_MS, end_ms=ends[k] / NS_PER_MS)
                    for k in path if self.ns[k]]
        return max(end.values()), critical, len(scheduled)


def _layers(dag, stage, name, ids, forward, prefetch, wave):
    rank = stage.rank
    wave_parts = stage.waves[wave].parts
    phase = "forward" if forward else "backward"
    pending = ()
    for index, i in enumerate(ids):
        parts = wave_parts[i, phase]
        prefix = f"{name}/{i}"
        if not prefetch or index == 0:
            pending = dag.chain(prefix + "/fetch", rank, 0, parts.fetch)
        ready = dag.add(prefix + "/ready", rank, 0, pending)
        if prefetch and index + 1 < len(ids):
            nxt = ids[index + 1]
            fetch = wave_parts[nxt, phase].fetch
            pending = dag.chain(f"{name}/{nxt}/fetch", rank, 4, fetch, (ready,))
        dag.chain(prefix + "/decode", rank, 0, parts.decode)
        if not forward:
            dag.chain(prefix + "/recompute", rank, 0, wave_parts[i, "recompute"].body, wave=wave)
        dag.chain(prefix + "/" + phase, rank, 0, parts.body, wave=wave)
        yield i


def _body(dag, stage, train):
    rank = stage.rank
    pp, chunks = train["pp"], train["pp"] * train["vpp"]
    for (i, phase), parts in stage.parts.items():
        if phase == "setup":
            dag.chain(f"setup/{rank}/{i}", rank, 0, parts.fetch + parts.decode + parts.body)
    reductions = []
    deferred = []
    for index, (direction, wave, logical) in enumerate(stage.order):
        bundle = stage.waves[wave]
        name = f"{direction}/{logical}/{wave}"
        incoming = logical - 1 if direction == "F" else logical + 1
        parents = []
        if 0 <= incoming < chunks:
            parents.append(f"{direction}/{incoming}/{wave}/send")
        if direction == "B":
            parents.append(f"F/{logical}/{wave}/done")
        dag.add(name + "/start", rank, 0, parents)
        if 0 <= incoming < chunks:
            dag.chain(name + "/receive", rank, 0, bundle.recv_ops.get(direction, ()))
        forward = direction == "F"
        prefetch = train["forward_prefetch" if forward else "backward_prefetch"]
        ids = stage.chunks[logical]
        for i in _layers(dag, stage, name, ids if forward else ids[::-1], forward, prefetch, wave):
            sync = stage.parts[i, "sync"].body
            if forward or wave != train["waves"] - 1 or not sync:
                continue
            if train["overlap_grad_reduce"]:
                ready = dag.add(f"grad/{rank}/{i}", rank, 0)
                reductions.extend(dag.chain(f"sync/{rank}/{i}", rank, 2, sync, (ready,)))
            else:
                deferred.append((i, sync))
        outgoing = logical + (1 if forward else -1)
        if 0 <= outgoing < chunks:
            dag.chain(name + "/encode", rank, 0, bundle.send_ops.get(direction, ()))
        done = dag.add(name + "/done", rank, 0)
        if 0 <= outgoing < chunks:
            lane = int(_async_send(train, rank, index))
            dag.add(name + "/send", rank, lane, (done,), bundle.sends.get(direction))
    for i, services in deferred:
        dag.chain(f"sync/{rank}/{i}", rank, 0, services)
    return dag.add(f"sync/{rank}/done", rank, 0, reductions)


def replay(stages, train):
    dag = PipelineGraph(stages[0].hbm_capacity)
    barrier = [_body(dag, stage, train) for stage in stages]
    for stage in stages:
        rank = stage.rank
        dag.add(f"update/{rank}", rank, 0, barrier)
        for (i, phase), parts in stage.parts.items():
            if phase != "optimizer":
                continue
            name = f"optimizer/{rank}/{i}"
            dag.chain(name + "/local", rank, 0, parts.body)
            ready = dag.add(name + "/ready", rank, 0)
            lane = 3 if train["overlap_param_gather"] else 0
            dag.chain(name + "/publish", rank, lane, parts.publish, (ready,))
    return dag.replay()
