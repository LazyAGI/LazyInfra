"""Static work-unit boundaries and runtime selection rules for stream scheduling."""
from collections import defaultdict
from dataclasses import dataclass

from ..common.contracts import Record, require, sort_key


def pipeline_order(stages, waves, stage, method):
    require(0 <= stage < stages and waves > 0, "pipeline", stage, waves, stages)
    if method == "gpipe":
        forward = [("F", wave) for wave in range(waves)]
        backward = [("B", wave) for wave in reversed(range(waves))]
        return waves, tuple(forward + backward)
    require(method == "1f1b", "pipeline", stage, method)
    order = chunk_order(stages, 1, waves, stage)
    return _warm_count(stages, 1, waves, stage), tuple((kind, wave) for kind, wave, _ in order)


def _warm_count(pp, vpp, waves, rank):
    distance = pp - rank - 1
    return min(waves, distance) if vpp == 1 else min(waves * vpp, 2 * distance + pp * (vpp - 1))


def async_send(train, rank, index):
    if not train["overlap_p2p_comm"]:
        return False
    if train["overlap_p2p_comm_warmup_flush"]:
        return True
    pp, vpp, waves = train["pp"], train["vpp"], train["wave_count"]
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
    require(0 <= rank < pp and waves > 0, "pipeline", rank, waves, pp)
    # Drain a short final group separately so a later chunk never waits on
    # the first backward of a microbatch whose own forward is still queued.
    tail = waves % pp
    if vpp > 1 and tail and waves > pp:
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


def delayable(t):
    """Only independent compute launches may trade dispatch order for longer liveness."""
    spec = t.attrs.get("schedule", {})
    default = t.phase == "backward" and spec.get("weight_gradient", False)
    return (t.phase in ("forward", "backward") and t.kind == "compute" and "index" not in t.attrs
            and spec.get("delayable", default) is True and spec.get("splittable", True) is True
            and "atomic" not in spec and len(t.attrs.get("covered", ())) <= 1)


@dataclass(frozen=True)
class Segment(Record):
    """One non-preempted slice of a work unit. Inputs exclude its own fetches."""
    kind: str
    wave: int
    logical: int
    instructions: tuple
    host: tuple
    inputs: tuple
    first_call: object
    switch: bool
    path: object = 0

    @property
    def key(self):
        return ({"B": 0, "F": 1, "W": 2}[self.kind], self.wave, -self.logical,
                sort_key(self.instructions[0]))

    def ready(self, submitted, published, cursors):
        if not all(k in submitted for k in self.host):
            return False
        if self.first_call:
            group, serial = self.first_call
            if cursors.get(group, 0) != serial:
                return False
        return all(signal in published for signal in self.inputs)


@dataclass(frozen=True)
class Fetch(Record):
    command: object
    reader: object
    trigger: object
    demand: tuple
    distance: int
    mode: str
    position: str
    target: tuple
    group: object
    serial: object


def _transfers(instructions, order, policy):
    """Bind movement calls to their first local consumer and destination."""
    ends = {k: instructions[k] for k in order if k.purpose == "complete"
            and instructions[k].attrs.get("protocol") in ("Expand", "H2D")}
    consumers = {}
    for k in order:
        for p in instructions[k].predecessors:
            if p in ends and instructions[k].kind == "compute":
                consumers.setdefault(p, k)
    events = {}
    for end, t in ends.items():
        if end not in consumers:
            continue
        command = next(p for p in t.predecessors if p.purpose == "submit")
        options = policy.get("fetches", {}).get(command, {})
        events[command] = dict(fetch_for=consumers[end], arrival=end, target=t.allocate,
                               known=not instructions[command].attrs.get("bitmap"))
        events[command].update(options)
    return events


def _fetches(instructions, rank_order, policy):
    """Compute trial and fallback independently. Do not wait on the requested value."""
    reads = defaultdict(list)
    targets = {}
    automatic = _transfers(instructions, rank_order, policy)
    for k in rank_order:
        spec = dict(automatic.get(k, {}))
        spec.update(instructions[k].attrs.get("schedule", {}))
        if "fetch_for" in spec and (not spec.get("scheduled") or "movement" in policy):
            reader = spec["fetch_for"]
            require(reader in rank_order, "fetch", k, reader)
            reads[reader].append(k)
            targets[k] = (reader, spec)
    if not targets:
        return ()
    # The caller may supply the numbered first-use list explicitly.
    order = policy.get("readers", {}).get(rank_order[0].rank)
    if order is None:
        order = [k for k in rank_order if k not in targets and instructions[k].kind == "compute"]
    result = []
    for command, (reader, spec) in targets.items():
        require(reader in order, "fetch", command, reader)
        t = instructions[command]
        distance = spec.get("distance", policy.get("distance", 0))
        if policy.get("movement") == "demand":
            distance = 0
        require(type(distance) is int and distance >= 0, "distance", command, distance)
        i = order.index(reader)
        known = spec.get("known", True) and spec.get("switch", True)
        trigger = order[i-distance] if known and 0 < distance <= i else None
        omit = {targets[k][1].get("arrival", k) for k in reads[reader]}
        demand = tuple(s for s in instructions[reader].requires if s.instruction not in omit)
        position = spec.get("position", policy.get("fetch_position", "reader"))
        require(position in ("entry", "reader"), "position", command, position)
        if (policy.get("movement") == "demand" or not known or
                policy.get("pipeline") == "interleaved" and not spec.get("known", False)):
            trigger = None
            position = "reader"
        if position == "entry":
            trigger = None
        elif trigger is not None:
            position = "after"
        mode = "device" if not distance and policy.get("movement") == "demand" else spec.get(
            "trigger", "host" if position == "entry" else "device")
        require(mode in ("device", "host"), "trigger", command, mode)
        result.append(Fetch(command, reader, trigger, demand, distance, mode, position,
                            spec.get("target", t.allocate), t.attrs.get("group"), t.attrs.get("serial")))
    return tuple(result)


def _positions(instructions, order, fetches, edges):
    if not fetches:
        return
    rank = order[0].rank
    commands = {f.command for f in fetches}
    groups = defaultdict(list)
    labels = {}
    for k in order:
        spec = instructions[k].attrs.get("schedule", {})
        if k not in commands and (instructions[k].kind == "compute" or "unit" in spec):
            labels[k] = spec.get("unit", k)
            groups[labels[k]].append(k)
    numbered = list(groups.values())
    positions = {label: i for i, label in enumerate(groups)}
    slots = defaultdict(list)
    for f in fetches:
        anchor = f.trigger or f.reader
        require(anchor in labels, "fetch_position", rank, anchor)
        index = 0 if f.position == "entry" else positions[labels[anchor]] + int(f.trigger is not None)
        slots[index].append(f)
    for i, items in slots.items():
        ordered = sorted(items, key=lambda x: sort_key((x.group, x.serial, x.command)))
        queue = [f.command for f in ordered]
        edges.extend(zip(queue, queue[1:]))
        if i:
            edges.extend((k, queue[0]) for k in numbered[i-1])
        edges.extend((f.command, f.reader) for f in items)
        if any(f.position == "entry" for f in items):
            edges.extend((queue[-1], k) for group in numbered[1:] for k in group)


class Pipeline:
    """Derived per-base constraints, without any mutable execution state."""
    def __init__(self, base, instructions, policy):
        self.policy = policy
        require(policy.get("movement", "fixed") in ("fixed", "demand"), "movement", "schedule")
        for name in ("max_delay", "staging_bytes"):
            if name in policy:
                require(type(policy[name]) is int and policy[name] >= 0, "limit", name, policy[name])
        compiled = base.training.get("pipeline", "free")
        self.mode = policy.get("pipeline", compiled)
        require(compiled == "free" or compiled == self.mode, "pipeline", "base", self.mode, compiled)
        require(self.mode in ("free", "1f1b", "gpipe", "interleaved"), "pipeline", "mode", self.mode)
        self.warm = {}
        self.labels = {}
        self.delayed = set()
        self.fetches = {}
        self.edges = []
        self.orders = {}
        stages = base.training.get("P", 1)
        waves = len(base.training.get("waves", ())) or base.training.get("M", 1)
        for rank, ir in base.ranks.items():
            ids = [t.id for t in ir.instructions]
            labels = {}
            for t in ir.instructions:
                spec = t.attrs.get("schedule", {})
                require(type(spec.get("delayable", False)) is bool, "delayable", t.id)
                if "unit" in spec:
                    unit = spec["unit"]
                    require(isinstance(unit, tuple) and len(unit) == 3 and unit[0] in ("F", "B"), "unit", t.id)
                if t.phase in ("forward", "backward") and "index" not in t.attrs:
                    kind = "F" if t.phase == "forward" and t.id.purpose != "replay" else "B"
                    labels[t.id] = kind, t.wave, t.stage[0] + stages * t.stage[1]
                    if policy.get("delay_dw") and delayable(t):
                        self.delayed.add(t.id)
            self.labels.update(labels)
            local = ids
            if self.mode in ("1f1b", "gpipe") and labels:
                stage = instructions[next(iter(labels))].stage[0]
                warm, order = pipeline_order(stages, waves, stage, self.mode)
                self.warm[rank] = warm
                self.orders[rank] = order
                groups = defaultdict(list)
                for key, (kind, wave, logical) in labels.items():
                    require(logical == stage, "virtual", key, logical)
                    if kind == "F" or key not in self.delayed:
                        require((kind, wave) in order, "pipeline", key, (kind, wave))
                        groups[kind, wave].append(key)
                prior = []
                local = []
                for unit in order:
                    if groups[unit]:
                        self.edges.extend((x, y) for x in prior for y in groups[unit])
                        prior = groups[unit]
                        local.extend(prior)
                local.extend(k for k in ids if k not in labels or k in self.delayed and labels[k][0] == "B")
            self.fetches[rank] = _fetches(instructions, local, policy)
            _positions(instructions, local, self.fetches[rank], self.edges)

    def segments(self, host, instructions, paths, launches):
        """Group contiguous commands by unit and split at declared switch/call boundaries."""
        if self.mode != "interleaved" and not self.policy.get("delay_dw"):
            return ()
        rank = host[0].rank if host else None
        fetches = self.fetches.get(rank, ())
        fetch = {f.command for f in fetches}
        groups = []
        arrivals = {f.reader: f.demand for f in fetches}
        for k in host:
            spec = instructions[k].attrs.get("schedule", {})
            label = self.labels.get(k, spec.get("unit"))
            if not label or k in fetch or k.purpose == "receive":
                continue
            boundary = (k.purpose == "submit" or spec.get("switch_before") or
                        self.policy.get("delay_dw") and "atomic" not in spec)
            if not groups or groups[-1][0] != label or boundary or groups[-1][2]:
                groups.append([label, [], False])
            groups[-1][1].append(k)
            groups[-1][2] = k in self.delayed or spec.get("switch", k.purpose == "submit")
        result, last, forward = [], {}, defaultdict(list)
        for (kind, wave, logical), keys, switch in groups:
            if kind == "F":
                forward[wave, logical].extend(s for k in keys for s in instructions[k].provides)
        for label, keys, switch in groups:
            kind, wave, logical = label
            host_deps = []
            inputs = list(forward[wave, logical]) if kind == "B" else []
            if keys[0] not in self.delayed:
                if label in last:
                    host_deps.append(last[label])
                last[label] = keys[-1]
            first = None
            for k in keys:
                t = instructions[k]
                host_deps.extend(p for p in launches[k].host_after if p not in keys)
                inputs.extend(launches[k].wait_device)
                inputs.extend(s for s in arrivals.get(k, t.requires) if s.instruction not in keys
                              and s.instruction not in fetch)
                if k.purpose == "submit" and first is None:
                    first = t.attrs["group"], t.attrs["serial"]
            result.append(Segment(kind, wave, logical, keys, tuple(dict.fromkeys(host_deps)),
                                  tuple(dict.fromkeys(inputs)), first, bool(switch), paths[keys[0]]))
        return tuple(result)
