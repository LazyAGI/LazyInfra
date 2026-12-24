"""Static work-unit boundaries and runtime selection rules for stream scheduling."""
from collections import defaultdict
from dataclasses import dataclass

from .contracts import Record, sort_key
from .mesh import require


def pipeline_order(stages, waves, stage, method):
    require(0 <= stage < stages and waves > 0, "pipeline", stage, waves, stages)
    forward = [("F", i) for i in range(waves)]
    backward = [("B", i) for i in range(waves)]
    if method == "gpipe":
        return waves, tuple(forward + backward[::-1])
    require(method == "1f1b", "pipeline", stage, method)
    warm = min(waves, stages - stage - 1)
    run = forward[:warm]
    for i in range(waves - warm):
        run.extend((forward[warm + i], backward[i]))
    return warm, tuple(run + backward[waves - warm:])


def _work(t, delay_dw):
    if t.phase not in ("forward", "backward") or "index" in t.attrs:
        return None
    spec = t.attrs.get("schedule", {})
    if t.phase == "forward" and t.id.purpose != "replay":
        return "F"
    if delay_dw:
        require(spec.get("splittable", True), "unsplittable", t.id)
        if spec.get("weight_gradient", t.id.operation.endswith(("DW", "DGamma", "DBias"))):
            return "W"
    return "B"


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


def select_segment(segments, submitted, published, cursors):
    """Only the caller's *visible* snapshots enter this choice."""
    choices = (s for s in segments if s.instructions[0] not in submitted
               and s.ready(submitted, published, cursors))
    return min(choices, key=lambda s: s.key, default=None)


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
        if "fetch_for" in spec:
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
        require(type(distance) is int and distance >= 0, "distance", command, distance)
        i = order.index(reader)
        known = spec.get("known", True) and spec.get("switch", True)
        trigger = order[i-distance] if known and 0 < distance <= i else None
        omit = {targets[k][1].get("arrival", k) for k in reads[reader]}
        demand = tuple(s for s in instructions[reader].requires if s.instruction not in omit)
        position = spec.get("position", policy.get("fetch_position", "reader"))
        require(position in ("entry", "reader"), "position", command, position)
        if not known or policy.get("pipeline") == "interleaved" and not spec.get("known", False):
            trigger = None
            position = "reader"
        if position == "entry":
            trigger = None
        elif trigger is not None:
            position = "after"
        mode = spec.get("trigger", "host" if position == "entry" else "device")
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
        if i < len(numbered):
            edges.extend((queue[-1], k) for k in numbered[i])
        if any(f.position == "entry" for f in items):
            edges.extend((queue[-1], k) for group in numbered[1:] for k in group)


def _labels(instructions, ids, policy, stages):
    labels = {}
    for k in ids:
        t = instructions[k]
        kind = _work(t, policy.get("delay_dw", False))
        if kind:
            logical = t.stage[0] + stages * t.stage[1]
            labels[k] = kind, t.wave, logical
    return labels


class Pipeline:
    """Derived per-base constraints, without any mutable execution state."""
    def __init__(self, base, instructions, policy):
        self.policy = policy
        compiled = base.training.get("pipeline", "free")
        self.mode = policy.get("pipeline", compiled)
        require(compiled == "free" or compiled == self.mode, "pipeline", "base", self.mode, compiled)
        require(self.mode in ("free", "1f1b", "gpipe", "interleaved"), "pipeline", "mode", self.mode)
        self.warm = {}
        self.labels = {}
        self.fetches = {}
        self.edges = []
        self.orders = {}
        stages = base.training.get("P", 1)
        waves = len(base.training.get("waves", ())) or base.training.get("M", 1)
        for rank, ir in base.ranks.items():
            ids = [t.id for t in ir.instructions]
            labels = _labels(instructions, ids, policy, stages)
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
                    if kind != "W":
                        require((kind, wave) in order, "pipeline", key, (kind, wave))
                        groups[kind, wave].append(key)
                prior = []
                local = []
                for unit in order:
                    if groups[unit]:
                        self.edges.extend((x, y) for x in prior for y in groups[unit])
                        prior = groups[unit]
                        local.extend(prior)
                local.extend(k for k in ids if k not in labels or labels[k][0] == "W")
            self.fetches[rank] = _fetches(instructions, local, policy)
            _positions(instructions, local, self.fetches[rank], self.edges)

    def segments(self, host, instructions):
        """Group contiguous commands by unit and split at declared switch/call boundaries."""
        if self.mode != "interleaved" and not self.policy.get("delay_dw"):
            return ()
        rank = host[0].rank if host else None
        fetch = {f.command for f in self.fetches.get(rank, ())}
        groups = []
        arrivals = {instructions[f.reader].id: f.demand for f in self.fetches.get(rank, ())}
        for k in host:
            spec = instructions[k].attrs.get("schedule", {})
            label = spec.get("unit", self.labels.get(k))
            if not label or k in fetch or k.purpose == "receive":
                continue
            boundary = (k.purpose == "submit" or spec.get("switch_before"))
            if not groups or groups[-1][0] != label or boundary or groups[-1][2]:
                groups.append([label, [], False])
            groups[-1][1].append(k)
            groups[-1][2] = spec.get("switch", k.purpose == "submit")
        result, last, forward = [], {}, defaultdict(list)
        for (kind, wave, logical), keys, switch in groups:
            if kind == "F":
                forward[wave, logical].extend(s for k in keys for s in instructions[k].provides)
        for label, keys, switch in groups:
            kind, wave, logical = label
            host_deps, inputs = [], []
            if label in last:
                host_deps.append(last[label])
            if kind in ("B", "W"):
                inputs.extend(forward[wave, logical])
            first = None
            for k in keys:
                t = instructions[k]
                spec = t.attrs.get("schedule", {})
                host_deps.extend(spec.get("host_after", ()))
                inputs.extend(spec.get("wait_device", ()))
                inputs.extend(s for s in arrivals.get(k, t.requires) if s.instruction not in keys
                              and s.instruction not in fetch)
                if k.purpose == "submit" and first is None:
                    first = t.attrs["group"], t.attrs["serial"]
            result.append(Segment(kind, wave, logical, keys, tuple(dict.fromkeys(host_deps)),
                                  tuple(dict.fromkeys(inputs)), first, bool(switch)))
            last[label] = keys[-1]
        return tuple(result)
