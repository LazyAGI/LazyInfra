"""Finite, prefix-addressed stream decisions for a read-only BasePlan."""
from collections import defaultdict
from collections.abc import Mapping
from functools import cached_property
from dataclasses import dataclass, replace

from ..common.contracts import Failure, Incompatible, Record, digest, freeze, require, sort_key
from .compiler import Decision
from .exchange import ordered as topology
from .pipeline import Pipeline


KINDS = ("compute", "control", "collective", "p2p", "copy")


@dataclass(frozen=True)
class StreamSpec(Record):
    kinds: tuple = KINDS
    priorities: tuple = (0,)
    engine: str = "generic"
    domain: object = None
    scope: str = "launch"


@dataclass(frozen=True)
class Device(Record):
    streams: tuple
    depth: int
    record_ns: int = 0
    wait_ns: int = 0
    host_record_ns: int = 0
    host_wait_ns: int = 0

    @classmethod
    def from_machine(cls, machine, rank):
        if machine is None or rank >= len(machine.devices):
            raise Incompatible("capabilities", rank, pending=True)
        info = tuple(machine.devices.values())[rank]["capabilities"]
        keys = ("streams", "priorities", "queue_depth", "record_ns", "wait_ns", "scope")
        if any(info.get(k) is None for k in keys):
            raise Incompatible("capabilities", rank, required=keys, pending=True)
        specs = []
        for engine, count in info["streams"].items():
            kinds = KINDS if engine in ("compute", "generic") else (engine,)
            allowed = info.get("stream_kinds", {}).get(engine, kinds)
            priority = info.get("stream_priorities", {}).get(engine, info["priorities"])
            spec = StreamSpec(allowed, priority, engine, info.get("domains", {}).get(engine),
                              info["scope"])
            specs.extend([spec] * count)
        return cls(specs, info["queue_depth"], info["record_ns"], info["wait_ns"],
                   info.get("host_record_ns", 0), info.get("host_wait_ns", 0))


@dataclass(frozen=True)
class Schedule(Record):
    base: str
    devices: Mapping
    policy: Mapping
    streams: Mapping             # (rank, stream) -> InstructionId sequence
    queues: Mapping              # thread -> ordered InstructionId sequence
    priorities: Mapping         # (rank, stream) -> actual hardware level
    schema: str = "D06.v1"

    @property
    def placement(self):
        return freeze({k: lane for lane, seq in self.streams.items() for k in seq})

    fingerprint = cached_property(digest)


@dataclass(frozen=True)
class Branch(Record):
    base: str
    domain: str
    choices: tuple = ()


@dataclass(frozen=True)
class Branches(Record):
    initial: tuple = ()          # prioritized trials, also present in the exhaustive tree
    decision: object = None
    children: tuple = ()
    schedule: object = None


def _paths(instructions, edges, estimates):
    following = defaultdict(list)
    for k, parents in edges.items():
        for p in parents:
            following[p].append(k)
    paths = {}
    for k in reversed(topology(edges)):
        t = instructions[k]
        duration = estimates.get(k, t.attrs.get("estimate_ns"))
        if duration is None or any(paths[child] is None for child in following[k]):
            paths[k] = None
        else:
            require(duration >= 0, "estimate", k, duration)
            paths[k] = duration + max((paths[child] for child in following[k]), default=0)
    return paths


def _operations(instructions):
    """Build fixed local group cursors and communication-channel submission order."""
    groups, channels = defaultdict(list), defaultdict(list)
    for k, t in instructions.items():
        if k.purpose == "submit":
            groups[k.rank, t.attrs["group"]].append((t.attrs["serial"], k))
        elif k.purpose == "send":
            m = t.attrs["message"]
            lane = m.group, m.source, m.destination, m.channel, m.kind
            channels[lane].append(((m.call, m.round, m.block), k))
    result = []
    for name, table in (("call_order", groups), ("channel_order", channels)):
        for tag, items in table.items():
            items.sort(key=lambda entry: entry[0])
            numbers = [i for i, _ in items]
            if name == "call_order":
                require(numbers == list(range(len(items))), name, tag, numbers)
            else:
                require(len(set(numbers)) == len(numbers), name, tag, numbers)
            for left, right in zip(items, items[1:]):
                result.append((left[1], right[1], name))
    return result


def _copy(edges):
    return {k: set(v) for k, v in edges.items()}


def _chain(edges, seq):
    for a, b in zip(seq, seq[1:]):
        edges[b].add(a)


def _subgraph(edges, keys):
    """Projection retaining paths through other streams without serializing them."""
    projected = {}
    for k in keys:
        todo, seen, required = list(edges[k]), set(), set()
        while todo:
            node = todo.pop()
            if node in seen:
                continue
            seen.add(node)
            if node in keys:
                required.add(node)
            else:
                todo.extend(edges[node])
        projected[k] = required
    return projected


def _permutation(deps, preference, family, tag, atomic=None):
    # A topological prefix is one decision per unfixed position.
    topology(deps, location=tag)
    remaining = _copy(deps)
    order = []
    while remaining:
        ready = [k for k, ps in remaining.items() if not ps]
        if atomic and order:
            sibling = atomic.get(order[-1])
            if sibling:
                ready = [k for k in ready if k == sibling]
        if not ready:
            raise Incompatible("atomic", tag, order)
        opts = tuple(sorted(ready, key=preference))
        k = opts[0] if len(opts) == 1 else (yield Decision(family, (tag, len(order)), opts))
        order.append(k)
        del remaining[k]
        for parents in remaining.values():
            parents.discard(k)
    return tuple(order)


class Domain:
    """One expansion's temporary constraint tables, also used by the verifier."""
    def __init__(self, base, devices, policy, estimates=None):
        self.base = base
        self.key = base.fingerprint
        self.instructions = ts = base.instructions
        self.devices = freeze(devices)
        self.policy = freeze(policy)
        self.digest = digest((self.devices, self.policy, estimates or {}))
        self.pipeline = Pipeline(base, ts, policy)
        joined = {(f.group, f.serial) for items in self.pipeline.fetches.values()
                  for f in items if f.group is not None}
        calls = {k: (t.attrs["group"], t.attrs["serial"]) for k, t in ts.items() if k.purpose == "submit"}
        joined.update(token for k, token in calls.items() if ts[k].attrs.get("runtime", {}).get("joint"))
        self.joint = {k: ("joint", *token) for k, token in calls.items() if token in joined}
        self.locks = policy.get("locks", {})
        self.counts = self.locks.get("counts", {})
        self.placement = self.locks.get("placement", {})
        self.priority = self.locks.get("priority", {})
        self.fixed_submit = policy.get("fixed_submit", False)
        self.threads = {r: policy.get("threads", {}).get(r, r) for r in base.ranks}
        self.spec = {k: t.attrs.get("schedule", {}) for k, t in ts.items()}
        self.device = {k: set(t.predecessors) for k, t in ts.items()}
        self.host = {k: set(self.spec[k].get("host_after", ())) for k in ts}
        self.calls = _operations(ts)
        self.atomic = {}
        self.units = defaultdict(list)
        self.pinned = defaultdict(set)
        self.allowed = {}
        self._constraints()
        self._streams()
        if policy.get("delay_dw"):
            estimates = {k: (estimates or {}).get(k, t.attrs.get("estimate_ns", 1)) for k,t in ts.items()}
        self.paths = _paths(ts, self.device, estimates or {})
        self.known = all(v is not None for v in self.paths.values())
        topology(self.host, location="host")

    def _constraints(self):
        ts = self.instructions
        require(set(self.devices) == set(self.base.ranks), "capabilities", "rank")
        require(set(self.counts) <= set(self.devices) and set(self.placement) <= set(ts),
                "lock", "rank_or_instruction")
        require(set(self.locks) <= {"counts", "placement", "priority", "order", "submit"},
                "lock", "unknown", tuple(self.locks))
        # Local cursors impose same-group order. A cross-group constraint
        # also governs submission, without creating a device completion wait.
        positions = {(k.rank, t.attrs["position"]): k for k, t in ts.items()
                     if k.purpose == "submit" and "position" in t.attrs}
        for (rank, pos), target in positions.items():
            for earlier in self.base.training.get("submit_after", {}).get(pos, ()):
                first = positions.get((rank, earlier))
                if first is not None:
                    self.calls.append((first, target, "call_order"))
        for a, b, reason in self.calls:
            self.host[b].add(a)
        for a, b in self.pipeline.edges:
            self.host[b].add(a)
        for kind, edges in (("order", self.device), ("submit", self.host)):
            for a, b in self.locks.get(kind, ()):
                require(a in ts and b in ts, "lock", kind, (a, b))
                if kind == "submit":
                    require(self.threads[a.rank] == self.threads[b.rank], "lock", kind, (a, b))
                else:
                    require(a.rank == b.rank, "lock", kind, (a, b))
                edges[b].add(a)
        families = defaultdict(list)
        ids = set(ts)
        for key in self.base.order:
            spec = self.spec[key]
            require(self.host[key] <= ids, "host", key, tuple(self.host[key]))
            label = spec.get("atomic", spec.get("bind", key))
            families[key.rank, label].append(key)
        owners = {}
        for label, keys in families.items():
            owners.update({k: label for k in keys})
            if any("atomic" in self.spec[k] for k in keys):
                _chain(self.device, keys)
                _chain(self.host, keys)
                self.atomic.update(zip(keys, keys[1:]))
        # A requested intra-stream order also pins the endpoints to one lane.
        # It does not make the operations indivisible.
        for a, b in self.locks.get("order", ()):
            if owners[a] != owners[b]:
                moved = families.pop(owners[b])
                families[owners[a]].extend(moved)
                for key in moved:
                    owners[key] = owners[a]
        for (rank, _), keys in families.items():
            self.units[rank].append(tuple(keys))
        for r in self.units:
            self.units[r].sort(key=sort_key)

    def _streams(self):
        for (r, lane), level in self.priority.items():
            require(r in self.devices and 0 <= lane < len(self.devices[r].streams), "lock",
                    (r, lane), level)
            require(level in self.devices[r].streams[lane].priorities, "priority", (r, lane), level)
            self.pinned[r].add(lane)
        for r, dev in self.devices.items():
            require(dev.depth > 0 and dev.streams, "capabilities", r)
            for unit in self.units[r]:
                fixed = {self.spec[k]["fixed"] for k in unit if "fixed" in self.spec[k]}
                fixed.update(self.placement[k] for k in unit if k in self.placement)
                require(len(fixed) <= 1, "stream", unit, tuple(sorted(fixed)))
                self.pinned[r].update(fixed)
                options = {}
                for lane, s in enumerate(dev.streams):
                    if fixed and lane not in fixed:
                        continue
                    levels = set(s.priorities)
                    for k in unit:
                        spec = self.spec[k]
                        if self.instructions[k].kind not in s.kinds or s.engine not in spec.get("engines", (s.engine,)):
                            levels.clear()
                        levels.intersection_update(spec.get("priorities", s.priorities))
                    if (r, lane) in self.priority:
                        levels.intersection_update((self.priority[r, lane],))
                    if levels:
                        options[lane] = tuple(sorted(levels))
                require(options, "stream", unit, tuple(fixed))
                self.allowed[unit] = options
            if r in self.counts:
                low, high = self.range(r)
                require(low <= self.counts[r] <= high, "lock", r, self.counts[r], (low, high))

    def range(self, rank):
        size = len(self.units[rank])
        return max(int(size > 0), len(self.pinned[rank])), min(size, len(self.devices[rank].streams))

    def trial_order(self, k):
        return (-self.paths[k], sort_key(k)) if self.known else sort_key(k)

    def available(self, r, unit, active):
        # Only unseen, interchangeable and unpinned labels may be collapsed.
        seen = set()
        for lane, priorities in self.allowed[unit].items():
            if lane in active:
                if set(priorities).intersection(active[lane]):
                    yield lane
            elif lane in self.pinned[r]:
                yield lane
            else:
                spec = self.devices[r].streams[lane]
                if spec not in seen:
                    seen.add(spec)
                    yield lane

    def _host_order(self, streams, priorities):
        edges = _copy(self.host)
        if self.policy.get("topological_submit"):
            for key, parents in self.device.items():
                edges[key].update(parents)
        for seq in streams.values():
            _chain(edges, seq)
        level = {k: priorities[lane] for lane, seq in streams.items() for k in seq}
        order = topology(edges, lambda k: (-level[k], sort_key(k)), "host")
        queues = defaultdict(list)
        for k in order:
            queues[self.threads[k.rank]].append(k)
        return dict(queues)

    def seed(self, split):
        placement, levels = {}, {}
        for r, units in self.units.items():
            active, classes = {}, {}
            if split:
                units = sorted(units, key=lambda u: self.trial_order(u[0]))
            # Mandatory lanes are available from the beginning.
            for i, unit in enumerate(units):
                opts = list(self.available(r, unit, active))
                target = self.counts.get(r)
                if target is not None:
                    if len(active) == target:
                        opts = [v for v in opts if v in active]
                    elif target - len(active) == len(units) - i:
                        opts = [v for v in opts if v not in active]
                kind = self.instructions[unit[0]].kind
                kind = "compute" if kind == "control" else kind
                def prefer(lane):
                    opened = lane in active or lane in self.pinned[r]
                    if split:
                        return (0 if classes.get(lane) == kind else 1 if lane not in active else 2,
                                not opened, lane)
                    return not opened, lane
                require(opts, "stream", unit)
                lane = min(opts, key=prefer)
                classes.setdefault(lane, kind)
                active.setdefault(lane, set(self.allowed[unit][lane])).intersection_update(
                    self.allowed[unit][lane])
                for k in unit:
                    placement[k] = r, lane
            require(self.pinned[r] <= set(active), "lock", r)
            # Trial ordering may start on a later unit. Normalize the first-use labels
            # in exactly the same canonical order as the complete branch tree.
            remap = {lane: lane for lane in self.pinned[r]}
            for unit in self.units[r]:
                old = placement[unit[0]][1]
                if old not in remap:
                    spec = self.devices[r].streams[old]
                    remap[old] = next(n for n, other in enumerate(self.devices[r].streams)
                                      if n not in remap.values() and other == spec)
                for k in unit:
                    placement[k] = r, remap[old]
            levels.update({(r, remap[lane]): min(values) for lane, values in active.items()})
        # Every participant must reach a joint call before any can leave it.
        groups = defaultdict(list)
        joint = defaultdict(set)
        for k in self.instructions:
            node = self.joint.get(k, k)
            groups[node].append(k)
            joint[node].update(self.joint.get(p, p) for p in self.device[k] | self.host[k])
        prefer = self.trial_order if split else sort_key
        try:
            # Drain a lease's packets before queueing another launch on its engine.
            nodes = topology(joint, lambda n: (groups[n][0] in self.joint, prefer(groups[n][0])))
            order = (k for n in nodes for k in groups[n])
        except Incompatible:
            # Cross-stream early submission may legally precede production.
            order = topology(self.device, prefer)
        streams = defaultdict(list)
        for k in order:
            streams[placement[k]].append(k)
        for seq in streams.values():
            pos = {k: i for i, k in enumerate(seq)}
            for k in seq:
                if k in self.atomic:
                    require(pos[self.atomic[k]] == pos[k]+1, "atomic", k)
        queues = self._host_order(streams, levels)
        return Schedule(self.key, self.devices, self.policy, streams, queues, levels)

    def choices(self):
        counts, assignment, levels = {}, defaultdict(set), {}
        for r in self.devices:
            low, high = self.range(r)
            opts = (self.counts.get(r),) if r in self.counts else tuple(range(low, high+1))
            require(opts, "stream", r)
            counts[r] = opts[0] if len(opts) == 1 else (yield Decision("count", r, opts))
        for r in self.devices:
            active = {}
            units = self.units[r]
            for i, unit in enumerate(units):
                choices = []
                for lane in self.available(r, unit, active):
                    used = set(active) | {lane}
                    need = max(counts[r] - len(used), len(self.pinned[r] - used))
                    if len(used | self.pinned[r]) <= counts[r] and need < len(units)-i:
                        choices.append(lane)
                require(choices, "stream", unit, tuple(active))
                lane = choices[0] if len(choices) == 1 else (yield Decision("assign", unit, tuple(choices)))
                levels_here = set(self.allowed[unit][lane])
                active.setdefault(lane, levels_here).intersection_update(levels_here)
                assignment[r, lane].update(unit)
            levels.update({(r, n): tuple(sorted(p)) for n, p in active.items()})
        streams, queues, priorities = {}, {}, {}
        device, host = _copy(self.device), _copy(self.host)
        for lane, keys in sorted(assignment.items()):
            deps = _subgraph(device, keys)
            for k, ps in _subgraph(host, keys).items():
                deps[k].update(ps)
            order = yield from _permutation(deps, self.trial_order, "order", lane, self.atomic)
            streams[lane] = order
            _chain(device, order)
            _chain(host, order)
        topology(device)
        topology(host)
        if not self.fixed_submit:
            by_thread = defaultdict(set)
            for k in self.instructions:
                by_thread[self.threads[k.rank]].add(k)
            default = {k: min(levels[lane]) for lane, seq in streams.items() for k in seq}
            for thread in sorted(by_thread, key=sort_key):
                deps = _subgraph(host, by_thread[thread])
                preference = lambda k: (-default[k], sort_key(k))
                queue = yield from _permutation(deps, preference, "submit", thread)
                queues[thread] = queue
                _chain(host, queue)
            topology(host)
        for lane, opts in sorted(levels.items()):
            priorities[lane] = opts[0] if len(opts) == 1 else (yield Decision("priority", lane, opts))
        if self.fixed_submit:
            queues = self._host_order(streams, priorities)
        return Schedule(self.key, self.devices, self.policy, streams, queues, priorities)


class SchedulePlanner:
    def __init__(self, machine=None, *, devices=None, policy=None, estimates=None):
        self.machine = machine
        self.devices = freeze(devices)
        self.policy = freeze(policy or {})
        self.estimates = freeze(estimates or {})
        self._last = None

    def domain(self, base):
        if self._last is None or self._last.base is not base:
            caps = self.devices
            if caps is None:
                caps = {r: Device.from_machine(self.machine, r) for r in base.ranks}
            policy = dict(base.training.get("schedule", {}), **self.policy)
            if policy.get("movement") == "demand":
                policy.update(distance=0, delay_dw=False)
            if base.fixed:
                policy.setdefault("fixed_submit", "movement" not in policy)
                policy.setdefault("topological_submit", True)
            self._last = Domain(base, caps, policy, self.estimates)
        return self._last

    def movement(self, base, distance=0, delay=0):
        """A bounded neighbour is a normal schedule, replayable without search."""
        mode = "fixed" if delay or distance else "demand"
        policy = dict(self.policy, movement=mode, distance=distance, delay_dw=bool(delay),
                      max_delay=delay, fetch_position="reader")
        planner = SchedulePlanner(self.machine, devices=self.devices, policy=policy, estimates=self.estimates)
        domain = planner.domain(base)
        return domain.seed(any(domain.pipeline.fetches.values()))

    def initial(self, base):
        if base.fixed:
            try:
                return self.domain(base).seed(False)
            except Incompatible as exc:
                return replace(exc.failure, work=base.work)
        # Follow only the first prefix. Search sessions own exhaustive traversal.
        step = self.expand(base)
        if not isinstance(step, Failure) and step.initial:
            return step.initial[0]
        while isinstance(step, Branches) and step.decision:
            step = self.expand(base, step.children[0])
        return step.schedule if isinstance(step, Branches) else step

    def expand(self, base, branch=None):
        """One decision. Children carry exact, serializable prefixes, no execution state."""
        try:
            domain = self.domain(base)
            seeds = []
            if branch is None or branch == {}:
                branch = Branch(domain.key, domain.digest)
                for split in (False, True):
                    try:
                        trial = domain.seed(split)
                    except Incompatible:
                        continue
                    if trial not in seeds:
                        seeds.append(trial)
            require(branch.base == domain.key, "base", "branch", branch.base, domain.key)
            require(branch.domain == domain.digest, "domain", "branch", branch.domain, domain.digest)
            choices = domain.choices()
            chosen = 0
            try:
                step = next(choices)
                for value in branch.choices:
                    require(value in step.options, "choice", step.key, value, step.options)
                    chosen += 1
                    step = choices.send(value)
            except StopIteration as end:
                require(chosen == len(branch.choices), "choice", "suffix")
                return Branches(seeds, schedule=end.value)
            children = tuple(replace(branch, choices=(*branch.choices, value)) for value in step.options)
            return Branches(seeds, step, children)
        except Incompatible as exc:
            return replace(exc.failure, work=base.work)
        except (TypeError, ValueError, IndexError, KeyError, AttributeError) as exc:
            return Failure("REJECTED", "schema", "schedule", actual=str(exc), work=base.work)
