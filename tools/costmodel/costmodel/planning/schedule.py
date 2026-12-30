"""Shared physical constraints, deterministic first dispatch and replay locks."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from functools import cached_property
from itertools import pairwise
from dataclasses import dataclass, replace
from math import ceil
from array import array
from graphlib import CycleError, TopologicalSorter
from heapq import heappush, heappop

from ..common.contracts import Incompatible, FrozenRecord, InstructionId, digest, freeze, require, uint64
from .exchange import ordered as topology, prepare_graph, ready
from .pipeline import fetches
from .columns import admit
from .projection import Items, ordinals, row_ids
from .archive import signature


STREAM_KEYS = {"threads", "locks", "movement", "distance", "fetch_position", "fetches", "readers",
               "fixed_submit", "staging_bytes", "pipeline", "delay_dw"}
KINDS = ("compute", "control", "collective", "p2p", "copy")


def _envelope(machine):
    return machine.meta.get("description", {}).get("version") == "envelope.v2"


def _device(machine, rank):
    # Generated g10 follows g9 even though the canonical string order puts it before g2.
    if _envelope(machine) and f"g{rank}" in machine.devices:
        return machine.devices[f"g{rank}"]
    return tuple(machine.devices.values())[rank]


def submitters(machine, rank):
    """Physical submitters permitted for this rank, in hardware declaration order."""
    device = _device(machine, rank)
    caps = device["capabilities"]
    uid = device["numa"]
    names = machine.hosts[uid]["threads"]
    width = caps.get("host_queues", 1)
    if "host_threads" in caps:
        names = caps["host_threads"]
    elif width > 1:
        names = names[:width]
    elif _envelope(machine) and "host_queues" not in caps and names == (0,):
        # The single-queue synthetic envelope uses rank-local logical issuers.
        return ()
    return tuple(machine.thread_ids[uid, t] for t in names)


class StreamSpec(FrozenRecord):
    kinds: tuple = KINDS
    priorities: tuple = (0,)
    engine: str = "generic"
    domain: object = None
    scope: str = "launch"


class Device(FrozenRecord):
    streams: tuple
    depth: int
    record_ns: int = 0
    wait_ns: int = 0
    host_record_ns: int = 0
    host_wait_ns: int = 0

    @classmethod
    def from_machine(cls, machine, rank):
        require(machine is not None and uint64(rank) and rank < len(machine.devices),
                "capabilities", rank, pending=True)
        device = _device(machine, rank)
        info = device["capabilities"]
        keys = ("streams", "priorities", "queue_depth", "record_ns", "wait_ns", "scope")
        require(all(info.get(k) is not None for k in keys),"capabilities",rank,required=keys,pending=True)
        require(_levels(info["priorities"]), "priority", rank)
        specs = []
        streams = info["streams"]
        for engine, count in streams.items() if isinstance(streams, Mapping) else ((k, 1) for k in streams):
            require(type(count) is int and 0 <= count <= 256 - len(specs), "capabilities", (rank, engine), count)
            kinds = KINDS if engine in ("compute", "generic") else (engine,)
            allowed = info.get("stream_kinds", {}).get(engine, kinds)
            priority = info.get("stream_priorities", {}).get(engine, info["priorities"])
            require(_levels(priority), "priority", (rank, engine))
            spec = StreamSpec(allowed, priority, engine, info.get("domains", {}).get(engine),
                              info["scope"])
            specs.extend([spec] * count)
        args = (specs, info["queue_depth"], info["record_ns"], info["wait_ns"],
                info.get("host_record_ns", 0), info.get("host_wait_ns", 0))
        width = info.get("host_queues", 1)
        if width == 1:
            return cls(*args)
        return HostDevice(*args, threads=submitters(machine, rank))


@dataclass(frozen=True)
class HostDevice(Device):
    """Multiple physical submitters. Leave the one-queue Device wire intact."""
    threads: tuple = ()


class Schedule(FrozenRecord):
    base: str
    devices: Mapping
    policy: Mapping
    streams: Mapping             # (rank, stream) -> InstructionId sequence
    queues: Mapping              # thread -> ordered InstructionId sequence
    priorities: Mapping         # (rank, stream) -> actual hardware level
    schema: str = "Schedule.v2"
    order: bytes = b""
    lanes: bytes = b""
    gates: tuple = ()

    @property
    def indices(self):
        return memoryview(self.order).cast("I")

    @property
    def ordinary(self):
        # Both graph forms can carry an order certificate. Only columns use byte queues.
        return bool(self.queues) and all(not isinstance(q, bytes) for q in self.queues.values())

    @property
    def fixed_submit(self):
        """Ordinal certificates and explicitly fixed queues prohibit host bypass."""
        return bool(self.order or self.policy.get("fixed_submit"))

    @cached_property
    def multiqueue(self):
        return any(isinstance(dev, HostDevice) for dev in self.devices.values())

    @cached_property
    def single_threads(self):
        """Recover the actual thread of each ordinary, single-issuer rank."""
        return self._issuers(None)

    def submitter_locks(self, base):
        return self._issuers(base.columns.rank) if base.packed else self.single_threads

    def _issuers(self, ranks):
        """A packed queue names instructions by ordinal, even when ranks share a thread."""
        owners = {}
        for thread, row in self.queues.items():
            require(uint64(thread) and row, "thread", "queue", thread)
            if ranks is None:
                if isinstance(row, bytes):
                    continue
                if isinstance(row, Items) and row.field == "id":
                    devices = memoryview(row.owner.column("rank"))
                    members = set(map(devices.__getitem__, row.rows))
                else:
                    members = {key.rank for key in row}
            else:
                require(isinstance(row, bytes) and len(row) % 4 == 0, "coverage", "queues", thread)
                try:
                    members = set(map(ranks.__getitem__, memoryview(row).cast("I")))
                except IndexError as exc:
                    raise Incompatible("coverage", "queues", thread) from exc
            for rank in members:
                require(rank in self.devices, "capabilities", rank)
                if not isinstance(self.devices[rank], HostDevice):
                    require(owners.setdefault(rank, thread) == thread, "thread", rank, thread)
        return freeze(owners)

    @cached_property
    def gate_parents(self):
        parents = defaultdict(list)
        for a, b in self.gates:
            require(type(a) is int and type(b) is int, "gate", "schedule", (a, b))
            parents[b].append(a)
        return freeze(parents)

    @property
    def placement(self):
        return freeze({k: lane for lane, seq in self.streams.items()
                       for k in (memoryview(seq).cast("I") if isinstance(seq, bytes) else seq)})

    @cached_property
    def fingerprint(self):
        if not self.order:
            return digest(self)
        # Interleaving independent host queues changes only the certificate.
        identity = (self.schema, self.base, self.devices, self.policy, self.priorities,
                    self.queues, self.lanes, self.gates)
        # Queues determine FIFO order only when a rank has a single issuer.
        return signature((*identity, self.streams) if self.multiqueue else identity, ordinary=self.ordinary)


def _threads(value):
    return value if isinstance(value, (tuple, list)) else (value,)


def _valid(threads):
    return threads and all(map(uint64, threads)) and len(set(threads)) == len(threads)


def _stream_tags(table):
    return isinstance(table, Mapping) and all(
        type(key) is tuple and len(key) == 2 and all(type(n) is int for n in key)
        for key in table)


def _levels(levels):
    return isinstance(levels, tuple) and levels and all(type(p) is int and -2**63 <= p < 2**63 for p in levels)


def _edges(name, edges):
    require(isinstance(edges, (tuple, list)), "lock", name)
    for pair in edges:
        require(isinstance(pair, (tuple, list)) and len(pair) == 2 and
                all(type(k) in (int, InstructionId) for k in pair), "lock", name, pair)
        yield tuple(pair)


def canonical_policy(policy):
    """An issuer set has no preference order. Leave invalid entries for validation."""
    if not isinstance(policy.get("threads"), Mapping):
        return policy
    choices = {}
    for rank, value in policy["threads"].items():
        ids = _threads(value)
        if _valid(ids):
            value = ids[0] if len(ids) == 1 else tuple(sorted(ids))
        choices[rank] = value
    return dict(policy, threads=choices)


def constrain(required, extra, name="schedule", *, machine=None):
    """Extend a policy without replacing any declared decision."""
    # Equal non-integer keys would lose their type on merge or deduplication.
    if name in ("order", "submit"):
        return tuple(dict.fromkeys((*_edges(name, required), *_edges(name, extra))))
    if isinstance(required, Mapping) and isinstance(extra, Mapping):
        if name == "priority":
            require(_stream_tags(extra), "priority", "lock")
        if name in ("counts", "placement", "queues"):
            require(all(type(k) in (int, InstructionId) for k in extra), "lock", name)
        result = dict(required)
        for key, value in extra.items():
            if key not in required:
                result[key] = value
            elif name == "threads":
                left, right = _threads(required[key]), _threads(value)
                require(type(key) is int and _valid(left) and _valid(right), "thread", key, value)
                if machine is not None:
                    require(0 <= key < len(machine.devices), "thread", key)
                    available = submitters(machine, key)
                    require(not available or set(left).union(right) <= set(available), "thread", key, value, available)
                shared = sorted(set(left).intersection(right))
                require(shared, "thread", key, value, required[key])
                result[key] = shared[0] if len(shared) == 1 else tuple(shared)
            else:
                result[key] = constrain(required[key], value, key, machine=machine)
        return result
    require(type(required) is type(extra) and required == extra, "lock", name, extra, required)
    return required


def cross_stream(c,i,lanes,gates):
    return (p for p in dict.fromkeys((*c.deps(i),*gates.get(i,())))
            if c.rank[p]!=c.rank[i] or lanes[p]!=lanes[i])


def _units(families):
    """Collapse transitive same-stream locks without copying each prefix of a chain."""
    parent = {}

    def root(i):
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for items in families:
        head = root(items[0])
        for i in items[1:]:
            parent[root(i)] = head
    units = defaultdict(list)
    for i in sorted(parent):
        units[root(i)].append(i)
    return [tuple(items) for items in units.values()]


class DispatchGraph:
    """TopologicalSorter protocol over the existing reverse CSR."""
    def __init__(self, columns):
        self.columns = columns
        offsets = columns.offset
        self.pending = array("I", (offsets[i+1]-offsets[i] for i in columns.keys))
        self.ready = array("I", (i for i in columns.keys if not self.pending[i]))
        self.remaining = len(self.pending)

    def is_active(self):
        return self.remaining > 0

    def get_ready(self):
        ready, self.ready = self.ready, []
        return ready

    def done(self, item):
        self.remaining -= 1
        c = self.columns
        for i in c.target[c.out_offset[item]:c.out_offset[item+1]]:
            self.pending[i] -= 1
            if not self.pending[i]:
                self.ready.append(i)


class Domain:
    """One expansion's temporary constraint tables, also used by the verifier."""
    def __init__(self, base, devices, policy, estimates=None, *, machine=None, locked=None):
        self.base = base
        self.key = base.fingerprint
        self.devices = freeze(devices)
        combined = constrain(base.training.get("schedule", {}), freeze(policy), machine=machine)
        self.policy = policy = freeze(canonical_policy(combined))
        require(set(policy) <= STREAM_KEYS, "unknown", "streams")
        require(type(policy.get("fixed_submit", False)) is bool, "fixed_submit", "schedule")
        staging = policy.get("staging_bytes")
        require(staging is None or uint64(staging), "staging_bytes", "schedule", staging)

        self.columns = c = base.columns
        self.ids = range(len(c.rank))
        self.index = c.index
        self.estimates = estimates or {}
        threads = policy.get("threads", {})
        require(isinstance(threads, Mapping) and all(type(r) is int and r in devices for r in threads),
                "thread", "rank", threads)
        require(all(map(uint64, devices)) and devices.keys() == base.ranks.keys(), "capabilities", "rank")
        locks = policy.get("locks", {})
        require(isinstance(locks, Mapping) and
                locks.keys() <= {"counts", "placement", "priority", "order", "submit", "queues"}, "lock", "unknown")
        for name in ("counts", "placement", "queues"):
            require(isinstance(locks.get(name, {}), Mapping), "thread" if name == "queues" else "lock", name)
        pins = locks.get("queues", {})
        self.issuers = {}
        chosen = dict(locked or {})
        for key, thread in pins.items():
            i = self.ordinal(key)
            require(uint64(thread) and self.issuers.setdefault(i, thread) == thread,
                    "thread", key, thread)
            rank = c.rank[i]
            if not isinstance(devices[rank], HostDevice):
                require(chosen.setdefault(rank, thread) == thread, "thread", key, thread)
        self.multiqueue = any(isinstance(dev, HostDevice) for dev in devices.values())
        self.queues = {}
        for r, dev in devices.items():
            if isinstance(dev, HostDevice):
                physical = dev.threads
                require(_valid(physical), "capabilities", r, physical)
            else:
                physical = submitters(machine, r) if machine is not None else ()
            options = _threads(threads.get(r, physical or r))
            require(_valid(options) and (not physical or set(options) <= set(physical)), "thread", r, options, physical)
            if not isinstance(dev, HostDevice):
                default = r if r in options else options[r % len(options)]
                thread = chosen.get(r, default)
                require(thread in options or not physical and r not in threads, "thread", r, thread, options)
                options = (thread,)
            self.queues[r] = options
        for i, thread in self.issuers.items():
            require(thread in self.queues[c.rank[i]], "thread", i, thread)
        self.threads = {r: options[0] for r, options in self.queues.items()}
        self.performance = None
        require("delay_dw" not in policy and all(p.get("pipeline", "free") == "free" for p in (base.training, policy)),
                "legacy_schedule", "schedule", required="remove named policy or supply locks.order/submit")
        self.counts = locks.get("counts", {})
        self.priority = locks.get("priority", {})
        require(_stream_tags(self.priority), "priority", "lock")
        self.pinned = defaultdict(set)
        self.placement = {}
        for key, lane in locks.get("placement", {}).items():
            require(type(lane) is int and self.placement.setdefault(self.ordinal(key), lane) == lane, "lock", key, lane)
        for rank, dev in devices.items():
            costs = dev.record_ns, dev.wait_ns, dev.host_record_ns, dev.host_wait_ns
            require(uint64(dev.depth) and dev.depth and all(map(uint64, costs))
                    and 0 < len(dev.streams) <= 256, "capabilities", rank)
            require(all(_levels(s.priorities) for s in dev.streams), "priority", rank)
        for r, count in self.counts.items():
            require(type(r) is int and type(count) is int and r in devices and 0 <= count <= len(devices[r].streams),
                    "lock", r, count)
        for (r, lane), level in self.priority.items():
            require(r in devices and 0 <= lane < len(devices[r].streams),
                    "lock", (r, lane), level)
            require(type(level) is int and level in devices[r].streams[lane].priorities, "priority", (r, lane), level)
            self.pinned[r].add(lane)

        self.optional = set(c.optional)
        self.extra = defaultdict(list)
        self.submit = defaultdict(list)
        self.waits = {}
        self.group = {}
        self.by_id = {}
        self.atomic = {}
        self.calls = []
        self._stream_choices = {}
        self.allowed = {}
        self.spec = {}
        self.leases = {}
        self.eager_copies = set()
        self.reductions = set()
        self.prefetch = {}
        self.engines = {r: {s.engine for s in device.streams} for r, device in devices.items()}
        self.gradient_ranks = {r for r, device in devices.items()
                               if any(s.engine == "gradient" for s in device.streams)}
        families = defaultdict(list)
        groups = defaultdict(list)
        for i, group in enumerate(c.group):
            if group >= 0:
                groups[group].append(i)
        if self.index:
            self._metadata(families, groups)
        for name in ("order", "submit"):
            for a, b in _edges(name, locks.get(name, ())):
                i, j = self.ordinal(a), self.ordinal(b)
                r, t = c.rank[i], c.rank[j]
                if name == "order":
                    require(r == t, "lock", name, (a, b))
                    families[name, i, j].extend((i, j))
                    self.extra[j].append(i)
                else:
                    require(self.multiqueue or self.threads[r] == self.threads[t], "lock", name, (a, b))
                    self.submit[j].append(i)
                    # Stream-only locks allow host bypass. Preserve every explicit
                    # submission edge in the executable as well as the certificate.
                    if self.index:
                        self.host[c.keys[j]].add(c.keys[i])
                self.calls.append((c.keys[i], c.keys[j], "lock"))
        for members in groups.values():
            require(self.group.keys().isdisjoint(members), "atomic", members[0])
            self.group.update(dict.fromkeys(members, tuple(members)))
        units = _units(families.values())
        for family in units:
            self.by_id.update(dict.fromkeys(family, family))
        units.extend((i,) for i in self.placement.keys() - self.by_id.keys())
        for unit in sorted(units):
            self._restrict(unit)

    def ordinal(self, key):
        i = self.index.get(key, key)
        require(type(i) is int and i in self.ids, "lock", "instruction", key)
        return i

    def _metadata(self, families, groups):
        # The host table already owns one key per instruction. Share that
        # set of instances across this pass, including all predecessor reads.
        keys = self.keys = tuple(self.index)
        self.fetches = {}
        for r, ir in self.base.ranks.items():
            rows = ir.instructions.rows if isinstance(ir.instructions, Items) else tuple(
                self.index[t.id] for t in ir.instructions)
            self.fetches[r] = fetches(self, rows)
        joined = {(f.group, f.serial) for items in self.fetches.values() for f in items if f.group is not None}
        for items in self.fetches.values():
            for f in items:
                self.optional.update((self.index[s.instruction], self.index[f.command]) for s in f.demand)
        self.host,self.joint,positions = {},{},{}
        channels = defaultdict(dict)
        for i,k in enumerate(keys):
            a = self.columns.handle.policy(i)
            runtime = a.get("runtime", {})
            if runtime.get("eager_copy"):
                self.eager_copies.add(i)
            if runtime.get("gradient_stream") and k.rank in self.gradient_ranks:
                self.reductions.add(i)
            if (queue := runtime.get("prefetch_stream")) in self.engines[k.rank]:
                self.prefetch[i] = queue
            if "lease_until" in runtime:
                resource = runtime["discrete"]
                token = k.rank, resource.get("engines", resource.get("transport", "compute"))
                self.leases[i] = token, self.index[runtime["lease_until"]]
            spec = self.spec[k] = a.get("schedule", {})
            if "priorities" in spec:
                require(_levels(spec["priorities"]), "priority", k)
            self.host[k] = set(spec.get("host_after", ()))
            require(all(p in self.index for p in self.host[k]), "host", k)
            if signals := spec.get("wait_device"):
                for signal in signals:
                    producer = self.index.get(signal.instruction)
                    require(producer is not None and signal in self.columns.handle.field(producer, "provides"),
                            "host_wait", k, (signal, k))
                self.waits[i] = tuple(self.index[s.instruction] for s in signals)
                self.submit[i].extend(self.waits[i])
            require("unit" not in spec, "legacy_schedule", k, required="atomic or explicit locks")
            if "fixed" in spec:
                self.pinned[k.rank].add(spec["fixed"])
            if "atomic" in spec:
                group = groups[k.rank, spec["atomic"]]
                if group:
                    previous = keys[group[-1]]
                    self.atomic[previous] = k
                    self.host[k].add(previous)
                group.append(i)
            if any(key in spec for key in ("bind", "atomic", "priorities", "engines")):
                label = spec.get("atomic", spec.get("bind", k))
                families[k.rank, label].append(i)
            if runtime.get("joint") and k.purpose != "submit":
                self.joint[k] = a["group"], a["serial"]
                continue
            if k.purpose == "submit":
                token = a["group"], a["serial"]
                channel, cursor = ("call_order", k.rank, token[0]), token[1]
                if "position" in a:
                    positions[k.rank, a["position"]] = k
                if token in joined or runtime.get("joint"):
                    self.joint[k] = token
                    if self.columns.group[i] < 0:
                        groups[token].append(i)
            elif k.purpose == "send":
                m = a["message"]
                channel = "channel_order", m.group, m.source, m.destination, m.channel, m.kind
                cursor = m.call, m.round, m.block
            else:
                continue
            require(cursor not in channels[channel], channel[0], channel, cursor)
            channels[channel][cursor] = k
        for channel, items in channels.items():
            if channel[0] == "call_order":
                require(set(items) == set(range(len(items))), channel[0], channel)
            sequence = map(items.__getitem__, sorted(items))
            self.calls.extend((a, b, channel[0]) for a, b in pairwise(sequence))
        for (rank, pos), target in positions.items():
            for earlier in self.base.training.get("submit_after", {}).get(pos, ()):
                first = positions.get((rank, earlier))
                if first is not None:
                    self.calls.append((first, target, "call_order"))
        for a, b, reason in self.calls:
            self.host[b].add(a)
        for key,parents in self.host.items():
            if parents:
                self.submit[self.index[key]].extend(sorted(map(self.index.__getitem__,parents)))

    @cached_property
    def split(self):
        """Use one topological proposal when submission and execution can agree."""
        if self.waits:
            return True
        if not self.submit:
            return False
        # Avoid contracting or duplicating the common forward-only DAG.
        if not self.group and all(p < i for edges in (self.submit, self.extra)
                                  for i, row in edges.items() for p in row):
            return False
        graph = TopologicalSorter()
        leader = {i: g[0] for i, g in self.group.items()}
        for i in self.ids:
            head = leader.get(i, i)
            for p in (*self.columns.deps(i), *self.host_parents(i)):
                parent = leader.get(p, p)
                if head != parent:
                    graph.add(head, parent)
                elif i in self.group and self.group[i].index(p) > self.group[i].index(i):
                    return True
        try:
            graph.prepare()
        except CycleError:
            return True
        return False

    def parents(self, i):
        if i in self.submit and not self.split:
            return (*self.columns.deps(i), *self.host_parents(i))
        return self.device_parents(i)

    def device_parents(self, i):
        deps = self.columns.deps(i)
        return (*deps, *self.extra[i]) if i in self.extra else deps

    def host_parents(self, i):
        return (*self.submit.get(i, ()), *self.extra.get(i, ()))

    def duration(self, i):
        c = self.columns
        return self.estimates.get(c.keys[i], c.duration[i]) if self.estimates else c.duration[i]

    def _legal(self, rank, kind, mask):
        key = rank, kind, mask
        if key in self._stream_choices:
            return self._stream_choices[key]
        choices = {n: (self.priority[rank, n],) if (rank, n) in self.priority else stream.priorities
                   for n, stream in enumerate(self.devices[rank].streams)
                   if (not mask or mask & (1 << n)) and kind in stream.kinds}
        require(choices, "stream", key)
        self._stream_choices[key] = choices
        return choices

    def choices(self, i):
        if i in self.allowed:
            return self.allowed[i]
        c = self.columns
        kind = "gradient" if i in self.reductions else self.prefetch.get(i, c.kind[i])
        return self._legal(c.rank[i], kind, c.allowed[i])

    def _restrict(self, unit):
        c = self.columns
        r = c.rank[unit[0]]
        fixed = {self.placement[i] for i in unit if i in self.placement}
        require(len(fixed) <= 1, "stream", unit, tuple(fixed))
        choices = {}
        for n, stream in enumerate(self.devices[r].streams):
            if fixed and n not in fixed:
                continue
            levels = set(stream.priorities)
            for i in unit:
                spec = self.spec.get(c.keys[i], {})
                if stream.engine not in spec.get("engines", (stream.engine,)):
                    levels.clear()
                levels.intersection_update(self.choices(i).get(n, ()), spec.get("priorities", levels))
            if levels:
                choices[n] = tuple(sorted(levels))
        require(choices, "stream", unit, tuple(fixed))
        self.allowed.update(dict.fromkeys(unit, choices))

    def issue_time(self, i):
        if not self.index:
            return self.base.packed.hardware["device"]["host_issue_ns"]
        key = self.columns.keys[i]
        issue = self.spec[key].get("submit_ns", 0)
        if issue or not self.performance:
            return issue
        total = 0
        for stage in self.columns.handle.field(i, "stages"):
            if "totals" not in stage and not stage.get("packet"):
                profile = self.performance.lookup(stage)
                if not profile.failure:
                    total += ceil(profile.fixed[0])
        return total

    def _assign(self, order, lanes, gates):
        """Prefer the earliest issuer, then its ID. Include record/wait overhead."""
        cost = Counter()
        if any(d.host_record_ns or d.host_wait_ns for d in self.devices.values()):
            extra = defaultdict(list)
            for p, i in gates:
                extra[i].append(p)
            recorded = set()
            for i in order:
                for p in cross_stream(self.columns, i, lanes, extra):
                    cost[i] += self.devices[self.columns.rank[i]].host_wait_ns
                    recorded.add(p)
            for i in recorded:
                cost[i] += self.devices[self.columns.rank[i]].host_record_ns
        available = Counter()
        assignment = {}
        for i in order:
            rank = self.columns.rank[i]
            options = self.queues[rank]
            thread = self.issuers.get(i)
            if thread is None:
                thread = min(options, key=lambda q: (available[q], q))
            assignment[i] = thread
            available[thread] += self.issue_time(i) + cost[i]
        return assignment

    def owners(self, schedule):
        """Read the full host certificate independently of its generation heuristic."""
        owners = {}
        for thread, row in schedule.queues.items():
            require(uint64(thread) and row, "thread", "queue", thread)
            for i in row_ids(self.columns, row):
                require(i in self.ids and i not in owners, "coverage", "queues", i)
                require(thread in self.queues[self.columns.rank[i]] and self.issuers.get(i, thread) == thread,
                        "thread", i, thread)
                owners[i] = thread
        require(len(owners) == len(self.ids), "coverage", "queues")
        return owners

    def project(self, order, lanes, owners=None, gates=()):
        """Project one certificate onto both submitters and device FIFOs."""
        admit("schedule.project", 12 * len(self.ids), ordinary=self.base.packed is None)
        if owners is None and self.multiqueue:
            owners = self._assign(order, lanes, gates)
        queues, streams = defaultdict(lambda: array("I")), defaultdict(lambda: array("I"))
        for i in order:
            rank = self.columns.rank[i]
            queues[owners[i] if owners is not None else self.threads[rank]].append(i)
            streams[rank, lanes[i]].append(i)
        return queues, streams

    def make(self, order, lanes, gates=(), *, projection=None, owners=None, priorities=None):
        gates = tuple(sorted(gates))
        queues, streams = projection or self.project(order, lanes, owners, gates)
        if priorities is None:
            # Only a new proposal chooses the minimum. A certificate supplies its own levels.
            priorities = {}
            for tag, seq in streams.items():
                levels = set(self.devices[tag[0]].streams[tag[1]].priorities)
                for i in seq:
                    levels.intersection_update(self.choices(i)[tag[1]])
                priorities[tag] = min(levels, default=None)
        if self.index:
            queues = {k: Items(self.columns.handle, ordinals(row)) for k, row in queues.items()}
            streams = {k: Items(self.columns.handle, ordinals(row)) for k, row in streams.items()}
        else:
            streams = {k: seq.tobytes() for k, seq in streams.items()} if self.multiqueue else {}
            queues = {k: seq.tobytes() for k, seq in queues.items()}
        return Schedule(self.key, self.devices, self.policy, streams, queues, priorities,
                        order=array("I", order).tobytes(), lanes=bytes(lanes), gates=gates)

    def check_lanes(self, lanes, schedule):
        priorities = schedule.priorities
        require(_stream_tags(schedule.streams), "stream", "streams")
        require(_stream_tags(priorities) and all(type(p) is int for p in priorities.values()),
                "priority", "streams")
        occupied = defaultdict(set)
        for i, lane in enumerate(lanes):
            rank = self.columns.rank[i]
            occupied[rank].add(lane)
            choices = self.choices(i)
            require(lane in choices, "stream", i, lane)
            priority = priorities.get((rank, lane))
            require(priority in choices[lane], "priority", i, priority, choices[lane])
        require(len(priorities) == sum(map(len, occupied.values())), "priority", "coverage")
        for rank in self.devices:
            used = occupied[rank]
            require(self.counts.get(rank, len(used)) == len(used) and used.issuperset(self.pinned.get(rank, ())), "lock", rank,
                    tuple(sorted(used)), self.counts.get(rank))
        for i, unit in self.by_id.items():
            require(lanes[i] == lanes[unit[0]], "stream", unit)

    def check(self, schedule):
        """Check the host certificate. Stream FIFO and waits form a separate DAG."""
        ids, order, lanes = self.ids, schedule.indices, schedule.lanes
        require(len(ids) == len(order) == len(lanes), "coverage", "dispatch")
        permitted = self.optional | set(self.release_gates(order)) if self.leases else self.optional
        require(all((a, b) in permitted for b, row in schedule.gate_parents.items() for a in row),
                "gate", "schedule", schedule.gates)
        done = bytearray(len(ids))
        for n, i in enumerate(order):
            require(i in ids and not done[i], "coverage", i)
            for p in self.host_parents(i):
                require(done[p], "cycle", i, p)
            if i in self.group:
                group = self.group[i]
                if self.columns.rank[group[0]] == self.columns.rank[group[-1]]:
                    require(done[group[0]] or tuple(order[n:n + len(group)]) == group, "joint_order", i)
            done[i] = 1
        self.check_lanes(lanes, schedule)
        owners = self.owners(schedule) if self.multiqueue else None
        projection = self.project(order, lanes, owners)
        expected = self.make(order, lanes, schedule.gates, projection=projection, priorities=schedule.priorities)
        require(expected == schedule, "lock", "dispatch")
        return (schedule.queues, schedule.streams) if self.index else projection

    def release_gates(self, order):
        """Avoid queueing another acquisition ahead of the current owner's release."""
        active = {}
        for i in order:
            if i in self.leases:
                token, end = self.leases[i]
                if token in active:
                    yield active[token], i
                active[token] = end

    def _submissions(self, order, lanes):
        """Stable projection onto host edges, avoiding inverted FIFO chains."""
        positions = {i: n for n, i in enumerate(order)}
        if all(positions[p] < positions[i] for i, row in self.submit.items() for p in row):
            return order
        # A peer submitted before its own input can fill the last available
        # slot while the other ranks wait for that input at a joint launch.
        if self.index and self.joint:
            rank = self.columns.rank
            local = {i: [*self.host_parents(i), *(p for p in self.parents(i) if rank[p]==rank[i])]
                     for i in order}
            try:
                return topology(local, positions.get, "submit")
            except Incompatible:
                pass  # Explicit reverse submissions may require separate streams.
        host = topology({i: self.host_parents(i) for i in order}, positions.get, "submit")
        tails = {}
        for i in host:
            rank = self.columns.rank[i]
            lane = lanes[i]
            if tails.get((rank, lane), -1) > positions[i] and i not in self.by_id:
                for other in self.choices(i):
                    if tails.get((rank, other), -1) < positions[i]:
                        lanes[i] = lane = other
                        break
            tails[rank, lane] = positions[i]
        # A separate reverse submission must not invert unrelated, required
        # device edges on the same FIFO. Respect them in the host projection.
        deps = {i: list(self.host_parents(i)) for i in order}
        for i in order:
            for p in self.parents(i):
                if self.columns.rank[p] == self.columns.rank[i] and lanes[p] == lanes[i]:
                    deps[i].append(p)
        try:
            return topology(deps, positions.get, "submit")
        except Incompatible:
            # Retain the rejected proposal for the normal binding/repair path.
            return host

    def _limits(self):
        c = self.columns
        capacity = getattr(self, "capacity", {})
        total = Counter()
        if capacity:
            for rank, amount in zip(c.peer, c.slots):
                total[rank] += amount
        return {r: size - self.reserve for r, size in capacity.items() if total[r] > size - self.reserve}

    def _dispatch(self, graph, preference, limits, pressure, *, reuse=None):
        """Preserve critical order until the live set threatens the next allocation."""
        if not limits:
            yield from ready(graph, preference)
            return

        # A launch can reserve buffers on a different device. Keep allocation
        # ownership separate from the issuing rank, including at joint launches.
        rank_for = self.columns.peer
        live, resident = Counter(), Counter()
        charges, releases = defaultdict(list), defaultdict(list)
        incoming, footprint, largest = Counter(), Counter(), Counter()
        remaining = {}
        initial = set(self.base.storage.initial)
        for obj in self.base.storage.objects.values():
            rank = obj.id.device
            if rank not in limits or obj.id.domain != "device" or not obj.size:
                continue
            if obj.id in initial:
                live[rank] += obj.size
            else:
                start = self.ordinal(obj.acquire)
                charges[start].append(obj)
                if obj.persistent:
                    resident[rank] += obj.size
                else:
                    incoming[rank, start] += obj.size
            if not obj.persistent:
                remaining[obj.id] = len(obj.release) or 1
                for key in obj.release or (obj.acquire,):
                    i = self.ordinal(key)
                    releases[i].append(obj)
                    footprint[rank, i] += obj.size
                    largest[rank] = max(largest[rank], footprint[rank, i])
        charged, retired = live.copy(), defaultdict(list)
        pending, relief = [], defaultdict(list)
        done = set()
        while graph.is_active():
            for item in graph.get_ready():
                row = preference(item), item
                heappush(pending, row)
                r = rank_for[item]
                if reuse is None and r in limits:
                    heappush(relief[r], (incoming[r, item] - footprint[r, item], *row))
            while pending[0][-1] in done:
                heappop(pending)
            current = pending[0][-1]
            rank = rank_for[current]
            demand = live[rank] + resident[rank] + incoming[rank, current] + largest[rank]
            if reuse is None and rank in limits and demand > limits[rank]:
                queue = relief[rank]
                while queue[0][-1] in done:
                    heappop(queue)
                current = queue[0][-1]
            yield current
            members = self.group.get(current, (current,))
            for i in members:
                for obj in charges.get(i, ()):
                    r = obj.id.device
                    live[r] += obj.size
                    if obj.persistent:
                        resident[r] -= obj.size
                    if live[r] > limits[r]:
                        pressure.add(r)
                    if reuse is not None:
                        charged[r] += obj.size
                        if charged[r] > limits[r]:
                            # Prefer a FIFO that reaches this allocation after
                            # prior readers. This is a hint, never a new edge.
                            reuse[i].extend(retired.pop(r, ()))
                            charged[r] = live[r]
            for i in members:
                for obj in releases.get(i, ()):
                    remaining[obj.id] -= 1
                    if not remaining[obj.id]:
                        r = obj.id.device
                        live[r] -= obj.size
                        if reuse is not None:
                            retired[r].extend(map(self.ordinal, obj.release))
            done.add(current)
            graph.done(current)

    def _graph(self, leader):
        if hasattr(self.columns, "target") and not (leader or self.extra or self.submit):
            return DispatchGraph(self.columns)
        admit("initial.topology", 384 * len(self.ids), ordinary=self.base.packed is None)
        graph = TopologicalSorter()
        for i in self.ids:
            head = leader.get(i, i)
            graph.add(head, *(leader.get(p, p) for p in self.parents(i) if head != leader.get(p, p)))
        prepare_graph(graph, "dispatch")
        return graph

    def _compact(self, order, leader, limits, pressure, reuse):
        """Close large live ranges first by promoting readers and their ancestors."""
        position = array("I", [0]) * len(order)
        for n, i in enumerate(order):
            position[i] = n
        priority = {}
        for obj in self.base.storage.objects.values():
            if obj.id.domain != "device" or obj.id.device not in pressure or obj.persistent or not obj.size:
                continue
            key = -obj.size, position[self.ordinal(obj.acquire)]
            for reader in obj.release:
                i = self.ordinal(reader)
                head = leader.get(i, i)
                priority[head] = min(key, priority.get(head, key))
        for i in reversed(order):
            key = priority.get(leader.get(i, i))
            if key is not None:
                for p in self.parents(i):
                    parent = leader.get(p, p)
                    priority[parent] = min(key, priority.get(parent, key))

        def prefer(i):
            return priority.get(i, (0, 0)), position[i]

        # Keep the default order unless every projected device budget fits.
        exceeded = set()
        heads = array("I")
        graph = self._graph(leader)
        for head in self._dispatch(graph, prefer, limits, exceeded, reuse=reuse):
            if exceeded:
                return None
            heads.append(head)
        return None if exceeded else heads

    def _defer_reduction_tails(self, heads):
        """Issue the exchange eagerly and consume the result at the next use.

        Submitting all the receive-side kernels immediately can exhaust a
        bounded launch queue while the collective is waiting for other ranks.
        The next bucket reuses this stream, so it is also a consumer. Move
        whole scheduling units only, respecting device and host edges.
        """
        order = list(heads)
        deadlines = {}
        for i in self.reductions:
            if i in self.group or self.columns.kind[i] == "collective":
                continue
            if any(p in self.reductions for p in self.parents(i)):
                deadlines[i] = len(order)
        for position in reversed(range(len(order))):
            head = order[position]
            deadline = deadlines.get(head, position)
            for i in self.group.get(head, (head,)):
                for parent in self.parents(i):
                    if parent in deadlines:
                        deadlines[parent] = min(deadlines[parent], deadline)
        # Stable insertion immediately before each consumer also preserves
        # FIFO for tails with a common deadline.
        pending = defaultdict(list)
        for head in order:
            if head in deadlines:
                pending[deadlines[head]].append(head)
        for position, head in enumerate(order):
            yield from pending.get(position, ())
            if head not in deadlines:
                yield head
        yield from pending.get(len(order), ())

    def _place(self, heads, chosen, relax, *, reuse=None):
        c = self.columns
        ends = array("Q", [0]) * len(self.ids)
        available, active, assigned = defaultdict(int), defaultdict(set), {}
        levels = {}
        occupancy = self.counts.keys() | {rank for rank, _ in self.priority}
        pending = Counter()
        if occupancy:
            # A fixed tail can't fill a missing priority lane. Count each
            # flexible same-stream family once and reserve fixed lanes now.
            for i, rank in enumerate(c.rank):
                if rank not in occupancy or self.by_id.get(i, (i,))[0] != i:
                    continue
                if len(options := self.choices(i)) == 1:
                    active[rank].update(options)
                else:
                    pending[rank] += 1
        order = array("I")

        for head in heads:
            for i in self.group.get(head, (head,)):
                rank, parents = c.rank[i], tuple(self.parents(i))
                earliest = max((ends[p] for p in parents), default=0)
                release = max((ends[p] for p in reuse.get(i, ())), default=0) if reuse else 0
                def prefer(lane):
                    sync = sum(c.rank[p] != rank or chosen[p] != lane for p in parents)
                    start = max(earliest, available[rank, lane])
                    return max(0, release - start), start, sync, lane
                options = choices = self.choices(i)
                if levels:
                    options = [v for v in choices if (rank, v) not in levels
                               or not levels[rank, v].isdisjoint(choices[v])]
                unit = self.by_id.get(i)
                if unit and unit[0] in assigned:
                    options = (assigned[unit[0]],)
                elif rank in occupancy:
                    used = active[rank]
                    if len(choices) > 1:
                        pending[rank] -= 1

                    def fits(lane):
                        occupied = used | {lane}
                        required = len(occupied | self.pinned[rank])
                        target = self.counts.get(rank, required)
                        return required <= target <= len(occupied) + pending[rank]

                    options = [lane for lane in options if fits(lane)]
                if not options:
                    require(relax, "lock", "initial", i)
                    options = choices
                _, start, _, lane = min(map(prefer, options))
                if unit:
                    assigned[unit[0]] = lane
                if i in self.allowed and len(choices[lane]) < len(self.devices[rank].streams[lane].priorities):
                    levels.setdefault((rank, lane), set(choices[lane])).intersection_update(choices[lane])
                active[rank].add(lane)
                available[rank, lane] = ends[i] = start + self.duration(i)
                order.append(i)
                chosen[i] = lane
        return order, ends

    def initial(self, gates=(), *, relax=False):
        admit("initial", 32 * len(self.ids), ordinary=self.base.packed is None)
        c = self.columns
        leader = {i: g[0] for i, g in self.group.items()}
        length = array("Q", [0]) * len(self.ids)
        topo = self.ids
        if any(p >= i for edges in (self.extra, self.submit) for i, row in edges.items() for p in row):
            topo = topology({i: self.parents(i) for i in self.ids})
        for i in reversed(topo):
            length[i] += self.duration(i)
            for p in self.parents(i):
                length[p] = max(length[p], length[i])
        chosen = bytearray(len(self.ids))

        call_order = c.node if self.index else getattr(c, "call_order", self.ids)

        def prefer_head(i):
            rank = c.rank[i]
            sync = min(sum(c.rank[p] != rank or chosen[p] != lane for p in self.parents(i))
                       for lane in self.choices(i))
            critical = max(length[j] for j in self.group.get(i, (i,)))
            # An async checkpoint copy is enqueued as its input becomes
            # available. Its completion still competes for DMA and bandwidth.
            eager = i in self.eager_copies or i in self.reductions
            return not eager, -critical, -c.released[i], sync, rank, call_order[i]

        limits, pressure = self._limits(), set()
        heads = self._dispatch(self._graph(leader), prefer_head, limits, pressure)
        if self.reductions and not self.split:
            heads = self._defer_reduction_tails(heads)
        order, ends = self._place(heads, chosen, relax)
        # The lifetime sweep requires a common device and host order. A
        # separate host projection can fill the queue before its producer.
        if pressure and not self.split and (not self.leases or gates):
            reuse = defaultdict(list)
            compact = self._compact(order, leader, limits, pressure, reuse)
            if compact is not None:
                lanes = chosen.copy()
                try:
                    alternative, times = self._place(compact, lanes, False, reuse=reuse)
                    schedule = self.make(alternative, lanes, gates)
                    self.check(schedule)
                except Incompatible:
                    # A different order may exhaust eligible streams early.
                    # Keep the complete first placement for binding or repair.
                    pass
                else:
                    self.ends = times
                    return schedule
        if self.split:
            order = self._submissions(order, chosen)
        if self.leases and not gates and (waits := tuple(self.release_gates(order))):
            for a, b in waits:
                self.extra[b].append(a)
            try:
                return self.initial(waits, relax=relax)
            finally:
                for a, b in reversed(waits):
                    self.extra[b].pop()
        self.ends = ends
        return self.make(order, chosen, gates)


class SchedulePlanner:
    def __init__(self, machine=None, *, devices=None, policy=None, estimates=None, reserve=0, performance=None):
        self.reserve = reserve
        self.performance = performance
        self.machine = machine
        self.devices = devices
        self.policy = policy or {}
        self.estimates = estimates
        self._last = None

    def domain(self, base):
        if self._last is None or self._last.base is not base:
            caps = self.devices or {r: Device.from_machine(self.machine, r) for r in base.ranks}
            self._last = Domain(base, caps, self.policy, self.estimates, machine=self.machine)
            self._last.reserve = self.reserve
            self._last.performance = self.performance
            if self.machine is not None:
                self._last.capacity = {r: d["memory"] for r,d in enumerate(self.machine.devices.values())
                                       if d.get("memory")}
        return self._last

    def initial(self, base):
        try:
            return self.domain(base).initial()
        except Incompatible as exc:
            return replace(exc.failure, work=base.work)
