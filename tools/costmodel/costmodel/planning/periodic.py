"""CP scheduling over shared instructions, without copying the graph or the services.

A separate scheduling column is required for each context lane. Durations,
released bytes and joint readiness change the priority even when all call
names and shapes coincide. Reuse the ordinary scheduler on integer row IDs.
"""

from array import array
from itertools import repeat
from math import ceil
from types import SimpleNamespace
from typing import NamedTuple

from ..common.contracts import validate
from .schedule import Domain


def _repeat(values, width, kind="Q"):
    return array(kind, (entry for value in values for entry in repeat(value, width)))


class _Buffer(NamedTuple):
    device: int
    ordinal: int
    domain: str = "device"


class _Allocation(NamedTuple):
    id: _Buffer
    size: int
    acquire: int | None
    release: tuple
    persistent: bool


class _Storage:
    """Project lifetimes and scheduling envelopes, one storage object at a time."""

    def __init__(self, template, columns, data):
        self.width = columns.width
        self.initial = set()
        self.sizes = {}
        self.objects = self
        self.rows = data["storage"]
        self.persistent = []
        for index, buf in enumerate(template.storage.objects.values()):
            self.persistent.append(buf.persistent)
            if self.rows[index][2] is None:
                self.initial.update(_Buffer(lane, index) for lane in range(self.width))
        for index, sizes in data.get("storage_bytes", ()):
            _, amount, acquire, release = self.rows[index]
            maxima = tuple(max(sizes[i :: self.width]) for i in range(self.width))
            self.sizes[index] = maxima
            for lane, size in enumerate(maxima):
                columns.slots[acquire * self.width + lane] += size - amount
                for i in release:
                    columns.released[i * self.width + lane] += size - amount

    def values(self):
        w = self.width
        for index, (_, amount, acquire, release) in enumerate(self.rows):
            if not amount:
                continue
            sizes = self.sizes.get(index, repeat(amount, w))
            for lane, size in enumerate(sizes):
                if size:
                    yield _Allocation(
                        _Buffer(lane, index),
                        size,
                        acquire * w + lane if acquire is not None else None,
                        tuple(i * w + lane for i in release),
                        self.persistent[index],
                    )


class _Columns:
    """Interleave lanes within a row so cross-rank barriers remain topological."""

    def __init__(self, template, data, width, host_inputs):
        self.width = width
        self.source = c = template.base.columns
        self.keys = range(len(c.rank) * width)
        self.rank = array("I", range(width)) * len(c.rank)
        self.peer = self.rank
        self.index = {}
        self.optional = ()
        self.call_order = _repeat(c.node, width)
        self.duration = _repeat(c.duration, width)
        self.slots = _repeat(c.slots, width)
        self.released = _repeat(c.released, width)
        self.kind = [kind for kind in c.kind for _ in range(width)]
        self.allowed = _repeat(c.allowed, width)
        self.group = array("i", [-1]) * len(self.keys)
        self.global_edges = {i: set(row[4]) for i, row in enumerate(data["rows"]) if row[4]}
        # The launch ranking uses the declarations of the first CP repeat,
        # except for the DMA reservation sized to the largest batch in a lane.
        prices = [sum(ceil(ns) for _, ns, _ in profile[2]) for profile in data["profiles"]]
        for i, ids in data.get("profile_rows", ()):
            for lane in range(width):
                if i in host_inputs:
                    duration = max(prices[p] for p in ids[lane::width])
                else:
                    duration = prices[ids[lane]]
                self.duration[i * width + lane] = duration
        group = 0
        for period, members in data["groups"]:
            for first in range(0, width, period):
                for item in members:
                    lane, row = divmod(item, len(c.rank))
                    if first + lane < width:
                        self.group[row * width + first + lane] = group
                group += 1

    def deps(self, ordinal):
        i, lane = divmod(ordinal, self.width)
        global_edges = self.global_edges.get(i)
        if not global_edges:
            return tuple(p * self.width + lane for p in self.source.deps(i))
        return tuple(
            p * self.width + j
            for p in self.source.deps(i)
            for j in (range(self.width) if p in global_edges else (lane,))
        )


def dispatch(prepared, template, data, host_inputs):
    width = template.base.training["cp"]
    columns = _Columns(template, data, width, host_inputs)
    devices = dict.fromkeys(range(width), template.schedule.devices[0])
    base = SimpleNamespace(
        fingerprint=template.base.fingerprint,
        columns=columns,
        ranks=devices,
        training=template.base.training,
        storage=_Storage(template, columns, data),
        packed=None,
    )
    domain = Domain(base, devices, {}, machine=prepared.machine)
    domain.reserve = prepared.snapshot.constraints["reserve_bytes"]
    domain.capacity = {rank: prepared.machine.devices[f"g{rank}"]["memory"] for rank in devices}
    for i in range(len(data["rows"])):
        runtime = columns.source.handle.policy(i).get("runtime", {})
        ids = range(i * width, (i + 1) * width)
        if runtime.get("gradient_stream") and domain.gradient_ranks:
            domain.reductions.update(ids)
        if runtime.get("eager_copy"):
            domain.eager_copies.update(ids)
        if (queue := runtime.get("prefetch_stream")) in domain.engines[0]:
            domain.prefetch.update(dict.fromkeys(ids, queue))
    schedule = domain.initial()
    domain.check(schedule)
    validate(not schedule.gates and not schedule.multiqueue, "unsupported periodic dispatch", "repeat")
    # A same-stream predecessor is the only change to ordinary data edges.
    # Store just the differences. All physical copies keep distinct tokens.
    result = []
    for lane in range(width):
        order = [i // width for i in memoryview(schedule.queues[domain.threads[lane]]).cast("I")]
        lanes = schedule.lanes[lane::width]
        tails = {}
        delta = []
        for i in order:
            edges = set(columns.source.deps(i))
            stream = lanes[i]
            if stream in tails:
                edges.add(tails[stream])
            tails[stream] = i
            local, global_deps = data["rows"][i][3:]
            edges.difference_update(global_deps)
            if edges != set(local):
                delta.append((i, sorted(edges)))
        result.append((order, list(lanes), delta))
    return result
