"""Explicit per-rank stream plans for isolated kernels and packed decoder blocks."""

from collections import defaultdict
from functools import lru_cache

from ..common.contracts import check, freeze
from ..hardware.hardware import HardwareModel
from ..hardware.performance import stages, theoretical_environment
from ..hardware.specification import hardware, positive
from ..simulation.repeated import Profiles, execute
from .columns import budget_options


class StreamPlan:
    """Keep dependencies and reservations local, intern physical profiles globally.

    The caller supplies a primitive in rank-local units. Matching imperative
    collectives are numbered in submission order within each process group.
    """

    def __init__(self, device, world):
        self.device = hardware(device)
        self.world = positive(world, "world", integer=True)
        self.training = dict(world_size=world, pp=1, expand_replicas=True)
        self.machine = HardwareModel.build(
            theoretical_environment({"hardware": device}, self.training)["hardware"]
        )
        self.node = self.device["gpus_per_node"]
        shared = self.device.get("shared_node_nic") or self.device.get("node_pcie_GBps")
        self.profiles = Profiles(self.machine, world, self.node if shared else None)
        self.rows = []
        self.labels = []
        self.storage = []
        self.streams = {}
        self.teams = defaultdict(list)
        self.counters = defaultdict(int)
        self.delays = {}
        self._price = lru_cache(maxsize=32768)(self._price_primitive)

    def _price_primitive(self, attributes, local):
        # For a product mesh, equally sized islands give identical relative
        # link demands. No absolute rank or runtime state is cached here.
        op = dict(attributes)
        members = ()
        if local:
            members = tuple(i * self.node + j for i, n in enumerate(local) for j in range(n))
        (stage,) = stages(0, [op], self.training, self.device, participants={0: members})
        return self.profiles.price(0, stage)

    def delay(self, rank, ns, *, stream="main"):
        """Model arrival skew as a stream dependency without injecting traffic."""
        check(0 <= rank < self.world, "rank out of bounds")
        positive(ns, "delay", integer=True)
        if ns not in self.delays:
            self.delays[ns] = len(self.profiles.items)
            self.profiles.items.append(([], None, [(0, ns, [])]))
        row = len(self.rows)
        previous = self.streams.get((rank, stream))
        parents = [] if previous is None else [previous]
        self.rows.append((rank, self.delays[ns], 0, parents, []))
        self.labels.append(("delay", stream, dict(ns=ns)))
        self.streams[rank, stream] = row
        return row

    def join(self, rank, after, *, stream="main"):
        """Wait on local producers without a kernel launch or a host delay."""
        check(0 <= rank < self.world, "rank out of bounds")
        row = len(self.rows)
        parents = set(after)
        if (rank, stream) in self.streams:
            parents.add(self.streams[rank, stream])
        check(
            parents and all(0 <= p < row and self.rows[p][0] == rank for p in parents),
            "stream join requires preceding local producers",
        )
        self.rows.append((rank, 0, 0, sorted(parents), []))
        self.labels.append(("join", stream, dict(name="join")))
        self.streams[rank, stream] = row
        return row

    def emit(self, rank, op, label, *, stream="main", after=(), team=()):
        check(0 <= rank < self.world, "rank out of bounds")
        check(
            "destination" not in op and "target_pp_rank" not in op, "explicit peers need directed services"
        )
        row = len(self.rows)
        parents = set(after)
        if (rank, stream) in self.streams:
            parents.add(self.streams[rank, stream])
        check(all(0 <= p < row for p in parents), "stream plan requires preceding producers")
        local = ()
        if team:
            team = tuple(team)
            check(
                len(set(team)) == len(team) == op["group_size"]
                and rank in team
                and min(team) >= 0
                and max(team) < self.world,
                "invalid communication group",
            )
            seq = self.counters[rank, team]
            self.counters[rank, team] += 1
            self.teams[team, seq, op["collective"]].append(row)
            islands = defaultdict(int)
            for peer in team:
                islands[peer // self.node] += 1
            # Current rank's node is canonical island zero for the pricing
            # function. The native plan always keeps actual participants.
            local = (islands.pop(rank // self.node), *sorted(islands.values()))
        else:
            check("collective" not in op or op["domain"] == "host", "missing collective participants")
        op = freeze(op)
        profile = self._price(op, local)
        kind = 1 if team else 2 if op.get("domain") == "host" else 0
        self.rows.append((rank, profile, kind, sorted(parents), []))
        self.labels.append((label, stream, op))
        self.streams[rank, stream] = row
        return row

    def exchange(self, members, sizes, label, *, stream="main", after=None, name="all_to_all"):
        """Schedule directed endpoint traffic, including uneven and one-way splits.

        sizes[i][j] is the actual payload in bytes from member i to member j.
        Local copies use HBM only. Each endpoint presents its own dependency
        and send/receive request to the joint operation.
        """
        team = tuple(members)
        count = len(team)
        check(
            count > 1 and len(sizes) == count and all(len(row) == count for row in sizes),
            "exchange needs one split per ordered peer pair",
        )
        check(all(type(n) is int and n >= 0 for row in sizes for n in row), "invalid exchange size")
        jobs = {}
        for i, rank in enumerate(team):
            volume = [0, 0, 0, 0, sizes[i][i]]
            for j, peer in enumerate(team):
                if i != j:
                    offset = 0 if rank // self.node == peer // self.node else 2
                    volume[offset] += sizes[i][j]
                    volume[offset + 1] += sizes[j][i]
            op = dict(
                name=name,
                collective="all_to_all",
                domain="exchange",
                bytes=sum(sizes[i]),
                endpoint_bytes=tuple(volume),
                group_size=count,
                stride=1,
            )
            deps = after.get(rank, ()) if after else ()
            jobs[rank] = self.emit(rank, op, label, team=team, stream=stream, after=deps)
        return jobs

    def reserve(self, rank, size, acquired=None, released=None):
        check(type(size) is int and size >= 0, "invalid storage extent")
        if size:
            self.storage.append((rank, size, acquired, [] if released is None else [released]))

    def cache_info(self):
        return self._price.cache_info()

    def program(self):
        groups = []
        for (team, _, _), members in self.teams.items():
            check(len(members) == len(team), "collective sequence mismatch")
            groups.append((1, members))
        options = {}
        if self.device.get("submission_connections", 1) > 1:
            indices = defaultdict(dict)
            lanes = []
            for row, (_, stream, _) in zip(self.rows, self.labels, strict=True):
                local = indices[row[0]]
                lanes.append(local.setdefault(stream, len(local)))
            options.update(submission_connections=self.device["submission_connections"], streams=lanes)
        return dict(
            width=self.world,
            repeat=1,
            depth=self.device["queue_depth"],
            **options,
            limit=budget_options(True)["limit"],
            rows=self.rows,
            order=list(range(len(self.rows))),
            storage=self.storage,
            groups=groups,
            profiles=self.profiles.items,
            **self.profiles.hardware(),
        )

    def execute(self):
        return execute(self.program())
