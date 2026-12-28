"""Immutable stream binding and static validation. All clocks belong to the simulator."""
from array import array
from collections import defaultdict
from graphlib import TopologicalSorter
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from functools import cached_property
from operator import attrgetter
from dataclasses import replace
from itertools import islice, pairwise

from ..common.contracts import Failure, Incompatible, FrozenRecord, SignalId, SnapshotView, digest, require
from .compiler import PlanCompiler as BaseCompiler, task_key
from .exchange import prepare_graph
from .ir import PlanVerifier as BaseVerifier, DirectEndpoints, DirectMessages, complete
from .columns import (Ordinals, Projection, admit, bind_columns, certified, certify, holding, view)
from .schedule import Device, Domain, cross_stream, submitters
from .projection import Items, RowMap, ordinals, row_ids


class Sync(FrozenRecord):
    """Signal generation always follows the producer, including remote waits."""
    signal: SignalId
    command: object
    stream: int
    host_ns: int
    device_ns: int
    kind: str


class Launch(FrozenRecord):
    stream: int
    priority: object  # Hardware levels may be signed.
    submit_ns: int
    host_after: tuple
    wait_device: tuple


class Channel(FrozenRecord):
    message: object
    send: object
    receive: object
    safe: SignalId
    readable: SignalId


class Condition(FrozenRecord):
    symbols: tuple
    alternatives: tuple
    reserved: tuple
    selector: str


class RankProgram(FrozenRecord):
    rank: int
    thread: object
    queue: tuple
    streams: Mapping
    launches: Mapping
    records: tuple
    waits: tuple
    receives: Mapping
    fetches: tuple
    conditions: Mapping


class ExecutablePlan(FrozenRecord):
    base: object
    schedule: object
    ranks: Mapping
    threads: Mapping
    channels: Mapping
    predecessors: Mapping
    storage: object
    terminals: tuple
    source: str = "synthetic"
    schema: str = "ExecutablePlan.v2"

    @property
    def multiqueue(self):
        return self.schedule.multiqueue

    @cached_property
    def fingerprint(self):
        # The binder reconstructs the complete program deterministically from both locks.
        return digest((self.schema, self.base.fingerprint, self.schedule.fingerprint, self.terminals))

    messages = property(attrgetter("base.messages"))

    @cached_property
    def _dispatch(self):
        return self.predecessors if self.base.packed else _sync(self.base,self.schedule,self.schedule.streams)

    @property
    def native(self):
        return self._dispatch.handle

    def materialize(self):
        return self._bind_named(self.base.materialize())

    def _account_view(self):
        """Bind only for D01 logical size. Retain original columns and validation."""
        return self._bind_named(self.base._named_view())

    def _bind_named(self, base):
        if base is self.base:
            return self
        lock = self.schedule
        locked = lock.submitter_locks(self.base)
        domain = Domain(base, lock.devices, lock.policy, locked=locked)
        owners = Domain(self.base, lock.devices, lock.policy, locked=locked).owners(lock) if self.multiqueue else None
        schedule = domain.make(lock.indices, lock.lanes, lock.gates, owners=owners, priorities=lock.priorities)
        return StreamBinder().bind(base, schedule)


def _bind(base, action, *args):
    """Keep the same failure chain for binding and independent executable checks."""
    if isinstance(base, Failure):
        return base
    try:
        return action(*args)
    except Incompatible as exc:
        item = exc.failure
        chain = item.actual if isinstance(item.actual, tuple) else (item.actual,)
        reason = item.actual if item.actual is not None else item.location
        return replace(item, work=base.work, causes=tuple(x for x in chain if x is not None)
                       or (item.location,), actual=reason)
    except (ValueError, TypeError, LookupError, AttributeError) as exc:
        return Failure("REJECTED", "schema", "bind", work=base.work, actual=str(exc),
                       causes=(type(exc).__name__,))


def _legacy(domain, schedule):
    """Explicit orders predating the ordinal certificate still need full coverage checks."""
    ts = domain.instructions
    streams, queues = schedule.streams, schedule.queues
    lanes = schedule.placement
    host = {k: (thread, i) for thread, seq in queues.items() for i, k in enumerate(seq)}
    for name, table, keys in (("streams", streams, lanes), ("queues", queues, host)):
        count = sum(map(len, table.values()))
        require(count == len(ts) and keys.keys() == ts.keys(), "coverage", name, count, len(ts))
        require(all(table.values()), "coverage", name, "empty")
    if domain.multiqueue or domain.issuers:
        domain.owners(schedule)
    else:
        for k in ts:
            require(host[k][0] == domain.threads[k.rank], "thread", k, host[k][0])

    def ordered(a, b):
        return host[a][0] != host[b][0] or host[a][1] < host[b][1]

    for a, b, reason in domain.calls:
        require(ordered(a, b), reason, "communication", (b, a), (a, b))
    if domain.extra:
        pos = {domain.index[k]: n for stream in streams.values() for n, k in enumerate(stream)}
        for i, parents in domain.extra.items():
            require(all(pos[p] < pos[i] for p in parents), "lock", "order", i)
    domain.check_lanes([lanes[k][1] for k in domain.columns.keys], schedule)
    require(all(k.rank == lanes[k][0] for k in ts), "stream", "rank")
    if domain.atomic:
        adjacent = {a: b for seq in streams.values() for a, b in zip(seq, seq[1:])}
        require(domain.atomic.items() <= adjacent.items(), "atomic", "streams")
    for stream in streams.values():
        for a,b in zip(stream, stream[1:]):
            require(ordered(a, b), "stream_order", (a,b))


class DispatchRows(FrozenRecord):
    """An ordinal projection of stream tails, signals and host submissions."""
    base: object
    schedule: object
    lanes: bytes
    before: bytes
    recorded: bytes
    waits: bytes
    extra: Mapping

    @cached_property
    def tail(self):
        return memoryview(self.before).cast("i")

    @cached_property
    def wait(self):
        return memoryview(self.waits).cast("I")

    def __len__(self):
        return len(self.recorded)

    def __getitem__(self,i):
        tail = self.tail[i]
        deps = self.base.columns.deps(i)
        return (*deps,*self.extra.get(i,()),*((tail,) if tail>=0 else ()))

    @cached_property
    def host_edges(self):
        parents = defaultdict(list)
        for a, b in self.schedule.policy.get("locks", {}).get("submit", ()):
            parents[b].append(a)
        return parents

    @cached_property
    def launches(self):
        issue = self.base.packed.hardware["device"]["host_issue_ns"]
        return {key:Launch(key[1],level,issue,(),()) for key,level in self.schedule.priorities.items()}


class NativeDispatch(DispatchRows, SnapshotView):
    """Expose dispatch fields without a second copy in the old wire width."""
    def __init__(self, base, schedule, handle, lanes=None):
        for name, value in (("base", base), ("schedule", schedule), ("handle", handle),
                            ("lanes", schedule.lanes if lanes is None else lanes), ("extra", schedule.gate_parents)):
            object.__setattr__(self, name, value)

    def snapshot(self):
        return DispatchRows(self.base, self.schedule, self.lanes, self.before, bytes(self.recorded),
                            self.waits, self.extra)

    def __reduce__(self):
        return DispatchRows, tuple(self.snapshot().__getstate__().values())

    @cached_property
    def tail(self):
        return Projection(view(self.handle, "prev"), lambda x: x-1)

    @cached_property
    def recorded(self):
        return Projection(view(self.handle, "flags"), lambda x: x & 1)

    @cached_property
    def wait(self):
        return view(self.handle, "wait")

    @property
    def before(self):
        return self.handle.chunk("tail", 0, len(self))

    @property
    def waits(self):
        return self.handle.chunk("wait", 0, len(self))

    def __eq__(self, other):
        if isinstance(other, NativeDispatch):
            return (self.base is other.base or self.base == other.base) and self.schedule == other.schedule
        return isinstance(other, DispatchRows) and self.snapshot() == other


class RankRows(FrozenRecord):
    table: DispatchRows
    keys: tuple
    kind: str

    def __getitem__(self,i):
        if self.kind != "launch":
            if isinstance(i, slice):
                return tuple(self)[i]
            if i < 0:
                i += len(self)
            if 0 <= i < len(self):
                if isinstance(self.keys, Ordinals):
                    row, producer = self.table.handle.sync_at(self.keys.rank, self.kind == "wait", i)
                    return self._event(row, producer)
                return next(islice(self, i, i+1))
            raise IndexError(i)
        table = self.table
        launch = table.launches[table.base.columns.rank[i],table.lanes[i]]
        if not table.schedule.multiqueue:
            return launch
        parents = table.host_edges.get(i, ())
        tail = table.tail[i]
        if tail >= 0 and tail not in parents:
            parents = (*parents, tail)
        return replace(launch, host_after=parents) if parents else launch

    def __len__(self):
        if self.kind != "launch" and isinstance(self.keys, Ordinals):
            return self.table.handle.sync_count(self.keys.rank, self.kind == "wait")
        if self.kind == "wait":
            return sum(self.table.wait[i] for i in self.keys)
        return len(self.keys)

    def _event(self, i, p):
        table = self.table
        c = table.base.columns
        dev = table.schedule.devices[c.rank[i]]
        times = ((dev.host_record_ns,dev.record_ns) if self.kind == "record"
                 else (dev.host_wait_ns,dev.wait_ns))
        signal = (complete(table.base.packed.key(p)) if table.base.packed else
                  table.base.instructions[c.keys[p]].provides[0])
        return Sync(signal,c.keys[i],table.lanes[i],*times,self.kind)

    def __iter__(self):
        if self.kind=="launch":
            yield from self.keys
            return
        table = self.table
        c = table.base.columns
        for i in self.keys:
            producers = (i,) if self.kind == "record" else cross_stream(c,i,table.lanes,table.extra)
            for p in producers:
                yield self._event(i,p)


class Events(RankRows, Sequence, SnapshotView):
    def wire_parts(self):
        from .archive import BLOCK, _parts
        yield b'["list",['
        for i, event in enumerate(self):
            if i:
                yield b','
            yield from _parts(event, BLOCK)
        yield b']]'

    def snapshot(self):
        return tuple(self)

    def __reduce__(self):
        return tuple, (self.snapshot(),)

    def __eq__(self, other):
        return isinstance(other, Sequence) and len(self) == len(other) and all(
            a == b for a, b in zip(self, other))


class LaunchMap(RowMap):
    __slots__ = ("rank",)

    def __init__(self, table, rank, ids):
        c = table.base.columns
        handle = table.handle
        order = view(c.handle, "sort_key")
        keys = Items(c.handle, ordinals(sorted(ids, key=order.__getitem__)))
        object.__setattr__(self, "rank", rank)

        def lookup(i):
            spec = c.handle.attribute(i, "schedule") or {}
            return Launch(table.lanes[i], handle.priority(i), handle.submit(i),
                          tuple(c.keys[j] for j in handle.host(i)),
                          spec.get("wait_device", ()))

        super().__init__(keys, c.index, lookup)

    def __contains__(self, key):
        return getattr(key, "rank", None) == self.rank and super().__contains__(key)

    def __getitem__(self, key):
        if getattr(key, "rank", None) != self.rank:
            raise KeyError(key)
        return super().__getitem__(key)


class DirectChannels(DirectEndpoints):
    def __getitem__(self, key):
        endpoint = super().__getitem__(key)
        return Channel(key, endpoint, endpoint, SignalId(endpoint, "safe", key.block, "complete"),
                       SignalId(endpoint, "readable", key.block, "complete"))


class Receives(DirectEndpoints):
    def __getitem__(self, key):
        if not self.order or key.destination != self.packed.columns.peer[self.order[0]]:
            raise KeyError(key)
        return super().__getitem__(key)


def _channels(base, ts):
    if isinstance(base.messages, DirectMessages):
        return DirectChannels.project(base.messages)
    channels = {}
    for key, msg in base.messages.items():
        require(key == msg.key, "message", key, key)
        src,dst = base.endpoints["send"][key],base.endpoints["receive"][key]
        if src==dst:
            require(not msg.after and msg.credit is None,"message",key,(src,dst))
        else:
            require(src in ts[dst].predecessors,"message",key,(src,dst))
            previous = msg.after if msg.credit is None else (msg.credit, *msg.after)
            for prev in previous:
                reason = "credit" if prev == msg.credit else "message"
                require(base.endpoints["receive"].get(prev) in ts[src].predecessors,reason,key,(prev,src))
        channels[key] = Channel(key, src, dst, SignalId(src, "safe", key.block, "complete"),
                                SignalId(dst, "readable", key.block, "complete"))
    return channels


def _sync(base, schedule, streams, context=None):
    c = base.columns
    lanes = schedule.lanes
    if not lanes:
        placement = schedule.placement
        lanes = bytes(placement[k][1] for k in c.keys)
    previous = array("i",[-1])*len(c.rank)
    for stream in streams.values():
        last = -1
        for i in row_ids(c, stream) if c.index else stream:
            previous[i], last = last, i
    handle = bind_columns(base, schedule, lanes, previous, context)
    return NativeDispatch(base, schedule, handle, lanes)


def _conditional(t, spec, base):
    expr = t.cost.expression or t.attrs.get("expr")
    args = spec.get("condition") or {}
    symbols = args.get("symbols", getattr(expr, "symbols", ()))
    choices = args.get("branches", getattr(expr, "branches", ()))
    selector = args.get("selector", "shape")
    if args:
        ids = tuple(v["id"] for v in choices)
        require(ids and len(set(ids)) == len(ids), "condition", t.id, ids)
    elif "migration" in t.attrs:
        selector = "wave"
        choices = (t.attrs["migration"],)
    elif t.id.purpose == "submit" and t.attrs.get("bitmap"):
        selector = "union"
        choices = ("execute", "skip") if t.attrs.get("skipped") else ("execute",)
    if not (args or choices or symbols):
        return None
    bindings = base.storage.bindings
    held = [*spec.get("retain", ()), *(bindings[m] for m in t.reads.values() if m in bindings)]
    if args:
        held.extend(sid for branch in choices for sid in branch.get("retain", ()))
    require(t.provides, "condition", t.id)
    return Condition(symbols, choices, tuple(dict.fromkeys(held)), selector)


def _storage(base, programs, spec):
    """Lift reservation to the fetch, extend use to actual readers and unresolved joins."""
    plan = base.storage
    objects = None
    extra = defaultdict(list)
    for rank, program in programs.items():
        for fetch in program.fetches:
            for sid in fetch.target:
                if objects is None:
                    objects = dict(plan.objects)
                require(sid in objects and sid.device == rank, "storage", fetch.command, sid)
                item = objects[sid]
                objects[sid] = replace(item, acquire=fetch.command)
                extra[sid].extend((fetch.command, fetch.reader))
        for k, condition in program.conditions.items():
            for sid in condition.reserved:
                extra[sid].append(k)
        for k in program.retained:
            for sid in spec[k]["retain"]:
                extra[sid].append(k)
    if not extra:
        return plan
    if objects is None:
        objects = dict(plan.objects)
    for sid, readers in extra.items():
        require(sid in objects, "storage", sid, tuple(readers))
        item = objects[sid]
        uses = tuple(dict.fromkeys((*item.release, *readers)))
        objects[sid] = replace(item, release=uses)
    return plan.indexed(objects, plan.bindings, plan.accesses, plan.aliases, plan.states)


def _dependencies(domain, schedule, rows, keys):
    """Separate host and device nodes. A device wait alone permits early submission."""
    if not domain.index:
        # Columnar programs have no host waits or joint starts. In the common
        # case their submission order also certifies the entire device DAG.
        done = bytearray(len(rows))
        for i in schedule.indices:
            if not all(done[p] for p in rows[i]):
                admit("bind.cycle", 384 * len(rows))
                graph = TopologicalSorter()
                for j in domain.ids:
                    graph.add(j, *rows[j])
                prepare_graph(graph, "device")
                break
            done[i] = 1
        return rows
    # Collapse joint device starts, preserving distinct host submissions.
    graph = TopologicalSorter()
    if schedule.fixed_submit:
        for seq in schedule.queues.values():
            for a, b in pairwise(row_ids(domain.columns, seq)):
                graph.add((0, keys[b]), (0, keys[a]))
    for i, k in enumerate(keys):
        parents = {keys[p] for p in rows[i]}
        host_key = 0, k
        graph.add(host_key, *((0, p) for p in domain.host[k]))
        for predecessor in domain.waits.get(i, ()):
            p = keys[predecessor]
            graph.add(host_key, domain.joint.get(p, p))
        launch = domain.joint.get(k, k)
        sources = {domain.joint.get(p, p) for p in parents}
        require(launch not in sources, "joint_dependency", k, tuple(parents))
        graph.add(launch, host_key, *sources)
    prepare_graph(graph, "host/device/joint")
    columns = domain.columns
    order = view(columns.handle, "sort_key")

    def sources(i):
        return tuple(columns.keys[p] for p in sorted(rows.handle.predecessors(i), key=order.__getitem__))

    return RowMap(columns.ordered, columns.index, sources)


def _build(base, schedule, prepared):
    with holding("bind.validate", 18 * len(base.columns.rank), ordinary=base.packed is None):
        return _bind_validated(base, schedule, prepared)


def _bind_validated(base, schedule, prepared):
    if schedule.schema == "D06.v1":
        require(not schedule.multiqueue and not base.fixed and base.packed is None and base.matches_lock(schedule, prepared) and
                not (schedule.order or schedule.lanes or schedule.gates or schedule.policy.get("delay_dw")) and
                schedule.policy.get("pipeline", "free") == "free", "recompile", "legacy stream order",
                required="recompile and bind Schedule.v2")
        schedule = replace(schedule, base=base.fingerprint, schema="Schedule.v2")
    require(schedule.schema == "Schedule.v2" and base.schema == "D05.v1",
            "schema", "version", (schedule.schema, base.schema))
    # Packed queue ordinals only identify ranks within the certified base.
    require(base.matches_lock(schedule, prepared), "base", "schedule", (schedule.base, base.fingerprint))
    domain = Domain(base, schedule.devices, schedule.policy, machine=prepared.machine if prepared else None,
                    locked=schedule.submitter_locks(base))
    if schedule.base != domain.key or schedule.policy != domain.policy:
        schedule = replace(schedule, base=domain.key, policy=domain.policy)
    require(len(set(schedule.gates)) == len(schedule.gates), "gate", "duplicate")
    ts = domain.instructions
    if schedule.order or schedule.lanes or not domain.index:
        queues,streams = domain.check(schedule)
        if not domain.index:
            queues = {k: Ordinals(memoryview(v).cast("I")) for k,v in schedule.queues.items()}
    else:
        require(set(schedule.gates) <= domain.optional, "gate", "schedule")
        _legacy(domain,schedule)
        queues,streams = schedule.queues,schedule.streams
    if domain.index and (not schedule.order or domain.multiqueue):
        # Threads may overtake one another, never adjacent launches on one lane.
        for stream in streams.values():
            for a, b in zip(stream, stream[1:]):
                domain.host[b].add(a)
    channels = _channels(base,ts)
    programs,received = {},defaultdict(dict)
    if isinstance(channels, DirectChannels):
        by_rank = defaultdict(lambda: array("I"))
        for i in channels.order:
            by_rank[domain.columns.peer[i]].append(i)
        for rank, ids in by_rank.items():
            received[rank] = Receives.project(channels, memoryview(ids.tobytes()).cast("I"))
    else:
        for key,c in channels.items():
            received[key.destination][key] = c.receive
    merged = defaultdict(list)
    # Domain built the host mapping in physical order, including empty waits.
    keys = tuple(domain.host) if domain.index else ()
    if domain.multiqueue:
        if schedule.order:
            for i in schedule.indices:
                merged[domain.columns.rank[i]].append(keys[i] if domain.index else i)
        else:
            for seq in queues.values():
                for key in seq:
                    merged[key.rank].append(key)
    prepared_rows = {}
    if domain.index:
        for rank in schedule.devices:
            thread = domain.threads[rank]
            seq = merged[rank] if domain.multiqueue else queues.get(thread, ())
            c = domain.columns
            ids = ordinals(i for i in row_ids(c, seq) if c.rank[i] == rank)
            conditions, retained, fetches = {}, [], []
            by_key = {f.command: f for f in domain.fetches[rank]}
            for i in ids:
                k = keys[i]
                spec = domain.spec[k]
                if "retain" in spec:
                    retained.append(k)
                if k in by_key:
                    fetches.append(by_key[k])
                if i in c.conditional:
                    if condition := _conditional(base.instructions[k], spec, base):
                        conditions[k] = condition
            prepared_rows[rank] = SimpleNamespace(ids=ids, retained=retained, conditions=conditions,
                                                  fetches=tuple(fetches))
        storage = _storage(base, prepared_rows, domain.spec)
    else:
        storage = base.storage
    publications = base.packed.terminals if base.packed else base.columns.publications
    terminals = base.training.get("terminals", publications)
    context = domain, prepared_rows, channels, received, storage, terminals
    rows = _sync(base, schedule, streams, context)
    c = domain.columns
    links = view(rows.handle, "next")
    for rank in schedule.devices:
        thread = domain.threads[rank]
        conditions, fetches = {}, ()
        if not domain.index:
            seq = merged[rank] if domain.multiqueue else queues.get(thread, ())
            device = {n: Ordinals(links, ids[0], len(ids)) for (r,n),ids in streams.items() if r==rank}
            if not domain.multiqueue and len(queues) == len(base.ranks):
                queue = seq
            else:
                queue = Ordinals(ordinals(i for i in seq if c.rank[i] == rank))
            signals = RankRows(rows, Ordinals(queue, mask=rows.recorded, rank=rank), "record")
            barriers = RankRows(rows, Ordinals(queue, mask=rows.wait, rank=rank), "wait")
            launches = RankRows(rows,queue,"launch")
        else:
            details = prepared_rows[rank]
            conditions, fetches = details.conditions, details.fetches
            ids = details.ids
            queue = Items(c.handle, ids)
            device = {n: seq for (r,n),seq in streams.items() if r==rank}
            signals = Events(rows, Ordinals(ids, mask=rows.recorded, rank=rank), "record")
            barriers = Events(rows, Ordinals(ids, mask=rows.wait, rank=rank), "wait")
            launches = LaunchMap(rows, rank, ids)
        programs[rank] = RankProgram(rank, thread, queue, device, launches,signals,barriers,
                                     received[rank],fetches,conditions)
    predecessors = _dependencies(domain, schedule, rows, keys)
    for s in terminals:
        valid = s in publications or s.instruction in ts and s in ts[s.instruction].provides
        require(valid, "terminal", "end", s)
    require(set(publications) <= set(terminals), "terminal", "publish", terminals, publications)
    plan = ExecutablePlan(base, schedule, programs, queues, channels, predecessors, storage, terminals, base.source)
    object.__setattr__(plan, "_dispatch", rows)
    return plan


def _check_binding(prepared, base, schedule, graph, selected=None):
    prepared.require_current()
    expected = task_key(prepared.keys.prediction, graph, selected)
    require(base.task == expected, "base", "prepared", (base.task, expected))
    for rank, device in schedule.devices.items():
        actual = Device.from_machine(prepared.machine, rank)
        require(device == actual, "capabilities", rank, device, actual)


def validate_binding(prepared, base, schedule, graph, selected):
    """Replay reports version failures against the selected update."""
    try:
        _check_binding(prepared, base, schedule, graph, selected)
        for rank, thread in schedule.submitter_locks(base).items():
            available = submitters(prepared.machine, rank)
            require(not available or thread in available, "thread", rank, thread, available)
    except Incompatible as exc:
        issue = exc.failure
        if issue.reason == "base":
            actual, required = issue.actual
            return Failure("REJECTED", "task_version", "base", actual=actual, required=required)
        return Failure("REJECTED", "machine_version", issue.location)


class StreamBinder:
    prepared = None

    def bind(self, base, schedule):
        return schedule if isinstance(schedule, Failure) else _bind(base, self._plan, base, schedule)

    def _plan(self,base,schedule):
        if self.prepared:
            graph = self.prepared.graph.at(base.training.get("sequence", 0), base.training.get("attempt", 0))
            _check_binding(self.prepared, base, schedule, graph)
        checked = BaseVerifier().checkBase(base)
        if isinstance(checked, Failure):
            return replace(checked, causes=(checked.location, checked.actual))
        plan = _build(base.sealed(), schedule, self.prepared)
        # The exact frozen object has just passed the full binding checks.
        # Replacement and deserialization produce a new instance.
        certify(plan)
        return plan


class PlanVerifier(BaseVerifier):
    def checkExecutable(self, plan, base=None):
        return plan if isinstance(plan, Failure) else _bind(plan.base, self._verify, plan, base)

    def _verify(self,plan,base):
        actual = plan.base
        if base is not None and base is not actual:
            require(actual.fingerprint == base.fingerprint, "base", "executable",
                    (actual.fingerprint, base.fingerprint))
        if certified(plan):
            return plan
        # A supplied executable can differ from the plan implied by its IR.
        admit("bind.recheck", 20 * len(actual.columns.rank), ordinary=actual.packed is None)
        expected = StreamBinder().bind(actual, plan.schedule)
        if isinstance(expected, Failure):
            return expected
        require(set(plan.ranks) == set(expected.ranks), "coverage", "ranks", tuple(plan.ranks))
        require(all(type(t) is int for t in plan.threads), "thread", "queues")
        for rank, program in plan.ranks.items():
            ref = expected.ranks[rank]
            require(type(program.thread) is int, "thread", rank)
            if isinstance(program.launches, RankRows):
                # Each compact table can share the entire schedule across ranks.
                levels = program.launches.table.schedule.priorities
                require(levels is plan.schedule.priorities or digest(levels) == digest(plan.schedule.priorities),
                        "priority", rank)
            else:
                require(all(type(row.priority) is int and type(row.stream) is int
                            for row in program.launches.values()), "priority", rank)
            if program == ref:
                continue
            for name, reason in (("waits", "missing_wait"), ("records", "missing_record")):
                events = set(getattr(program, name))
                for op in getattr(ref, name):
                    require(op in events, reason, op.command, (op.signal, op.command))
            require(program.conditions == ref.conditions, "condition", rank, tuple(ref.conditions))
            require(program == ref, "program", rank, program.queue)
        if expected.channels != plan.channels:
            raise Incompatible("message", "matching", tuple(expected.channels))
        require(plan.terminals == expected.terminals, "terminal", "end", expected.terminals)
        if plan.storage != expected.storage:
            detail = next((s for s,obj in expected.storage.objects.items() if plan.storage.objects.get(s)!=obj),None)
            raise Incompatible("storage","references",detail)
        require(replace(plan, channels=expected.channels) == expected, "executable", "derived", plan.schema)
        return expected


class PlanCompiler(BaseCompiler, StreamBinder):
    """Preview, lower and bind with the compiler's prepared snapshot."""
