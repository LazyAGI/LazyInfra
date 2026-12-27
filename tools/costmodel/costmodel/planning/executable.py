"""Immutable stream binding and static validation. All clocks belong to the simulator."""
from array import array
from collections import defaultdict
from graphlib import TopologicalSorter
from collections.abc import Mapping
from functools import cached_property
from operator import attrgetter
from dataclasses import replace

from ..common.contracts import Failure, Incompatible, FrozenRecord, SignalId, digest, freeze, require, sort_key
from .compiler import PlanCompiler as BaseCompiler, task_key
from .exchange import prepare_graph
from .ir import PlanVerifier as BaseVerifier, complete
from .schedule import Device, Domain, cross_stream, submitters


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

    def sync_cost(self, key):
        rows, columns = self._dispatch, self.base.columns
        i = columns.index.get(key,key)
        device = self.schedule.devices[columns.rank[i]]
        waits, records = rows.wait[i], rows.recorded[i]
        host = waits * device.host_wait_ns + records * device.host_record_ns
        return host, waits * device.wait_ns, records * device.record_ns

    def materialize(self):
        base = self.base.materialize()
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


class RankRows(FrozenRecord):
    table: DispatchRows
    keys: tuple
    kind: str

    def __getitem__(self,i):
        if self.kind != "launch":
            return tuple(self)[i]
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
        if self.kind == "wait":
            return sum(self.table.wait[i] for i in self.keys)
        return len(self.keys)

    def __iter__(self):
        if self.kind=="launch":
            yield from self.keys
            return
        table = self.table
        c = table.base.columns
        for i in self.keys:
            dev = table.schedule.devices[c.rank[i]]
            record = self.kind=="record"
            times = (dev.host_record_ns,dev.record_ns) if record else (dev.host_wait_ns,dev.wait_ns)
            for p in ((i,) if record else cross_stream(c,i,table.lanes,table.extra)):
                signal = (complete(table.base.packed.key(p)) if table.base.packed else
                          table.base.instructions[c.keys[p]].provides[0])
                yield Sync(signal,c.keys[i],table.lanes[i],*times,self.kind)


def _channels(base, ts):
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


def _sync(base,schedule,streams):
    c = base.columns
    lanes = schedule.lanes
    if not lanes:
        placement = schedule.placement
        lanes = bytes(placement[k][1] for k in c.keys)
    previous = array("i",[-1])*len(c.rank)
    recorded = bytearray(len(c.rank))
    waits = array("I",[0])*len(c.rank)
    extra = schedule.gate_parents
    for stream in streams.values():
        last = -1
        for key in stream:
            i = c.index.get(key,key)
            previous[i], last = last, i
    for i in range(len(c.rank)):
        for p in cross_stream(c,i,lanes,extra):
            recorded[p] = 1
            waits[i] += 1
    return DispatchRows(base,schedule,lanes,previous.tobytes(),bytes(recorded),waits.tobytes(),extra)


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
    objects = dict(plan.objects)
    extra = defaultdict(list)
    for rank, program in programs.items():
        for fetch in program.fetches:
            for sid in fetch.target:
                require(sid in objects and sid.device == rank, "storage", fetch.command, sid)
                item = objects[sid]
                objects[sid] = replace(item, acquire=fetch.command)
                extra[sid].extend((fetch.command, fetch.reader))
        for k, condition in program.conditions.items():
            for sid in condition.reserved:
                extra[sid].append(k)
        for k in program.queue:
            for sid in spec[k].get("retain", ()):
                extra[sid].append(k)
    for sid, readers in extra.items():
        require(sid in objects, "storage", sid, tuple(readers))
        item = objects[sid]
        uses = tuple(dict.fromkeys((*item.release, *readers)))
        objects[sid] = replace(item, release=uses)
    return plan.indexed(objects, plan.bindings, plan.accesses, plan.aliases, plan.states)


def _dependencies(domain, schedule, rows):
    """Separate host and device nodes. A device wait alone permits early submission."""
    if not domain.index:
        # Columnar programs have no host waits or joint starts. In the common
        # case their submission order also certifies the entire device DAG.
        done = bytearray(len(rows))
        for i in schedule.indices:
            if not all(done[p] for p in rows[i]):
                graph = TopologicalSorter()
                for j in domain.ids:
                    graph.add(j, *rows[j])
                prepare_graph(graph, "device")
                break
            done[i] = 1
        return rows
    keys = domain.columns.keys
    device = {k: {keys[p] for p in rows[i]} for i,k in enumerate(keys)}

    # Collapse joint device starts, preserving distinct host submissions.
    graph = TopologicalSorter()
    if schedule.fixed_submit:
        for seq in schedule.queues.values():
            for a, b in zip(seq, seq[1:]):
                graph.add((0, b), (0, a))
    for k, parents in device.items():
        host_key = 0, k
        graph.add(host_key, *((0, p) for p in domain.host[k]))
        for i in domain.waits.get(domain.index[k], ()):
            p = keys[i]
            graph.add(host_key, domain.joint.get(p, p))
        launch = domain.joint.get(k, k)
        sources = {domain.joint.get(p, p) for p in parents}
        require(launch not in sources, "joint_dependency", k, tuple(parents))
        graph.add(launch, host_key, *sources)
    prepare_graph(graph, "host/device/joint")
    return {k: tuple(sorted(parents, key=sort_key)) for k, parents in device.items()}


def _build(base, schedule, prepared):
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
            queues = {k:tuple(v) for k,v in queues.items()}
    else:
        require(set(schedule.gates) <= domain.optional, "gate", "schedule")
        _legacy(domain,schedule)
        queues,streams = schedule.queues,schedule.streams
    if domain.index and (not schedule.order or domain.multiqueue):
        # Threads may overtake one another, never adjacent launches on one lane.
        for stream in streams.values():
            for a, b in zip(stream, stream[1:]):
                domain.host[b].add(a)
    rows = _sync(base,schedule,streams)
    channels = _channels(base,ts)
    programs,received = {},defaultdict(dict)
    for key,c in channels.items():
        received[key.destination][key] = c.receive
    merged = defaultdict(list)
    if domain.multiqueue:
        if schedule.order:
            for i in schedule.indices:
                merged[domain.columns.rank[i]].append(domain.columns.keys[i])
        else:
            for seq in queues.values():
                for key in seq:
                    merged[key.rank].append(key)
    for rank in schedule.devices:
        thread = domain.threads[rank]
        seq = merged[rank] if domain.multiqueue else queues.get(thread,())
        device = {n:tuple(ids) for (r,n),ids in streams.items() if r==rank}
        conditions,fetches = {},()
        queue = tuple(k for k in seq if (k.rank if domain.index else domain.columns.rank[k])==rank)
        ids = tuple(domain.index[k] for k in queue) if domain.index else queue
        signals = RankRows(rows,tuple(i for i in ids if rows.recorded[i]),"record")
        barriers = RankRows(rows,tuple(i for i in ids if rows.wait[i]),"wait")
        launches = RankRows(rows,queue,"launch")
        if domain.index:
            launches,signals,barriers = {},tuple(signals),tuple(barriers)
            for k in queue:
                spec = domain.spec[k]
                lane = rows.lanes[domain.index[k]]
                launches[k] = Launch(lane, schedule.priorities[rank,lane], spec.get("submit_ns", 0),
                                     tuple(sorted(domain.host[k], key=sort_key)), spec.get("wait_device", ()))
                if condition := _conditional(ts[k], spec, base):
                    conditions[k] = condition
            by_key = {f.command: f for f in domain.fetches[rank]}
            fetches = tuple(by_key[k] for k in queue if k in by_key)
        programs[rank] = RankProgram(rank, thread, queue, device, launches,signals,barriers,
                                     received[rank],fetches,conditions)
    # Host order can differ from device completion order across streams.
    predecessors = _dependencies(domain, schedule, rows)
    storage = _storage(base, programs, domain.spec) if domain.index else base.storage
    publications = base.packed.terminals if base.packed else tuple(
        s for t in ts.values() if t.attrs.get("traits", {}).get("publish") for s in t.provides)
    terminals = base.training.get("terminals", publications)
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
        plan = _build(base, schedule, self.prepared)
        # The exact frozen object has just passed the full binding checks.
        # Replacement and deserialization produce a new instance.
        object.__setattr__(plan, "_verified", id(plan))
        return plan


class PlanVerifier(BaseVerifier):
    def checkExecutable(self, plan, base=None):
        return plan if isinstance(plan, Failure) else _bind(plan.base, self._verify, plan, base)

    def _verify(self,plan,base):
        actual = plan.base
        if base is not None and base is not actual:
            require(actual.fingerprint == base.fingerprint, "base", "executable",
                    (actual.fingerprint, base.fingerprint))
        if getattr(plan, "_verified", None) == id(plan):
            return plan
        # A supplied executable can differ from the plan implied by its IR.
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
        require(plan.channels == expected.channels, "message", "matching", tuple(expected.channels))
        require(plan.terminals == expected.terminals, "terminal", "end", expected.terminals)
        if plan.storage != expected.storage:
            detail = next((s for s,obj in expected.storage.objects.items() if plan.storage.objects.get(s)!=obj),None)
            raise Incompatible("storage","references",detail)
        require(plan == expected, "executable", "derived", plan.schema)
        return plan


class PlanCompiler(BaseCompiler, StreamBinder):
    """Preview, lower and bind with the compiler's prepared snapshot."""
