"""Local scheduling proxy. Only stream choices, orders and gates survive solving."""
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from heapq import nlargest
from itertools import islice
from math import ceil

from ..common.contracts import FrozenRecord, InputError
from ..simulation.native_records import is_native
from ..hardware.performance import reserve_engines
from .columns import holding
from .projection import GeneratedKeys

VERSION = "9.15.6755"
SEED = 42
WINDOW = 64


class Feedback(FrozenRecord):
    critical: tuple
    focus: tuple
    failure: object
    fingerprint: str


def _focus(record):
    if is_native(record):
        return record.changes.facts["focus"]
    blocked = (k for e in record.select("blocked") for k in (e.instance, *e.detail["holders"]))
    starts = nlargest(3, record.select("start"), key=lambda e: e.time_ns - e.detail["qualified"])
    service = nlargest(WINDOW, record.select("finish"), key=lambda e: e.time_ns - e.detail["start_ns"])
    peaks = (p["snapshot"] for p in record.peaks.values() if p.get("snapshot"))
    return (*islice(blocked, 4), *(k for peak in peaks for k in peak.active[:2]),
            *(e.instance for e in starts), *(e.instance for e in service))


def feedback_inputs(record):
    if isinstance(record, Feedback):
        return record
    critical = record.stats.get("critical", ())
    return Feedback(critical, _focus(record), record.failure, record.fingerprint)


def feedback(domain, records):
    """Use the first nonempty focus, preserving repeated keys and their original order."""
    for record in records:
        if isinstance(record, Feedback):
            critical, focus = record.critical, record.focus
        else:
            critical = record.stats.get("critical")
            focus = () if critical else _focus(record)
        if critical:
            return critical
        index = domain.index or GeneratedKeys(domain.base.packed)
        ids = tuple(i for k in focus if (i := index.get(getattr(k, "instruction", None))) is not None)
        if ids:
            return ids
    return ()


def _window(domain, schedule, turn, focus, info):
    """Include dispersed competitors, their direct inputs and complete launch groups."""
    order = schedule.indices
    targets = tuple(dict.fromkeys(i for i in focus if i in domain.ids)) or (order[turn * WINDOW % len(order)],)
    targets = targets[turn % len(targets):] + targets[:turn % len(targets)]
    targets = targets[:8]
    info["focus"] = targets
    centers = set(targets)
    for i in tuple(centers):
        centers.update(islice(domain.parents(i), WINDOW))
        centers.update(islice(domain.submit.get(i, ()), WINDOW))
    positions = {i: n for n, i in enumerate(order) if i in centers}
    targets = (*targets, *sorted(centers - set(targets)))
    selected = set()
    for distance in range(min(len(order), 2 * WINDOW)):
        for i in targets:
            for n in (positions[i] - distance, positions[i] + distance):
                if not 0 <= n < len(order):
                    continue
                k = order[n]
                group = domain.group.get(k, (k,))
                if k in selected:
                    continue
                if len(group) > WINDOW:
                    info["frozen"][group[0]] = "joint_size"
                elif len(group) <= WINDOW - len(selected):
                    selected.update(group)
                elif len(selected) < WINDOW:
                    info["frozen"][group[0]] = "joint_boundary"
        if len(selected) >= min(WINDOW, len(order)):
            break
    if not selected:
        # An oversized joint launch may cover the entire neighborhood.
        for i in order:
            group = domain.group.get(i, (i,))
            if len(group) <= WINDOW - len(selected):
                selected.update(group)
            if len(selected) == WINDOW:
                break
    info["coverage"] = len(selected), len(order)
    return tuple(k for k in order if k in selected)


def _project(domain, schedule, keys, info, m, point, split):
    """Retain the total order of fixed launches. Each movable launch has a
    closed interval of legal gaps. Disjoint intervals induce mandatory paths."""
    order, window = schedule.indices, set(keys)
    start = info["offset"]
    stop = start + info["span"]
    outside = array("I")
    lower, upper, original = {}, {}, {}
    parents = domain.host_parents if split else domain.parents
    extra = {} if split else schedule.gate_parents
    if split and domain.leases:
        # Release gates identify consecutive acquisitions of one engine.
        # Preserve that host sequence even when only its release is in scope.
        last = {}
        for i in order:
            if i in domain.leases:
                token, _ = domain.leases[i]
                if token in last:
                    extra[i] = (last[token],)
                if i in window:
                    info["frozen"][i] = "lease_order"
                last[token] = i
    deps = {i: set(parents(i)) for i in keys}
    if split:
        for i in keys:
            deps[i].update(extra.get(i, ()))
    consumers = defaultdict(list)
    for i in keys:
        for p in deps[i].union(extra.get(i, ())) - window:
            consumers[p].append(i)
    for j in order[start:stop]:
        if j in window:
            original[j] = len(outside)
            continue
        for p in (*parents(j), *extra.get(j, ())):
            if p in window:
                upper.setdefault(p, len(outside))
        outside.append(j)
        for i in consumers.get(j, ()):
            lower[i] = len(outside)
    info["paths"] = 0
    for i in keys:
        prior = {p for p, gap in upper.items() if gap < lower.get(i, 0)}
        deps[i].update(prior)
        info["paths"] += len(prior)

    for i, n in lower.items():
        m.add(point[i] > point[outside[n-1]])
    for i, n in upper.items():
        m.add(point[i] < point[outside[n]])

    def merge(solver, local):
        positions = [n for n, k in enumerate(outside) if k in point]
        thresholds = [solver.value(point[outside[n]]) for n in positions]
        result = array("I", order[:start])
        cursor = 0
        for i in local:
            n = bisect_right(thresholds, solver.value(point[i]))
            left = positions[n-1] + 1 if n else 0
            right = positions[n] if n < len(positions) else len(outside)
            at = min(right, max(cursor, left, original[i]))
            result.extend(outside[cursor:at])
            result.append(i)
            cursor = at
        result.extend(outside[cursor:])
        result.extend(order[stop:])
        info["gaps"] = len(outside) + 1
        return result

    return deps, merge, outside


def _device_paths(domain, schedule, keys, window, span, m, point, select):
    """Project paths through frozen launches, including their stream tails."""
    deps = {i: set(domain.device_parents(i)) for i in keys}
    if len(window) == len(domain.ids):
        return deps
    tails = array("i", [-1]) * len(domain.ids)
    last = {}
    anchors = set()
    positions = array("I", [0]) * len(domain.ids)

    def fifo(i, fixed, earlier):
        flag = select.get((i, schedule.lanes[fixed]))
        if flag is None or domain.columns.rank[i] != domain.columns.rank[fixed]:
            return
        if positions[fixed] not in span:
            before_window = positions[fixed] < span.start
            if earlier == before_window:
                m.add(flag == 0)
            return
        a, b = (i, fixed) if earlier else (fixed, i)
        if (a, b) not in anchors:
            anchors.add((a, b))
            m.add(point[a] < point[b]).only_enforce_if(flag)

    for n, i in enumerate(schedule.indices):
        if i not in window:
            tag = domain.columns.rank[i], schedule.lanes[i]
            tails[i] = last.get(tag, -1)
            last[tag] = i
            positions[i] = n
            for p in (*domain.device_parents(i), *schedule.gate_parents.get(i, ())):
                if p in window:
                    fifo(p, i, True)
    for i, row in deps.items():
        pending = (row | set(schedule.gate_parents.get(i, ()))) - window
        visited = set()
        while pending:
            j = pending.pop()
            visited.add(j)
            fifo(i, j, False)
            for p in (*domain.device_parents(j), *schedule.gate_parents.get(j, ()), tails[j]):
                if p in window:
                    row.add(p)
                elif p >= 0 and p not in visited:
                    pending.add(p)
    return deps


def _submission_order(m, domain, keys, point, execution, lane, finish, begin, issue):
    """Link independent host and device orders only on the same FIFO."""
    for n, i in enumerate(keys):
        for j in keys[:n]:
            if domain.columns.rank[i] != domain.columns.rank[j]:
                continue
            if domain.choices(i).keys().isdisjoint(domain.choices(j)):
                continue
            same = m.new_bool_var("")
            m.add(lane[i] == lane[j]).only_enforce_if(same)
            m.add(lane[i] != lane[j]).only_enforce_if(~same)
            first = m.new_bool_var("")
            for a, b, before in ((i, j, first), (j, i, ~first)):
                m.add(point[a] + issue.get(a, 0) < point[b]).only_enforce_if(same, before)
                m.add(execution[a] < execution[b]).only_enforce_if(same, before)
                m.add(finish[a] <= begin[b]).only_enforce_if(same, before)


def propose(domain, schedule, seen, remaining, *, machine=None, turn=0, focus=(), limit=0.2, blocked=()):
    if remaining <= 0 or not schedule.order:
        return None, dict(reason="budget" if remaining <= 0 else "empty", calls=[])
    with holding("cp.model", 16 * len(domain.ids) + 8_388_608, ordinary=domain.base.packed is None):
        return _propose(domain, schedule, seen, remaining, machine, turn, focus, limit, blocked)


def _propose(domain, schedule, seen, remaining, machine, turn, focus, limit, blocked):
    try:
        import ortools
        from ortools.sat.python import cp_model as cp
    except ImportError as exc:
        raise InputError("dependency", "ortools", required=VERSION) from exc
    if ortools.__version__ != VERSION:
        raise InputError("version", "ortools", ortools.__version__, VERSION)
    info = dict(calls=[], frozen={})
    keys = _window(domain, schedule, turn, focus, info)
    if not keys:
        return None, dict(info, reason="joint_size")
    window = set(keys)
    start = next(i for i, k in enumerate(schedule.indices) if k in window)
    stop = len(schedule.indices) - next(i for i, k in enumerate(reversed(schedule.indices)) if k in window)
    info.update(offset=start, span=stop - start, size=len(keys), nodes=keys)
    c = domain.columns
    permitted = domain.optional | set(schedule.gates)
    gates = {(a, b) for a, b in permitted if a in window and b in window}
    fixed = set(schedule.gates) - gates
    duration = {i: ceil(domain.duration(i)) for i in keys}
    ends = getattr(domain, "ends", ())
    ready = {i: max((ends[p] for p in domain.parents(i) if p not in window), default=0) if ends else 0 for i in keys}
    owners = domain.owners(schedule) if domain.multiqueue else None
    repair = {}
    damaged = {c.rank[i] for i in blocked}
    if damaged:
        # Include peers with equally shallow queues in this repair window.
        damaged.update(c.rank[i] for i in keys if domain.devices[c.rank[i]].depth == 1)
    for rank in sorted(damaged):
        # A speculative submission can hold the last slot while waiting
        # for a producer on a different issuer. Try one FIFO for this rank.
        frozen = {q for i, q in domain.issuers.items() if c.rank[i] == rank}
        if len(frozen) <= 1 and len(domain.queues[rank]) > 1:
            repair[rank] = min(frozen or domain.queues[rank])
    if repair:
        info["shared_issuer"] = repair
    split = domain.split or domain.multiqueue

    def thread_at(i):
        return owners[i] if owners is not None else domain.threads[c.rank[i]]

    anchors = {}
    for name, sequence in (("left", reversed(schedule.indices[:start])), ("right", schedule.indices[stop:])):
        wanted = {(c.rank[i], v) for i in keys for v in domain.choices(i)}
        wanted.update((q, "host") for i in keys for q in domain.queues[c.rank[i]])
        boundary = {}
        for p in sequence:
            for tag in ((c.rank[p], schedule.lanes[p]), (thread_at(p), "host")):
                if tag in wanted:
                    boundary[tag] = p
                    if ends and name == "left":
                        anchors[tag] = ends[p]
                    wanted.remove(tag)
            if not wanted:
                break
        boundary.update(dict.fromkeys(sorted(wanted, key=str)))
        info[name] = tuple((*k, v) for k, v in boundary.items())
    bound = max((*ready.values(), *anchors.values())) + sum(duration.values())
    costs = {i: domain.issue_time(i) for i in keys} if domain.multiqueue else {}
    bound += sum(costs.values())
    if bound > cp.INT_MAX // (4 * (len(keys) + 1)**2):
        return None, dict(info, reason="integer_horizon")
    m = cp.CpModel()
    begin, finish, select, lane, execution = {}, {}, {}, {}, {}
    # Movable submissions occupy odd positions. Equal even positions describe
    # fixed launches with an empty gap between them.
    ticks = (2 if split else 1) * len(keys) + 1
    horizon = (bound + 1) * ticks
    point = defaultdict(lambda: 2 * m.new_int_var(0, horizon, ""))
    streams, usage, queued = defaultdict(list), defaultdict(list), defaultdict(list)
    submitters, host_intervals = {}, defaultdict(list)
    issue = {i: 2 * ns * ticks for i, ns in costs.items()}
    linked = {}
    for n, i in enumerate(keys):
        rank = c.rank[i]
        begin[i] = t = m.new_int_var(ready[i], bound - duration[i], f"start[{i}]")
        finish[i] = t + duration[i]
        execution[i] = t * ticks + m.new_int_var(0, ticks - 1, f"tie[{i}]")
        # With no submission constraints, device order itself is a legal
        # representative. Explicit host edges need independent positions.
        position = execution[i]
        if split:
            position = m.new_int_var(0, horizon, f"submit[{i}]")
            # The host slot is released on device admission, including
            # zero-duration work. Retain distinct positions at the same ns.
            held = m.new_int_var(1, horizon, "")
            admission = m.new_int_var(0, horizon, "")
            m.add(admission == execution[i])
            if domain.multiqueue:
                # Time spent submitting consumes one issuer, while all
                # submitters of a rank share its admission slots.
                length = costs[i] * ticks
                m.add(position + length <= admission)
                options = (repair[rank],) if rank in repair else domain.queues[rank]
                if i in domain.issuers or i in info["frozen"]:
                    options = (domain.issuers.get(i, owners[i]),)
                choices = {}
                for q in options:
                    assigned = choices[q] = m.new_bool_var("")
                    interval = m.new_optional_fixed_size_interval_var(position, length, assigned, "")
                    host_intervals[q].append(interval)
                m.add_exactly_one(choices.values())
                submitters[i] = choices
            queued[rank].append(m.new_interval_var(position, held, admission, ""))
        point[i] = 2 * position + 1
        options = domain.choices(i)
        # An atomic chain cannot split. A joint launch shares a start across ranks.
        members = domain.group.get(i, ())
        if members:
            if not set(members) <= window or len({c.rank[j] for j in members}) == 1:
                info["frozen"][i] = "atomic"
                options = (schedule.lanes[i],)
            else:
                m.add(execution[i] == linked.setdefault(members, execution[i]))
        unit = domain.by_id.get(i)
        if unit and (len(unit) > len(window) or not window.issuperset(unit)):
            options = (schedule.lanes[i],)
        for v in options:
            choice = select[i, v] = m.new_bool_var(f"use[{i},{v}]")
            interval = m.new_optional_fixed_size_interval_var(t, duration[i], choice, "")
            streams[rank, v].append(interval)
            if (rank, v) in anchors:
                m.add(t >= anchors[rank, v]).only_enforce_if(choice)
        m.add_exactly_one(select[i, v] for v in options)
        lane[i] = sum(v * select[i, v] for v in options)
        if unit:
            m.add(lane[i] == linked.setdefault(("lane", unit), lane[i]))
    deps, merge, outside = _project(domain, schedule, keys, info, m, point, split)
    if split:
        for intervals in host_intervals.values():
            m.add_no_overlap(intervals)
        for rank, entries in queued.items():
            depth = domain.devices[rank].depth
            if depth < len(entries):
                m.add_cumulative(entries, [1] * len(entries), depth)
        for i in keys:
            for p in sorted(deps[i] & window):
                m.add(point[p] + issue.get(p, 0) < point[i])
            for p in domain.waits.get(i, ()):
                if p in window:
                    m.add(2 * execution[p] < point[i] - 1)
                    m.add(2 * finish[p] * ticks < point[i])
        _submission_order(m, domain, keys, point, execution, lane, finish, begin, issue)
        deps = _device_paths(domain, schedule, keys, window, range(start, stop), m, point, select)
    # Fixed launches only contribute their occupied lanes and common levels.
    occupied = {r: set() for r in domain.counts.keys() | domain.pinned.keys()}
    priorities = {}
    for rank, v in streams:
        levels = domain.devices[rank].streams[v].priorities
        if len(levels) > 1:
            priorities[rank, v] = set(levels)
    if occupied or priorities:
        for i, v in enumerate(schedule.lanes):
            if i in window:
                continue
            rank = c.rank[i]
            if rank in occupied:
                occupied[rank].add(v)
            if (rank, v) in priorities:
                priorities[rank, v].intersection_update(domain.choices(i)[v])
    for (rank, v), levels in priorities.items():
        # Hardware levels span int64. Only membership matters to the solver.
        allowed = {p: m.new_bool_var("") for p in sorted(levels)}
        m.add_exactly_one(allowed.values())
        for i in keys:
            if c.rank[i] == rank and (i, v) in select:
                legal = domain.choices(i)[v]
                if not levels.issubset(legal):
                    m.add_bool_or(allowed[p] for p in legal if p in allowed).only_enforce_if(select[i, v])
    for rank, occupied_lanes in occupied.items():
        active = []
        for (r, v) in streams:
            if r == rank and v not in occupied_lanes:
                used = m.new_bool_var("")
                m.add_max_equality(used, [flag for (i, k), flag in select.items() if c.rank[i] == rank and k == v])
                if v in domain.pinned[rank]:
                    m.add(used == 1)
                active.append(used)
        if rank in domain.counts:
            m.add(sum(active) + len(occupied_lanes) == domain.counts[rank])
    for intervals in streams.values():
        m.add_no_overlap(intervals)
    for n, i in enumerate(keys):
        if info["frozen"].get(i) == "atomic":
            for j in keys[:n]:
                m.add(point[j] < point[i])
            for j in keys[n + 1:]:
                m.add(point[i] < point[j])
    if machine:
        devices = tuple(machine.devices.values())
        def reserve(rank, since, release, amount, resource="memory"):
            capacity = devices[rank].get("memory") if resource == "memory" else devices[rank].get("dma", {}).get(resource)
            if not capacity:
                return
            if resource == "memory":
                capacity = max(0, capacity - getattr(domain, "reserve", 0))
            last = m.new_int_var(0, bound, "")
            m.add_max_equality(last, [finish.get(j, bound) for j in release] or [bound])
            size = m.new_int_var(0, bound, "")
            usage[rank, resource, capacity].append((m.new_interval_var(since, size, last, ""), amount))

        packed = domain.base.packed
        for i in keys:
            r = c.rank[i]
            spec = devices[r]
            stages = packed.profiles[c.profile[i]]["stages"] if packed else domain.instructions[c.keys[i]].stages
            declarations = [s.get("discrete", {}) for s in stages if not s.get("packet")]
            engines = Counter()
            if i in domain.leases:
                (_, engine), end = domain.leases[i]
                reserve(r, begin[i], (end,), 1, engine)
            else:
                reserve_engines(r, declarations, engines)
            interval = m.new_fixed_size_interval_var(begin[i], duration[i], "")
            if c.demand[i]:
                usage[r, "sm", spec.get("sm_count")].append((interval, c.demand[i]))
            slots = max((s.get("slots", 0) for s in declarations), default=0)
            if slots:
                usage[r, "compute", spec["capabilities"]["concurrency"]].append((interval, slots))
            for token, demand in engines.items():
                if isinstance(token, tuple) and len(token) == 2 and type(token[0]) is int:
                    owner, engine = token
                    usage[owner, engine, devices[owner]["dma"].get(engine)].append((interval, demand))

        before = bytearray(len(c.rank))
        for i in schedule.indices[:start]:
            before[i] = 1
        for terms in deps.values():
            for p in terms:
                if p not in window:
                    before[p] = 1
        initial = set(domain.base.storage.initial)
        if packed:
            # Scan ordinals in the original sorted order. Avoid two boxed
            # sets proportional to the full prefix outside the CP window.
            include = window.union(sid.ordinal for sid in initial)
            objects = (packed.object(i) for i in c.keys if c.slots[i] and
                       (i in include or before[i] and
                        (c.persistent[i] or any(not before[j] for j in c.readers(i)))))
        else:
            objects = domain.base.storage.objects.values()
        lifetimes = Counter()
        for obj in objects:
            i = None if obj.id in initial else domain.ordinal(obj.acquire)
            if obj.id.domain != "device" or i is not None and i not in window and not before[i]:
                continue
            if obj.persistent:
                lifetimes[obj.id.device, i if i in window else None, ()] += obj.size
                continue
            release = {j for j in map(domain.ordinal, obj.release or (obj.acquire,)) if not before[j]}
            if release:
                last = () if release - window else tuple(sorted(release))
                lifetimes[obj.id.device, i if i in window else None, last] += obj.size
        for (rank, i, last), amount in lifetimes.items():
            reserve(rank, begin.get(i, 0), last, amount)
        for (_, _, capacity), items in usage.items():
            if capacity is not None:
                intervals, demands = zip(*items)
                m.add_cumulative(intervals, demands, capacity)
    delay = {pair: m.new_bool_var(f"gate{pair}") for pair in sorted(gates)}
    sync = list(delay.values())
    for i in keys:
        for p in sorted(deps[i] & window):
            m.add(finish[p] <= begin[i])
            m.add(execution[p] < execution[i])
            if c.rank[i] == c.rank[p]:
                same = m.new_bool_var("")
                m.add(lane[i] == lane[p]).only_enforce_if(same)
                sync.append(1 - same)
    for (a, b), use in delay.items():
        m.add(finish[a] <= begin[b]).only_enforce_if(use)
        m.add(execution[a] < execution[b]).only_enforce_if(use)

    # A host queue determines every projected stream order. Include its
    # movable/fixed adjacencies as well as swaps between movable launches.
    def projection(prior):
        frozen, local = {}, array("I")
        for thread, row in prior.queues.items():
            ids = array("I", map(domain.index.__getitem__, row)) if domain.index else memoryview(row).cast("I")
            lo, hi = prefix[thread], len(ids) - suffix[thread]
            anchors = array("I", (i for i in ids[lo:hi] if i not in window))
            frozen[thread] = ids[:lo], anchors, ids[hi:]
            local.extend(ids[lo:hi])
        return frozen, local

    context = None
    for prior in seen:
        if set(prior.gates) - gates != fixed or any((i, prior.lanes[i]) not in select for i in keys):
            continue
        local = schedule.indices[start:stop]
        if domain.multiqueue:
            assigned = owners if prior is schedule else domain.owners(prior)
            if any(assigned[i] not in choices for i, choices in submitters.items()):
                continue
            if prior is not schedule and any(
                    (assigned[i], prior.lanes[i]) != (owners[i], schedule.lanes[i])
                    for i in domain.ids if i not in window):
                continue
            local = prior.indices[start:stop]
            if [i for i in local if i not in window] != list(outside) or not window <= set(local):
                continue
        elif prior is not schedule:
            if any(v != schedule.lanes[i] for i, v in enumerate(prior.lanes) if i not in window):
                continue
            if context is None:
                prefix = Counter(domain.threads[c.rank[i]] for i in schedule.indices[:start])
                suffix = Counter(domain.threads[c.rank[i]] for i in schedule.indices[stop:])
                context, _ = projection(schedule)
            frozen, local = projection(prior)
            if frozen != context:
                continue
        changed = [select[i, prior.lanes[i]].Not() for i in keys]
        changed.extend(use.Not() if pair in prior.gates else use for pair, use in delay.items())
        changed.extend(~options[assigned[i]] for i, options in submitters.items())
        last = {}
        for i in local:
            tags = (assigned[i], (c.rank[i], prior.lanes[i])) if domain.multiqueue else (thread_at(i),)
            for tag in tags:
                p = last.get(tag)
                if p is not None and (p in window or i in window):
                    reverse = m.new_bool_var("")
                    m.add(point[i] < point[p]).only_enforce_if(reverse)
                    changed.append(reverse)
                last[tag] = i
        m.add_bool_or(changed)
    ordered = [point[i] for i in outside if i in point]
    for a, b in zip(ordered, ordered[1:]):
        m.add(a <= b)

    exit_time = m.new_int_var(0, bound, "maximum")
    m.add_max_equality(exit_time, list(finish.values()))
    m.minimize(exit_time)
    candidate = None
    for objective in ("finish", "synchronization"):
        with holding("cp.solve", 16_777_216, ordinary=domain.base.packed is None):
            solver = cp.CpSolver()
            solver.parameters.num_workers = 1
            solver.parameters.random_seed = SEED
            solver.parameters.max_deterministic_time = limit
            status = solver.solve(m)
        info["calls"].append((objective, solver.status_name(status)))
        if status == cp.MODEL_INVALID:
            raise InputError("solver_model", f"window[{start}:{stop}]", m.validate())
        if status not in (cp.OPTIMAL, cp.FEASIBLE):
            break
        local = sorted(keys, key=lambda i: (solver.value(point[i]), domain.group.get(i, (i,))[0]))
        order = merge(solver, local)
        lanes = bytearray(schedule.lanes)
        for i in keys:
            lanes[i] = solver.value(lane[i])
        active = {pair for pair, use in delay.items() if solver.boolean_value(use)}
        for i, choices in submitters.items():
            owners[i] = next(q for q, use in choices.items() if solver.boolean_value(use))
        candidate = domain.make(order, lanes, active | fixed, owners=owners)
        info["proxy_ns"] = solver.value(exit_time)
        if objective == "finish":
            info["proxy_lower_ns"] = int(solver.best_objective_bound)
        if status != cp.OPTIMAL or remaining <= 1 or objective != "finish":
            break
        m.add(exit_time == info["proxy_ns"])
        m.minimize(sum(sync))
    return candidate, info
