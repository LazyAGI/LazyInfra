"""One-step, fixed-duration dependency simulation with optional exact DAG elimination.

A lane is a serialized stream. Each additional parent is a completion wait.
Communication occupies the caller's specified lane for the supplied service.
There is no implicit contention, routing, hidden work or inter-step steady state.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from hashlib import sha256
import json

from ..common.contracts import Failure, InstructionId
from ..common.units import NS_PER_MS
from ..evaluation.steady import steps
from ..planning.exchange import ExchangePlans
from ..planning.executable import PlanCompiler
from ..planning.ir import BasePlan, InstructionTemplate, RankIR, complete
from ..planning.schedule import Device, Schedule, StreamSpec
from ..planning.storage_plan import StoragePlan
from ..simulation.simulator import ReplaySequence, Simulator
from .stage_services import bind, query_key, services


@dataclass(frozen=True)
class Node:
    rank: int
    lane: int
    parents: tuple
    ns: int
    request: tuple = ()


def graph(tasks, durations, requests):
    nodes, tails = {}, {}
    for task in tasks:
        name, rank, lane = task["id"], task["rank"], task.get("lane", 0)
        if not isinstance(name, str) or not name or name in nodes:
            raise ValueError(("invalid or duplicate id", name))
        if any(type(x) is not int or x < 0 for x in (rank, lane)):
            raise ValueError(("rank/lane", name))
        deps = task.get("parents", ())
        if isinstance(deps, str):
            raise ValueError((name, "expected a collection of parent ids"))
        previous = tails.get((rank, lane))
        parents = set(deps)
        if previous is not None:
            parents.add(previous)
        nodes[name] = Node(rank, lane, tuple(sorted(parents)), durations[name], requests.get(name, ()))
        tails[rank, lane] = name
    if not nodes:
        raise ValueError("empty graph")
    children = defaultdict(list)
    pending = {}
    for name, node in nodes.items():
        pending[name] = len(node.parents)
        for p in node.parents:
            if p not in nodes:
                raise ValueError((name, "missing parent", p))
            children[p].append(name)
    ready = deque(k for k, count in pending.items() if not count)
    ordered = {}
    while ready:
        name = ready.popleft()
        ordered[name] = nodes[name]
        for child in children.get(name, ()):
            pending[child] -= 1
            if not pending[child]:
                ready.append(child)
    if len(ordered) != len(nodes):
        raise ValueError(("dependency cycle", [k for k in pending if pending[k]][:8]))
    return ordered, [k for k in ordered if k not in children]


def full_times(nodes, terminals):
    starts, ends, predecessor = {}, {}, {}
    for name, node in nodes.items():
        last = max(node.parents, key=ends.get, default=None)
        starts[name] = ends[last] if last else 0
        ends[name] = starts[name] + node.ns
        predecessor[name] = last
    path = []
    cursor = max(terminals, key=ends.get)
    while cursor is not None:
        path.append(cursor)
        cursor = predecessor[cursor]
    path.reverse()
    return starts, ends, path


def anchors(nodes, cross):
    """Select by topology alone, before computing any critical path."""
    keep = set()
    if cross:
        for index in (0, len(cross)//2, len(cross)-1):
            keep.update(cross[index])
    # Include both sides of the largest joins, plus a spread of service calls.
    for name in sorted(nodes, key=lambda k:-len(nodes[k].parents))[:2]:
        ps = nodes[name].parents
        if len(ps) > 1:
            keep.update((name, ps[0], ps[-1]))
    work = [k for k, v in nodes.items() if v.request] or list(nodes)
    for i in range(5):
        keep.add(work[i*(len(work)-1)//4])
    return keep


def reduce_graph(nodes, terminals, keep):
    """Eliminate all non-anchors over max-plus, retaining every incoming alternative.

    Each frontier entry is a last anchor (None for origin) and the maximum
    interior service sum on any path since that anchor. Only paths sharing
    the same start and finish can dominate one another at a fixed duration.
    """
    out, frontier = {}, {}
    terminal_set = set(terminals)
    terminal_gaps = {}
    lane = max(n.lane for n in nodes.values()) + 1
    index = 0

    def delays(gaps, rank):
        nonlocal lane, index
        parents = []
        for anchor, gap in gaps.items():
            if not gap and anchor is not None:
                parents.append(anchor)
                continue
            if not gap:
                continue
            while f"__delay_{index}" in nodes:
                index += 1
            label = f"__delay_{index}"
            preds = () if anchor is None else (anchor,)
            out[label] = Node(rank, lane, preds, gap)
            parents.append(label)
            lane += 1
            index += 1
        return tuple(parents)

    for name, node in nodes.items():
        arrive = {} if node.parents else {None:0}
        for parent in node.parents:
            for origin, delay in frontier[parent].items():
                arrive[origin] = max(arrive.get(origin, 0), delay)
        if name in keep:
            out[name] = replace(node, parents=delays(arrive, node.rank))
            frontier[name] = {name:0}
        else:
            frontier[name] = {k:v + node.ns for k, v in arrive.items()}
        if name in terminal_set:
            for origin, delay in frontier[name].items():
                terminal_gaps[origin] = max(terminal_gaps.get(origin, 0), delay)
    ends = delays(terminal_gaps, nodes[terminals[0]].rank)
    if not ends:
        raise RuntimeError("empty terminal cut")
    return out, ends


def compile_graph(nodes, terminals, platform, case, graph_hash):
    instructions, keys, queues, streams = defaultdict(list), {}, defaultdict(list), defaultdict(list)
    lanes, capacities = defaultdict(dict), {}
    for i, (name, node) in enumerate(nodes.items()):
        rank = node.rank
        lane = lanes[rank].setdefault(node.lane, len(lanes[rank]))
        key = InstructionId(rank, "forward", None, name, i, None, "original")
        keys[name] = key
        stages = ()
        options = {}
        if node.request:
            device = f"{platform}/{rank}/{lane}"
            query = query_key(platform, *node.request, device)
            stages = (dict(key=query),)
            capacities[device + ".lane_ns"] = 1
        else:
            options["duration_ns"] = node.ns
        t = InstructionTemplate(key, stages=stages,
                                requires=tuple(complete(keys[p]) for p in node.parents),
                                provides=(complete(key),),
                                attrs=dict(schedule={"fixed":lane}, runtime=options))
        instructions[rank].append(t)
        streams[rank, lane].append(key)
        queues[rank].append(key)
    ranks = {r:RankIR(r, seq) for r, seq in instructions.items()}
    training = dict(platform=platform, case=case, terminals=tuple(complete(keys[t]) for t in terminals))
    storage = StoragePlan({}, {}, {}, (), {}, {}, {})
    base = BasePlan("historical_stages", graph_hash, ranks, {}, storage, ExchangePlans((), {}),
                    training, {"tasks":len(nodes)}, tuple(keys.values()))
    devices = {r:Device((StreamSpec(),)*len(lanes[r]), len(seq)) for r, seq in queues.items()}
    schedule = Schedule(base.fingerprint, devices, {}, streams, queues, {s:0 for s in streams})
    plan = PlanCompiler().bind(base, schedule)
    if isinstance(plan, Failure):
        raise ValueError(plan)
    return plan, capacities


def simulate(platform, case, curves, tasks, *, sparse=None):
    """Run a DAG of id/rank/lane/parents and either service+work or duration_ms.

    A curve maps a service name to positive (work, measured_ms) pairs. Parent
    ids can be forward references. Same-lane FIFO follows input list order.
    sparse=True enables exact elimination, False sends every task through the simulator.
    """
    tasks = list(tasks)
    model, strict, curve_hash = services(platform, curves)
    ns, requests, coverage, lookups = bind(tasks, platform, model)
    nodes, terminals = graph(tasks, ns, requests)
    cross = [(p, k) for k, n in nodes.items() for p in n.parents if nodes[p].rank != n.rank]
    if sparse is None:
        sparse = len(nodes) > 96
    graph_rows = [(k, n.rank, n.lane, n.parents, n.ns, n.request) for k, n in nodes.items()]
    payload = json.dumps([platform, case, curve_hash, graph_rows], default=str, separators=(",", ":"))
    graph_hash = sha256(payload.encode()).hexdigest()
    if sparse:
        keep = anchors(nodes, cross)
        reduced, ends = reduce_graph(nodes, terminals, keep)
    else:
        keep = set(nodes)
        reduced, ends = nodes, terminals
    plan, capacities = compile_graph(reduced, ends, platform, case, graph_hash)
    record = Simulator(performance=model, capacity=capacities).run(plan, ReplaySequence())
    if record.status != "COMPLETE":
        raise RuntimeError((case, record.status, record.failure))
    (step,) = steps(record)
    actual_starts = {c.instance.instruction.operation:c.time_ns for c in record.select("start")}
    actual_ends = {c.instance.instruction.operation:c.time_ns for c in record.select("finish")}
    calls = list(record.select("service"))
    if len(calls) != sum(bool(n.request) for n in reduced.values()):
        raise RuntimeError((case, "launch-time lookup coverage"))
    start, end, path = full_times(nodes, terminals)
    if record.endpoints != (end[path[-1]],) or step.end_ns != end[path[-1]]:
        raise RuntimeError((case, "graph endpoint", record.endpoints, end[path[-1]]))
    for k in keep:
        if (actual_starts[k], actual_ends[k]) != (start[k], end[k]):
            raise RuntimeError((case, "simulator/graph mismatch", k))
    return dict(case=case, platform=platform, status=record.status, formal=False,
                d03_status="PENDING", strict=strict, coverage=coverage, lookups=lookups,
                nodes=len(nodes), ranks=len({n.rank for n in nodes.values()}),
                cross_edges=len(cross), edges=sum(len(n.parents) for n in nodes.values()),
                critical_path=path, endpoint_ns=step.end_ns, endpoint_ms=step.end_ns/NS_PER_MS,
                starts_ms={k:v/NS_PER_MS for k, v in start.items()}, ends_ms={k:v/NS_PER_MS for k, v in end.items()},
                events=record.stats["events"], journal_entries=len(record.changes),
                sparse=sparse, anchors=[k for k in nodes if k in keep],
                d08_nodes=len(reduced), d08_services=len(calls), d08_matches_full=True,
                d08_cross_edges=sum(reduced[p].rank != n.rank for n in reduced.values() for p in n.parents),
                graph_sha256=graph_hash, curve_sha256=curve_hash, plan_sha256=plan.fingerprint,
                run_sha256=record.fingerprint)
