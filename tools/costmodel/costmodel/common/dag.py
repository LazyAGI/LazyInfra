"""Fixed-duration tasks with per-lane FIFO order and explicit completion edges."""

from collections import defaultdict, deque
from dataclasses import dataclass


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
