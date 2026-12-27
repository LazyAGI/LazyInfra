"""First-use and materialization contracts for the physical allocator."""
from collections import defaultdict

from ..common.contracts import FrozenRecord, require


class Fetch(FrozenRecord):
    command: object
    reader: object
    trigger: object
    demand: tuple
    mode: str
    target: tuple
    group: object
    serial: object


def fetches(instructions, rank_order, policy):
    """Use the first local reader, excluding the requested value from its fallback waits."""
    arrivals = defaultdict(set)
    targets, automatic = {}, {}
    for reader in rank_order:
        if instructions[reader].kind != "compute":
            continue
        for p in instructions[reader].predecessors:
            end = instructions[p]
            if p.rank != reader.rank or p.purpose != "complete" or end.attrs.get("protocol") not in ("Expand", "H2D"):
                continue
            command = next(src for src in end.predecessors if src.purpose == "submit")
            if command not in automatic:
                spec = dict(fetch_for=reader, arrival=p, target=end.allocate,
                            known=not instructions[command].attrs.get("bitmap"))
                spec.update(policy.get("fetches", {}).get(command, {}))
                automatic[command] = spec
    for k in rank_order:
        spec = dict(automatic.get(k, {}))
        spec.update(instructions[k].attrs.get("schedule", {}))
        if "fetch_for" in spec and (not spec.get("scheduled") or "movement" in policy):
            reader = spec["fetch_for"]
            require(reader in rank_order, "fetch", k, reader)
            arrivals[reader].add(spec.get("arrival", k))
            targets[k] = spec
    if not targets:
        return ()
    # The caller may supply the numbered first-use list explicitly.
    order = policy.get("readers", {}).get(rank_order[0].rank)
    if order is None:
        order = [k for k in rank_order if k not in targets and instructions[k].kind == "compute"]
    result = []
    on_demand = policy.get("movement") == "demand"
    for command, spec in targets.items():
        reader = spec["fetch_for"]
        require(reader in order, "fetch", command, reader)
        t = instructions[command]
        i = order.index(reader)
        distance = 0 if on_demand else spec.get("distance", policy.get("distance", i))
        require(type(distance) is int and distance >= 0, "distance", command, distance)
        position = spec.get("position", policy.get("fetch_position", "reader" if distance else "entry"))
        require(position in ("entry", "reader"), "position", command, position)
        prefetch = not on_demand and spec.get("known", True) and spec.get("switch", True)
        entry = prefetch and position == "entry"
        trigger = order[i-distance] if prefetch and not entry and 0 < distance <= i else None
        demand = tuple(s for s in instructions[reader].requires if s.instruction not in arrivals[reader])
        mode = "device" if on_demand else spec.get("trigger", "host" if entry else "device")
        require(mode in ("device", "host"), "trigger", command, mode)
        result.append(Fetch(command, reader, trigger, demand, mode,
                            spec.get("target", t.allocate), t.attrs.get("group"), t.attrs.get("serial")))
    return tuple(result)
