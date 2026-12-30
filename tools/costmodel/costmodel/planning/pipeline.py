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


def fetches(domain, rank_order):
    """Use the first local reader, excluding the requested value from its fallback waits."""
    c, keys, policy = domain.columns, domain.keys, domain.policy
    arrivals = defaultdict(set)
    targets, automatic = {}, {}
    for i in rank_order:
        if c.kind[i] != "compute":
            continue
        for p in c.deps(i):
            if c.rank[p] != c.rank[i] or keys[p].purpose != "complete":
                continue
            if c.handle.attribute(p, "protocol") not in ("Expand", "H2D"):
                continue
            submit = next(src for src in c.deps(p) if keys[src].purpose == "submit")
            command = keys[submit]
            if command not in automatic:
                spec = dict(fetch_for=keys[i], arrival=keys[p], target=c.handle.field(p, "allocate"),
                            known=not c.handle.attribute(submit, "bitmap"))
                spec.update(policy.get("fetches", {}).get(command, {}))
                automatic[command] = spec
    for i in rank_order:
        k = keys[i]
        spec = dict(automatic.get(k, {}))
        spec.update(c.handle.attribute(i, "schedule") or {})
        if "fetch_for" not in spec:
            continue
        for flag in ("scheduled", "known", "switch"):
            require(type(spec.get(flag, False)) is bool, "fetch", (k, flag), spec.get(flag))
        if not spec.get("scheduled") or "movement" in policy:
            arrivals[spec["fetch_for"]].add(spec.get("arrival", k))
            targets[k] = spec
    if not targets:
        return ()
    # The caller may supply the numbered first-use list explicitly.
    rank = c.rank[rank_order[0]]
    readers = policy.get("readers", {}).get(rank)
    order = readers if readers is not None else [
        keys[i] for i in rank_order if c.kind[i] == "compute" and keys[i] not in targets]
    require(isinstance(order, (tuple, list)), "fetch", ("readers", rank))
    positions = {k: i for i, k in enumerate(order)}
    if readers is not None:
        require(len(positions) == len(order) and positions.keys().isdisjoint(targets)
                and positions.keys() <= set(map(keys.__getitem__, rank_order)), "fetch", ("readers", rank))
    movement = policy.get("movement", "auto")
    require(movement in ("auto", "prefetch", "demand"), "movement", "schedule", movement)
    result = []
    on_demand = movement == "demand"
    for command, spec in targets.items():
        reader = spec["fetch_for"]
        require(reader in positions, "fetch", command, reader)
        command_row = c.index[command]
        i = positions[reader]
        distance = 0 if on_demand else spec.get("distance", policy.get("distance", i))
        require(type(distance) is int and distance >= 0, "distance", command, distance)
        position = spec.get("position", policy.get("fetch_position", "reader" if distance else "entry"))
        require(position in ("entry", "reader"), "position", command, position)
        prefetch = not on_demand and spec.get("known", True) and spec.get("switch", True)
        entry = prefetch and position == "entry"
        trigger = order[i-distance] if prefetch and not entry and 0 < distance <= i else None
        required = c.handle.field(c.index[reader], "requires")
        demand = tuple(s for s in required if s.instruction not in arrivals[reader])
        mode = "device" if on_demand else spec.get("trigger", "host" if entry else "device")
        require(mode in ("device", "host"), "trigger", command, mode)
        attrs = c.handle.policy(command_row)
        target = spec["target"] if "target" in spec else c.handle.field(command_row, "allocate")
        result.append(Fetch(command, reader, trigger, demand, mode, target, attrs.get("group"), attrs.get("serial")))
    return tuple(result)
