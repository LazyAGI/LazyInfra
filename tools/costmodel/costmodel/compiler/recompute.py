"""Replay only selected forward producers of actually required activations."""

from dataclasses import replace

from costmodel.ir.contracts import ports, require


def selected_nodes(model, selectors):
    require(
        isinstance(selectors, list) and all(isinstance(s, str) for s in selectors),
        "recompute expects Flow names, instance paths or node IDs",
    )
    if selectors == ["*"]:
        return set(model["nodes"])
    names = set(selectors)
    chosen = set()
    known = set()
    scopes = set()
    for path, flow in model["flows"].items():
        known.update((path, flow["flow"]))
        if path in names or flow["flow"] in names:
            scopes.add(path)
    for nid, node in model["nodes"].items():
        path = node["path"]
        known.update((path, nid))
        if nid in names or path in names:
            chosen.add(nid)
        while "/" in path:
            path = path.rpartition("/")[0]
            if path in scopes:
                chosen.add(nid)
                break
    require(names <= known, f"unknown recompute selector {names - known}")
    return chosen


def replay(b):
    selectors = b.training.get("recompute", [])
    if selectors == []:
        return {}
    selected = selected_nodes(b.model, selectors)
    rng = b.training.get("replay_rng", [])
    require(
        isinstance(rng, list) and all(isinstance(k, str) and k in b.model["nodes"] for k in rng),
        "replay_rng expects node IDs with reproducible RNG state",
    )
    needed = set()
    for plan in b.plans.values():
        for phase in plan["backward"]:
            for access in ports(phase.reads):
                if access.when and access.count and access.ref in plan["refs"]:
                    ref = plan["refs"][access.ref]
                    if ref in b.model["values"]:
                        needed.add(ref)
    live = set()
    for nid in reversed(b.model["nodes"]):
        if nid not in selected:
            continue
        fwd = b.phases[nid + "/Forward"]
        outputs = {w["ref"] for w in fwd["writes"]} | fwd["aliases"].keys()
        if needed.intersection(outputs):
            live.add(nid)
            needed.update(fwd["dependencies"])

    restored = {}
    for nid, node in b.model["nodes"].items():
        if nid not in live:
            continue
        require(
            not b.nodes[nid].get("requires_rng") or nid in rng,
            f"{nid}: RNG state required for recompute",
        )
        plan = b.plans[nid]
        refs = {k: restored.get(ref, ref) for k, ref in plan["refs"].items()}
        for port, vid in (node["outputs"] | node["aux"]).items():
            if vid in b.values:
                new = "re." + vid
                restored[vid] = new
                b.specs[new] = b.specs[vid]
                refs[port] = new
        b.emit(nid, replace(plan["forward"], name="Recompute"), refs)
        for vid in (node["outputs"] | node["aux"]).values():
            if vid in restored:
                b.values[restored[vid]]["replay_of"] = vid
    return restored
