"""Queries over the static IR. No liveness or time assumptions."""

from costmodel.ir.contracts import require


def backward_reads(ir):
    activations = {}
    for pid, phase in ir["phases"].items():
        if phase["period"] == "Forward" or phase["name"].startswith(("GatherWeight.", "SendWeight.")):
            continue
        refs = dict.fromkeys(a["ref"] for a in phase["reads"])
        refs.update(dict.fromkeys(phase["aliases"].values()))
        for ref in refs:
            value = ir["values"][ref]
            origin = value["producer"]
            if origin == "input" or origin.endswith("/Forward"):
                activations.setdefault(ref, []).append(pid)
    return activations


def saved_capacity(ir, refs):
    storages = {ir["values"][ref]["storage"] for ref in refs}
    return sum(ir["storage"][sid]["capacity"] for sid in storages)


def check_recovery(ir, required, available, replay, *, versions=None, rng=(), restored_specs=None):
    """Validate a proposed region against actual values and versions, including communication."""
    values = ir["values"]
    phases = ir["phases"]
    versions = versions or {}
    ready = set(available)
    visiting = set()
    restored = set()
    require(ready <= values.keys(), "unknown available value")
    require(set(replay) <= phases.keys(), "unknown replay phase")
    for ref, spec in (restored_specs or {}).items():
        require(ref in ready, f"{ref}: restored value unavailable")
        for key in ("shape", "local", "dtype", "layout", "stage", "version"):
            expected = values[ref][key]
            actual = spec.get(key)
            if key in ("shape", "local"):
                expected = list(expected)
                actual = list(actual or ())
            require(actual == expected, f"{ref}: incompatible restored {key}")

    def visit(ref):
        require(ref in values, f"unknown value {ref}")
        v = values[ref]
        owner = v.get("parameter", ref)
        require(
            versions.get(ref, v["version"]) == v["version"]
            and versions.get(owner, v["version"]) == v["version"],
            f"stale version of {ref}",
        )
        if ref in ready:
            return
        pid = v["producer"]
        require(pid in replay, f"{ref} has no recovery source ({pid})")
        require(pid not in visiting, f"recovery cycle at {pid}")
        phase = phases[pid]
        require(
            phase["name"] in ("Forward", "Recompute")
            or phase["name"].startswith(("GatherWeight.", "SendWeight.")),
            "not a forward materialization",
        )
        node = ir["nodes"].get(phase["owner"], {})
        require(not node.get("requires_rng") or pid in rng, f"{pid}: RNG state required")
        visiting.add(pid)
        for key in phase["dependencies"]:
            visit(key)
        visiting.remove(pid)
        ready.update(w["ref"] for w in phase["writes"])
        ready.update(phase["aliases"])
        require(ref in ready, "missing replay result")
        restored.add(pid)

    for key in required:
        visit(key)
    return sorted(restored)
