"""Read-only cross-checks on serialized IR, independent of operator execution."""

from collections import Counter, defaultdict
from math import prod

from costmodel.ir.contracts import BITS, FLOAT
from costmodel.ir.model import flatten


def check(condition, label):
    if not condition:
        raise AssertionError(label)


def eq(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def audit_model(m):
    known = set(m["inputs"])
    users = defaultdict(list)
    parameters = defaultdict(list)
    for nid, n in m["nodes"].items():
        for k, v in n["inputs"].items():
            if v is not None:
                check(v in known, (nid, k, v))
                users[v].append([nid, k, "spec" if k in n["metadata"] else "port"])
        for k, v in n["params"].items():
            parameters[v].append([nid, k])
        for k, v in (n["outputs"] | n["aux"]).items():
            check(v not in known, nid)
            eq((m["values"][v]["origin"], m["values"][v]["port"]), (nid, k), v)
            known.add(v)
    eq(known, m["values"].keys(), "logical values")
    eq(parameters.keys(), m["parameters"].keys(), "parameters")
    for v in known:
        eq(users[v], m["values"][v]["uses"], v)
    for key, p in m["parameters"].items():
        eq(parameters[key], p["uses"], key)
        eq(prod(p["shape"]), p["numel"], key)
    live = set(flatten(m["outputs"]))
    for n in reversed(m["nodes"].values()):
        check(live.intersection(n["outputs"].values()), ("disconnected node", n["path"]))
        live.update(n["inputs"].values())
    check(set(m["inputs"]) <= live, "unused input")
    return {
        "nodes": len(m["nodes"]),
        "edges": sum(len(v) for v in users.values()),
        "flows": len(m["flows"]),
        "owners": len(parameters),
        "parameters": sum(p["numel"] for p in m["parameters"].values()),
    }


def audit_value(key, v, ir):
    physical = list(v.get("padded", v["shape"]))
    if "padded" in v:
        check(all(x >= y for x, y in zip(physical, v["shape"])), key)
    for g, place in v["layout"].items():
        if place == "P":
            continue
        eq(place[0], "S", key)
        i = int(place[1:])
        physical[i], rem = divmod(physical[i], ir["mesh"][g])
        eq(rem, 0, key)
    eq(physical, list(v["local"]), key)
    if "segments" in v:
        eq(sum(v["segments"]), v["shape"][-1], key)
    bits = BITS[v["dtype"]]
    eq((prod(physical) * bits + 7) // 8, v["bytes"], key)
    store = ir["storage"][v["storage"]]
    eq(store["stage"], v["stage"], key)
    eq(store["version"], v["version"], key)
    eq(len(v["strides"]), len(physical), key)
    check(v["offset"] >= 0 and min(v["strides"], default=0) >= 0, key)
    if v["bytes"]:
        end = 1 + v["offset"] + sum((d - 1) * s for d, s in zip(physical, v["strides"]))
        check(end * bits <= store["capacity"] * 8, ("out of bounds", key))
    if "alias_of" in v:
        src = ir["values"][v["alias_of"]]
        eq((v["storage"], v["dtype"]), (src["storage"], src["dtype"]), key)
    else:
        eq(store["owner"], key, key)
        size = v["bytes"]
        if "/GatherWeight." in v["producer"]:
            size = ir["parameters"][v["parameter"]]["shard"]["payload_bytes"]
        eq(store["capacity"], size, key)


def audit_communication(m, ir, pid, p):
    comm = p.get("communication")
    if not comm:
        if p["owner"] in m["nodes"]:
            check("communication" not in m["nodes"][p["owner"]], (pid, "missing communication status"))
        eq(p["send_bytes"], 0, pid)
        return
    kind = comm["kind"]
    group = comm["group"]
    degree = ir["mesh"][group]
    owner = p["owner"]
    if owner in m["parameters"]:
        role = "weight" if p["name"].startswith(("GatherWeight", "SendWeight.")) else "grad"
        check([role, kind, group, p["period"]] in [list(v) for v in m["communications"]], pid)
    else:
        op = m["nodes"][owner]["op"]
        site = m["nodes"][owner]["communication"]
        eq(group, site["group"], pid)
        if comm["active"]:
            check(kind in site[p["name"]], (pid, "undeclared collective"))
        check(
            op
            in {
                "g",
                "f",
                "NoOp",
                "AllReduce",
                "AllGather",
                "ReduceScatter",
                "SeqShard",
                "CopyTP",
                "CopyETP",
                "ExpertReduce",
                "Dispatch",
                "Combine",
                "GatherHeads",
                "HeadGrad",
                "ContextShard",
                "ContextGather",
                "Ulysses",
                "SendRecv",
            },
            ("implicit communication", op),
        )
    if not comm["active"]:
        eq(
            (
                kind,
                comm["barrier"],
                comm["count"],
                comm["logical_bytes"],
                comm["send_bytes"],
                p["send_bytes"],
            ),
            ("NoOp", False, 0, 0, 0, 0),
            pid,
        )
        if owner in m["nodes"] and op not in ("Dispatch", "Combine"):
            check(
                not p["read_bytes"] and not p["write_bytes"] and not p["compute"] and p["aliases"], pid
            )
        return
    check(degree > 1 and comm["count"] > 0, pid)
    eq(comm["barrier"], kind != "SendRecv", pid)
    eq(comm["source"], [a["ref"] for a in p["reads"]], pid)
    eq(comm["destination"], [a["ref"] for a in p["writes"]], pid)
    x = ir["values"][comm["source"][0]]
    y = ir["values"][comm["destination"][0]]
    start = x["layout"].get(group, "R")
    end = y["layout"].get(group, "R")
    if kind == "AllReduce":
        eq((start, end, x["bytes"]), ("P", "R", y["bytes"]), pid)
    elif kind == "ReduceScatter":
        check(start == "P" and end.startswith("S"), pid)
    elif kind == "AllGather":
        check(start.startswith("S") and end == "R", pid)
    elif kind == "SendRecv":
        check(x["stage"] != y["stage"], pid)
    else:
        eq(kind, "AllToAll", pid)
    size = comm["logical_bytes"]
    if kind in ("ReduceScatter", "AllReduce"):
        elems = prod(x["local"])
        if owner in m["parameters"] and kind == "ReduceScatter":
            elems = prod(y["local"]) * degree
            eq(p.get("comm_scratch_bytes", 0), size - x["bytes"], pid)
        eq(p["compute"].get("CUDA.fp32", 0), elems - elems // degree, pid)
    if kind != "AllToAll":
        payload = max(x["bytes"], y["bytes"])
        if owner in m["parameters"] and kind in ("AllGather", "ReduceScatter"):
            shard = x if kind == "AllGather" else y
            payload = shard["bytes"] * degree
            eq(p["write_bytes"] if kind == "AllGather" else p["read_bytes"], payload, pid)
        eq(size, payload, pid)
    else:
        if op == "Dispatch":
            moved = (
                p["writes"]
                if p["name"] in ("Forward", "Recompute")
                else [a for a in p["reads"] if a["port"] != "Route"]
            )
            eq(size, sum(a["bytes"] for a in moved), pid)
        elif op == "Combine":
            eq(size, x["bytes"] if p["name"] in ("Forward", "Recompute") else y["bytes"], pid)
        else:
            eq(size, x["bytes"], pid)
    send = size if kind == "SendRecv" else size - size // degree
    send *= comm["count"] * (2 if kind == "AllReduce" else 1)
    eq((p["send_bytes"], comm["receive_bytes"], comm["send_bytes"]), (send, send, send), pid)


def audit_phase(m, ir, pid, p, known, uses):
    deps = set()
    for mode in ("read", "write"):
        total = 0
        for a in p[mode + "s"]:
            ref = a["ref"]
            v = ir["values"][ref]
            if mode == "read":
                check(ref in known, (pid, ref))
                deps.add(ref)
                uses[ref].append([pid, a["port"], mode])
            else:
                check(ref not in known, ("duplicate producer", pid, ref))
                eq(v["producer"], pid, ref)
                known.add(ref)
            if a["region"] == "full":
                eq(a["elements"], prod(v["local"]), pid)
            check(a["elements"] >= 0 and a["count"] > 0, pid)
            size = (a["elements"] * BITS[v["dtype"]] + 7) // 8
            padding = a.get("padding_bytes", 0)
            if padding:
                check(padding > 0 and p["owner"] in m["parameters"], pid)
                eq(p["communication"]["kind"], "AllGather" if mode == "write" else "ReduceScatter", pid)
            eq(a["bytes"], size * a["count"] + padding, (pid, a["port"]))
            total += a["bytes"]
        eq(p[mode + "_bytes"], total, pid)
    for dst, src in p["aliases"].items():
        check(src in known and dst not in known, pid)
        eq(ir["values"][dst]["producer"], pid, dst)
        eq(ir["values"][dst]["alias_of"], src, dst)
        known.add(dst)
        deps.add(src)
    eq(sorted(deps), p["dependencies"], pid)
    check(p["workspace"] >= 0 and all(type(v) is int and v >= 0 for v in p["compute"].values()), pid)
    for label in p["compute"]:
        check(label.split(".")[0] in ("TensorCore", "CUDA", "Special"), pid)
    audit_communication(m, ir, pid, p)
    if p["name"] == "GradSum":
        eq(len(p["writes"]), 1, pid)
        grads = [ir["values"][a["ref"]] for a in p["reads"] + p["writes"]]
        for g in grads:
            eq(g["gradient_of"], p["owner"], pid)
            for k in ("shape", "local", "layout", "dtype", "stage"):
                eq(g[k], grads[0][k], pid)
        eq(sum(p["compute"].values()), (len(grads) - 2) * prod(grads[0]["local"]), pid)


def audit_op(m, ir, key, n):
    node = ir["nodes"][key]
    eq(node["op"], n["op"], key)
    phases = [ir["phases"][pid] for pid in node["phases"] if not pid.endswith("/Recompute")]
    if "autograd" in m:
        logical = m["autograd"]["nodes"][key]
        eq(list(node["need"]), logical["need"], (key, "logical gradient targets"))
        eq(list(node["dy"]), logical["dy"], (key, "logical input gradients"))
        eq([p["name"] for p in phases[1:]], list(logical["phases"]), (key, "backward phases"))
        for phase in phases[1:]:
            deps = []
            for ref in phase["dependencies"]:
                value = ir["values"][ref]
                if "gradient_of" not in value:
                    deps.append(value.get("parameter", value.get("replay_of", ref)))
            expected_reads = logical["phases"][phase["name"]]["forward_reads"]
            eq(set(deps), set(expected_reads), (key, phase["name"], "forward reads"))
    if key + "/Recompute" in ir["phases"]:
        replay = ir["phases"][key + "/Recompute"]
        for field in ("compute", "read_bytes", "write_bytes", "send_bytes", "workspace"):
            eq(replay[field], phases[0][field], (key, field))
        for a in replay["reads"]:
            if a["port"] not in n["params"]:
                ref = node["ports"][a["port"]]
                eq(a["ref"], ir["recomputed"].get(ref, ref), key)
        for v in [w["ref"] for w in replay["writes"]] + list(replay["aliases"]):
            original = ir["values"][v]["replay_of"]
            eq(ir["recomputed"][original], v, key)
            for field in ("shape", "layout", "local", "dtype"):
                eq(ir["values"][v][field], ir["values"][original][field], key)
    eq(phases[0]["name"], "Forward", key)
    check(all(p["owner"] == key for p in phases), key)
    for slot, src in (n["inputs"] | n["outputs"]).items():
        eq(node["ports"][slot], src, key)
    for slot, pid in n["params"].items():
        operand = ir["values"][node["ports"][slot]]
        eq((operand["parameter"], operand["stage"]), (pid, node["stage"]), key)
    fwd = phases[0]
    consumed = {a["ref"] for a in fwd["reads"]} | set(fwd["aliases"].values())
    expected = {
        node["ports"][k] for k, v in (n["inputs"] | n["params"]).items() if v and k not in n["metadata"]
    }
    eq(consumed, expected, (key, n["op"], "forward inputs"))
    produced = {a["ref"] for a in fwd["writes"]} | set(fwd["aliases"])
    eq(produced, {v for v in (n["outputs"] | n["aux"]).values() if v in ir["values"]}, key)
    check(bool(node["need"]) == bool(phases[1:]), key)
    if phases[1:]:
        check(not ("Backward" in [p["name"] for p in phases] and len(phases) > 2), key)
        sources = n["inputs"] | n["params"]
        written = []
        incoming = set()
        for p in phases[1:]:
            for v in [a["ref"] for a in p["writes"]] + list(p["aliases"]):
                written.append(ir["values"][v]["gradient_of"])
            for ref in p["dependencies"]:
                v = ir["values"][ref]
                if "gradient_of" in v:
                    incoming.add(v["gradient_of"])
                    eq(ir["gradients"][v["gradient_of"]], ref, key)
                else:
                    if "parameter" in v:
                        check(v["parameter"] in n["params"].values(), (key, "foreign weight", ref))
                    else:
                        original = v.get("replay_of", ref)
                        check(original in node["ports"].values(), (key, "foreign data", ref))
                        eq(ref, ir["recomputed"].get(original, original), key)
        eq(Counter(written), Counter(sources[k] for k in node["need"]), key)
        eq(incoming, {n["outputs"][k[1:]] for k in node["dy"]}, key)
        valid = {s for k in node["dy"] for s in n["grad_routes"][k[1:]]}
        check(set(node["need"]) <= valid, key)
    from tests.work_check import check_work

    check_work(n, node, phases, ir)


def audit_gradients(m, ir):
    """Compare the two reachability sets on logical value IDs to the emitted gradients."""
    train = ir["training"]
    stop = set(train.get("stop", ()))
    forward = defaultdict(set)
    reverse = defaultdict(set)
    for n in m["nodes"].values():
        ports = n["inputs"] | n["params"]
        for out, keys in n["grad_routes"].items():
            target = n["outputs"][out]
            for slot in keys:
                source = ports[slot]
                forward[source].add(target)
                reverse[target].add(source)

    def reach(graph, roots):
        result = set()
        pending = list(roots)
        while pending:
            ref = pending.pop()
            if ref not in result and ref not in stop:
                result.add(ref)
                pending.extend(graph.get(ref, ()))
        return result

    roots = (m["parameters"].keys() - set(train.get("freeze", ()))) | {
        "@" + key for key in train.get("inputs", ())
    }
    targets = {
        v
        for key in train.get("targets", m["outputs"])
        for v in flatten(m["outputs"][key])
        if m["values"][v]["dtype"] in FLOAT
    }
    live = reach(forward, roots) & reach(reverse, targets)
    eq(set(ir["gradients"]), live, "gradient coverage")
    for pid, param in ir["parameters"].items():
        eq(param["needs_gradient"], pid in live, pid)
        if pid not in live:
            eq(param["optimizer_partition_elements"], 0, pid)
    for nid, node in m["nodes"].items():
        actual = ir["nodes"][nid]
        slots = node["inputs"] | node["params"]
        outputs = {k for k, v in node["outputs"].items() if v in live}
        needed = {key for k in outputs for key in node["grad_routes"][k] if slots[key] in live}
        eq(set(actual["dy"]), {"d" + k for k in outputs}, nid)
        eq(set(actual["need"]), needed, nid)


def audit(m, ir):
    eq(m["nodes"].keys(), ir["nodes"].keys(), "node coverage")
    vals = ir["values"]
    audit_gradients(m, ir)
    known = set()
    for key, v in vals.items():
        audit_value(key, v, ir)
        if v["producer"] in ("parameter", "input", "seed"):
            known.add(key)
        if key in m["values"]:
            logical = m["values"][key]
            eq((tuple(v["shape"]), v["dtype"]), (tuple(logical["shape"]), logical["dtype"]), key)
        if "gradient_of" in v:
            target = v["gradient_of"]
            if target in m["values"]:
                eq(tuple(v["shape"]), tuple(m["values"][target]["shape"]), key)
            else:
                eq(v["dtype"], "fp32", key)
                if not any(v["layout"].get(g, "R").startswith("S") for g in ("dp", "fsdp", "gtp_remat")):
                    eq(tuple(v["shape"]), tuple(m["parameters"][target]["shape"]), key)
    uses = defaultdict(list)
    totals = Counter()
    work = Counter()
    for pid, p in ir["phases"].items():
        audit_phase(m, ir, pid, p, known, uses)
        for k in ("read_bytes", "write_bytes", "send_bytes"):
            totals[k] += p[k]
        work.update(p["compute"])
    eq(known, vals.keys(), "missing producers")
    sites = defaultdict(list)
    for pid, p in ir["phases"].items():
        if p["owner"] in m["parameters"] and p.get("communication", {}).get("active"):
            c = p["communication"]
            role = "weight" if p["name"].startswith(("GatherWeight", "SendWeight.")) else "grad"
            sites[role, c["kind"], c["group"], p["period"]].append(pid)
    policies = {(row["role"], row["kind"], row["group"], row["period"]): row for row in ir["policies"]}
    eq(set(policies), set(map(tuple, m["communications"])), "policy coverage")
    for policy, row in policies.items():
        ids = sites[policy]
        eq(row["sites"], ids, policy)
        eq(row["active"], bool(ids), policy)
        eq(row["count"], len(ids), policy)
        for key in ("read_bytes", "write_bytes"):
            eq(row[key], sum(ir["phases"][pid][key] for pid in ids), policy)
        eq(row["reduce_ops"], sum(sum(ir["phases"][pid]["compute"].values()) for pid in ids), policy)
        eq(row["send_bytes"], sum(ir["phases"][pid]["send_bytes"] for pid in ids), policy)
        eq(row["barrier"], any(ir["phases"][pid]["communication"]["barrier"] for pid in ids), policy)
    for k, v in vals.items():
        eq([u for u in v["uses"] if u[2] == "read"], uses[k], k)
    for k, n in m["nodes"].items():
        audit_op(m, ir, k, n)
    for target, ref in ir["gradients"].items():
        eq(vals[ref]["gradient_of"], target, target)
        if target in m["parameters"] or target in m["inputs"]:
            check("P" not in vals[ref]["layout"].values(), ("incomplete gradient", target))
    audit_shards(m, ir)
    audit_weights(m, ir)
    summary = ir["summary"]
    eq(sum(summary["send_bytes_by_group"].values()), totals["send_bytes"], "group traffic")
    for k, v in totals.items():
        eq(summary[k], v, k)
        eq(summary["forward"][k] + summary["recompute"][k] + summary["backward"][k], v, (k, "direction"))
    eq(
        summary["forward"]["phases"] + summary["recompute"]["phases"] + summary["backward"]["phases"],
        len(ir["phases"]),
        "directions",
    )
    eq(
        summary["resident_weight_bytes"],
        sum(vals[k]["bytes"] for k in ir["parameters"]),
        "resident weights",
    )
    saved = defaultdict(set)
    for ref, v in vals.items():
        if v["producer"] == "input" or v["producer"].endswith("/Forward"):
            for pid, _, role in v["uses"]:
                if role in ("read", "alias") and not pid.endswith("/Forward"):
                    saved[ref].add(pid)
    eq({k: set(s) for k, s in ir["backward_reads"].items()}, dict(saved), "backward activations")
    allocations = {vals[ref]["storage"] for ref in saved}
    eq(
        summary["saved_candidate_bytes"],
        sum(ir["storage"][sid]["capacity"] for sid in allocations),
        "unique saved capacity",
    )
    eq(summary["compute"], dict(work), "work sums")
    eq(
        ir["summary"]["parameters"],
        sum(p["numel"] for p in m["parameters"].values()),
        "parameter identity",
    )
    return {
        "nodes": len(m["nodes"]),
        "phases": len(ir["phases"]),
        "values": len(vals),
        "storage": len(ir["storage"]),
        "gradient_targets": len(ir["gradients"]),
        "estimated_phases": sum("estimate" in p for p in ir["phases"].values()),
    }


def audit_shards(m, ir):
    """Check owner storage and rank counts without calling the compiler partition rules."""
    mesh = ir["mesh"]
    groups = ir["groups"]
    coords = groups["coordinates"]
    degree = max(mesh["gtp"] // mesh["tp"], mesh["fsdp"])
    eq(mesh["gtp"], mesh["tp"] * mesh["gtp_remat"], "GTP")
    eq(
        groups["world_size"],
        mesh["tp"] * mesh["dp"] * mesh["cp"] * mesh["ep"] * mesh["pp"],
        "device count",
    )
    eq(prod(coords[g]["degree"] for g in groups["data_axes"]), mesh["dp"] * mesh["ep"], "batch split")
    if degree > 1:
        eq(mesh["replica"] * degree, mesh["dp"], "replicas")
        check("dp" not in coords, "double DP")
    for key in m["inputs"]:
        if m["values"][key]["batch"]:
            value = ir["values"][key]
            for g in groups["data_axes"]:
                if mesh[g] > 1:
                    eq(value["layout"].get(g), "S0", (key, g))
    exclusions = ir["training"].get("unsharded", [])
    for pid, p in ir["parameters"].items():
        owner = m["parameters"][pid]
        axis = owner["remat_axis"]
        disabled = pid in exclusions or "*" in exclusions
        group = None
        if mesh["zero"] == 3:
            group = "dp"
        elif not disabled and mesh["gtp_remat"] > 1 and axis is not None:
            group = "gtp_remat"
        elif not disabled and mesh["fsdp"] > 1:
            group = "fsdp"
        shard = p["shard"]
        eq(shard["group"], group, pid)
        local = list(shard["operand"])
        divisor = mesh[group] if group else 1
        eq(shard["degree"], divisor, pid)
        if group == "gtp_remat":
            block = max(1, mesh["gtp_alignment"])
            if not mesh["gtp_alignment"]:
                eq(local[axis] % divisor, 0, pid)
            local[axis] = -(-local[axis] // (block * divisor)) * block
        elif group:
            local = [-(-prod(local) // divisor)]
        eq(list(shard["local"]), local, pid)
        eq(list(ir["values"][pid]["local"]), local, pid)
        grad = pid in ir["gradients"]
        eq(p["needs_gradient"], grad, pid)
        if grad:
            grad_elems = prod(local)
            if mesh["zero"] == 2:
                grad_elems = -(-grad_elems // mesh["dp"])
            eq(p["resident_gradient_bytes"], grad_elems * 4, pid)
            if degree > 1 and not group:
                sync = ir["phases"][pid + "/Sync." + groups["restore_axis"]]
                eq(sync["communication"]["kind"], "AllReduce", pid)
        elems = prod(local) if grad else 0
        if mesh["zero"] in (1, 2):
            elems = -(-elems // mesh["dp"])
        eq(p["optimizer_bytes"], elems * 8, pid)


def audit_weights(m, ir):
    vals = ir["values"]
    params = ir["parameters"]
    uses = defaultdict(lambda: defaultdict(set))
    counts = defaultdict(Counter)
    recovered = defaultdict(set)
    nreads = defaultdict(Counter)
    traffic = defaultdict(Counter)
    epochs = defaultdict(dict)
    retained_ids = ir["training"].get("retain_forward", [])
    released_ids = ir["training"].get("release_after_recompute", [])
    for site, phase in ir["phases"].items():
        owner = phase["owner"]
        if owner not in m["nodes"]:
            continue
        node = m["nodes"][owner]
        layer = ir["nodes"][owner]["layer"]
        for a in phase["reads"]:
            pid = node["params"].get(a["port"])
            if pid is None:
                continue
            v = vals[a["ref"]]
            eq(v["parameter"], pid, site)
            eq(v["version"], m["parameters"][pid]["version"], site)
            eq(v["stage"], ir["nodes"][owner]["stage"], site)
            eq(list(v["local"]), list(params[pid]["shard"]["operand"]), site)
            uses[layer][phase["period"]].add(pid)
            period = phase["period"]
            counts[pid][period] += 1
            nreads[pid][period] += a["count"]
            traffic[pid][period] += a["bytes"]
            if params[pid]["shard"]["group"]:
                source = a["ref"]
                if source in params[pid]["copies"]:
                    source = ir["phases"][v["producer"]]["dependencies"][0]
                check(source != pid, site)
                recovered[pid].add(source)
                if pid in retained_ids or "*" in retained_ids:
                    key = None
                elif pid in released_ids or "*" in released_ids:
                    key = (layer, period)
                else:
                    key = (layer, period == "Forward")
                eq(epochs[pid].setdefault(key, source), source, (site, "redundant restore"))
    eq(set(uses), set(ir["weight_usage"]), "weight scopes")
    peak = 0
    retained = set()
    for layer, sets in uses.items():
        row = ir["weight_usage"][layer]
        for k in ("forward", "recompute", "backward"):
            eq(row[k + "_weights"], sorted(sets[k.title()]), (layer, k))
        reverse = sets["Recompute"] | sets["Backward"]
        eq(row["required_weights"], sorted(reverse), layer)
        for direction, needed in (("forward", sets["Forward"]), ("reverse", reverse)):
            size = 0
            for pid in needed:
                shard = params[pid]["shard"]
                if not shard["group"]:
                    continue
                available = ir["training"].get("retain_forward", [])
                if pid in available or "*" in available:
                    retained.add(pid)
                    continue
                size += vals[pid]["bytes"] * ir["mesh"][shard["group"]]
            eq(size, row[direction + "_buffer_bytes"], layer)
            peak = max(peak, size)
    total = 0
    for pid, p in params.items():
        eq(p["read_sites"], dict(counts[pid]), pid)
        eq(p["read_counts"], dict(nreads[pid]), pid)
        eq(p["read_bytes"], dict(traffic[pid]), pid)
        eq(len(epochs[pid]), len(p["restorations"]), (pid, "restoration lifetimes"))
        group = p["shard"]["group"]
        if group:
            degree = ir["mesh"][group]
            eq(p["shard"]["payload_bytes"], vals[pid]["bytes"] * degree, pid)
            eq(set(p["restorations"]), recovered[pid], pid)
            for ref in p["restorations"]:
                ag = ir["phases"][vals[ref]["producer"]]
                eq(ag["dependencies"], [pid], (pid, "prefetch independence"))
                eq(ag["communication"]["kind"], "AllGather", pid)
                eq(ag["communication"]["group"], group, pid)
                total += 1
            if p["needs_gradient"]:
                sync = ir["phases"][pid + "/Sync." + group]
                eq(sync["communication"]["kind"], "ReduceScatter", pid)
                eq(vals[sync["dependencies"][0]]["gradient_of"], pid, pid)
                eq(vals[ir["gradients"][pid]]["local"], vals[pid]["local"], pid)
                if group != "dp" and ir["mesh"]["replica"] > 1:
                    replica = ir["phases"][pid + "/Sync.replica"]
                    eq(replica["dependencies"], [sync["writes"][0]["ref"]], pid)
    s = ir["summary"]
    eq(total, s["weight_gathers"], "gather count")
    eq(
        s["resident_gradient_bytes"],
        sum(vals[ir["gradients"][p]]["bytes"] for p in params if p in ir["gradients"]),
        "gradient capacity",
    )
    eq(s["slot_bytes"], peak, "largest weight set")
    eq(s["double_buffer_bytes"], peak * 2, "two shared slots")
    eq(s["optimizer_bytes"], sum(p["optimizer_bytes"] for p in params.values()), "optimizer slots")
    eq(
        s["retained_weight_bytes"],
        sum(params[p]["shard"]["payload_bytes"] for p in retained),
        "retained",
    )
