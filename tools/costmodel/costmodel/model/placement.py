"""Local tensor, storage and communication demands for symmetric, counted workloads."""
from collections import defaultdict
from math import comb, prod

from .operators.optimizer import norm_work
from .precision import BITS, PrecisionCompiler, layout, validate_policy


def _ceil(n, d):
    return (n+d-1)//d


def _tensor(ref, values, ep):
    if ref.value_id in values:
        return values[ref.value_id]
    spec = ref.spec
    shape = spec.shape
    if spec.parameter and spec.parameter.category == "routed":
        shape = (shape[0] // ep, *shape[1:])
    return dict(shape=shape, dtype=spec.dtype.lower(), id=ref.value_id, weight=bool(spec.parameter))


def _compute(compiler, values, node, role, phase, policy, ep, meta, caps):
    inputs = {}
    extra = 0
    for key, ref in node.inputs.items():
        if not hasattr(ref, "spec"):
            continue
        if ref.spec.dtype.lower() not in BITS:
            extra += prod(ref.spec.shape) * (8 if ref.spec.dtype == "int64" else 4)
        else:
            port = {"weights": "w", "keys": "k", "compressed": "global_kv"}.get(key.name, str(key))
            inputs[port] = _tensor(ref, values, ep)
    output = node.outputs.entries[0][1]
    shape = output.spec.shape
    domain = node.domain.dims
    if caps["lookup"]:
        # Sparse table reads and scatter writes touch the referenced rows only.
        if "table" in inputs:
            inputs["table"] = dict(inputs["table"], shape=shape)
        else:
            shape = (domain["refs"],domain["width"])
    if caps["scan"]:
        groups = meta[f"global_groups.{node.attrs['layer']}"]
        key = inputs["k"]
        if meta["cp"] > 1:
            rule = compiler.resolve("index.keys",phase,dict(output="bf16"))
            key = dict(key, dtype=rule["output"]["format"], encoding=rule["output"])
        inputs["k"] = dict(key,shape=(groups,key["shape"][1]))
    if caps["sparse"] and "global_kv" in inputs and meta["cp"] > 1:
        gathered = compiler.resolve("compressed.kv", phase, dict(output="bf16"))["output"]
        groups = meta["attention"][caps["ratio"]]["groups"]
        inputs["global_kv"] = dict(inputs["global_kv"], shape=(groups, meta["head_width"]),
                                   dtype=gathered["format"], encoding=gathered)
    cost = node.work.flops if "pairs" in domain else node.work.flops or sum(node.work.counts.values())
    matrix = "k" in domain and "n" in domain
    if caps["routed"] and not caps["combine"]:
        rows, padded = meta["experts"]["assignments"], meta["experts"]["padded"]
        if matrix:
            cost = cost * padded // rows
        if len(shape) == 3 and phase == "dw":
            shape = (shape[0] // ep, *shape[1:])
        elif len(shape) == 2 and shape[0] == rows:
            shape = (padded, shape[1])
    compute = policy["precision"] if matrix else "fp32"
    if caps["score"]:
        compute = policy["router_precision"]
    if caps["head"]:
        compute = policy["output_forward_precision" if phase == "forward" else "output_precision"]
    if caps["index"] or caps["sparse"]:
        compute = "bf16"
    if caps["scan"]:
        cost = 2*domain["scanned"]*domain["d"]
    if policy["attention_padding"] and caps["sparse"] and domain["pairs"]:
        slots = _ceil(meta["attention"][caps["ratio"]]["slots"], meta["cp"])
        cost = cost * slots * meta["heads"] // domain["pairs"]
    if caps["sparse"]:
        cost += node.work.counts.get("rotary", 0)
    if caps["ce"] and policy["joint_ce"] and "x" in inputs:
        extra += layout(inputs["x"]["shape"], inputs["x"]["dtype"])["bytes"]
    dtype = policy["gradient_dtype"] if phase == "dw" else "bf16"
    alias = caps["view"] and not node.attrs.get("strides")
    if alias:
        dtype = next(iter(inputs.values()))["dtype"]
    if caps["head"] and phase == "forward":
        dtype = policy["output_precision"]
    if caps["score"] or caps["ce"] or (caps["combine"] and policy["moe_output_in_fp32"]):
        dtype = "fp32"
    defaults = dict(compute=compute, output=dtype, native_inputs=not matrix and compute != "bf16")
    result = compiler.compile(role, phase, inputs, shape, cost, defaults=defaults, matrix=matrix,
                              output_id=output.value_id, extra_bytes=extra)
    values[output.value_id] = result["output"]
    if alias:
        result["ops"] = []
        result["audit"]["bytes"] = 0
    if phase == "dw" and result["output"]["dtype"] != policy["gradient_dtype"]:
        correction = compiler.convert(role + ".dw.accumulate", phase, result["output"], policy["gradient_dtype"])
        result["ops"].extend(correction["ops"])
        result["accumulation"] = correction["audit"]
    return result


def _routes(rows, ep, node, protocol, experts, choices):
    if ep == 1:
        return ()
    if protocol == "assignment":
        return (("", ep, 1, rows * choices),)

    def destinations(groups):
        all_routes = comb(experts, choices)
        misses = comb(experts - experts//groups, choices)
        return _ceil(rows * groups * (all_routes - misses), all_routes)

    if protocol == "rank" or ep <= node or node == 1:
        return (("", ep, 1, destinations(ep)),)
    if ep % node:
        raise ValueError("node EP protocol requires full equal-sized nodes")
    nodes = ep // node
    return ((".node", nodes, node, destinations(nodes)), (".local", node, 1, destinations(ep)))


def _matrix(compiler, role, shape, iterations, shards):
    """Distribute whole matrices over their owners, preserving reduction dimensions."""
    a, b = sorted(shape[-2:])
    matrices = prod(shape[:-2])
    for name, (m, k, n) in (("gram", (a, b, a)), ("gram_square", (a, a, a)), ("left", (a, a, b))):
        inputs = dict(x=dict(shape=(matrices, m, k), dtype="fp32"), w=dict(shape=(matrices, k, n), dtype="fp32"))
        result = compiler.compile(role + ".muon." + name, "optimizer", inputs, (matrices, m, n),
                                  2*m*k*n*matrices, matrix=True)
        for op in result["ops"]:
            for key in ("bytes", "flops"):
                op[key] = _ceil(op[key]*iterations, shards)
        result["audit"].update(iterations=iterations, owner_count=shards,
                               flops=sum(op["flops"] for op in result["ops"] if "conversion" not in op))
        yield result


def _storage():
    return dict.fromkeys(("parameter_bytes", "gradient_bytes", "optimizer_bytes", "host_bytes",
                          "activation_bytes", "forward_workspace_bytes", "backward_workspace_bytes",
                          "optimizer_workspace_bytes", "retained_weight_bytes", "prefetch_bytes",
                          "replay_bytes", "forward_expanded_bytes", "backward_expanded_bytes",
                          "gradient_bucket_bytes"), 0)


def place(builder, task, template, counts):
    train, policy = task["placement"], task["policy"]
    frozen_vision = task["model"].get("vision_frozen", True)
    meta = builder.metadata
    structure = template.metadata["structure"]
    depth = structure["num_hidden_layers"]
    chunk = depth // (train["pp"] * train["vpp"])
    cp, ep, rows = meta["cp"], train["ep"], meta["tokens"]
    ranks, hidden = meta["replicas"], structure["hidden_size"]
    meta.update(heads=structure["heads"], head_width=structure["head_width"])
    placements, precision, transfers = {}, {}, defaultdict(list)
    storage = {i: _storage() for i in range(-1, depth + 1)}
    compiler = PrecisionCompiler(policy["precision_policy"])
    values, replay_values, owners, buckets = {}, {}, {}, defaultdict(list)
    boundaries, pairs, attention = defaultdict(list), defaultdict(list), {}
    calls = []
    grad_width = BITS[policy["gradient_dtype"]]//8

    def assign(key, layer, phase, role, replay=False):
        region = min(max(0, layer), depth - 1) // chunk
        placements[key] = dict(layer=layer, pp=region % train["pp"], vpp=region // train["pp"],
                               role=role, phase=phase, replay=replay)
        boundaries[layer, phase].append(key)

    def move(key, name, domain, kind, size, group, stride=1, timing="after", **extra):
        if size and group > 1:
            transfers[key].append(dict(name=name, domain=domain, collective=kind, bytes=size,
                                       group_size=group, stride=stride, timing=timing, cp_size=cp, **extra))

    def packet(key, name, domain, kind, shape, group, codec, stride=1, timing="after", metadata=0,
               source="bf16", cached=False, **attrs):
        phase = placements[key]["phase"]
        piece = (_ceil(shape[0], group), *shape[1:])
        result = compiler.transfer(name, phase, dict(shape=shape, dtype=source),
                                   defaults=dict(communication=codec, output=source),
                                   send_shape=() if cached else piece if kind == "all_gather" else shape,
                                   receive_shape=piece if kind == "reduce_scatter" else shape)
        calls.append((name, phase, result["audit"]["inputs"]))
        record = precision.setdefault(key, dict(ops=[]))
        record.setdefault("messages", []).append(result["audit"])
        workspace = phase + "_workspace_bytes"
        memory = storage[placements[key]["layer"]]
        memory[workspace] = max(memory.get(workspace, 0), result["workspace_bytes"])
        if cached:
            record.setdefault("gather", []).extend(result["after"])
        else:
            move(key, name, domain, kind, result["wire_bytes"] + metadata, group, stride, timing,
                 encoding=result["audit"]["wire"]["encoding"], before=result["before"], after=result["after"], **attrs)
        return result

    for node in builder.calls:
        if node.phase not in ("forward", "backward"):
            continue
        base = builder.calls[node.forward.index] if node.forward is not None else node
        caps = template.metadata["regions"][base.id]
        layer, role = caps["layer"], caps["role"]
        phase = meta.get("precision_gradients", {}).get(node.id, node.phase)
        if node.phase == "backward" and not any(hasattr(v, "spec") and v.spec.parameter
                                                for _, v in base.inputs.items()):
            phase = "backward"
            role = caps["grad"]
        replay = node.phase == "forward" and 0 <= layer < depth and (
            policy["recompute"] == "full" or policy["recompute"] == "selective" and caps["attention"])
        if policy["index_cache"] and caps["index"]:
            replay = False
        assign(node.id, layer, node.phase, role, replay)
        if caps["sparse"] or caps["scan"]:
            attention.setdefault((layer,node.phase,caps["scan"]),node.id)
        if caps["pair"] and policy["expert_gate_up"]:
            pairs[layer,phase].append(node.id)
        for _, value in node.inputs.items():
            if not hasattr(value, "spec") or not value.spec.parameter:
                continue
            ref = value.spec.parameter
            if ref.name not in owners:
                owners[ref.name] = role, caps["visual"]
                group = {"routed": "expert", "engram": "engram"}.get(ref.category, "dense")
                buckets[layer, group].append(ref)
                if group != "engram":
                    default = policy["expert_weight_comm" if group == "expert" else "weight_comm"]
                    for target, direction in ((values, "forward"), (replay_values, "backward")):
                        rule = compiler.resolve(group + ".weights", direction, dict(output="bf16", communication=default))
                        target[value.value_id] = dict(_tensor(value, {}, ep), dtype=rule["output"]["format"])
        mem = storage[layer]
        source = values if node.phase == "forward" else replay_values
        result = _compute(compiler, source, node, role, phase, policy, ep, meta, caps)
        mem["activation_bytes"] += result["cache_bytes"]
        mem["retained_weight_bytes"] += result["weight_cache_bytes"]
        calls.append((role, phase, result["audit"]["inputs"]))
        workspace = node.phase + "_workspace_bytes"
        mem[workspace] = max(mem[workspace], result["workspace_bytes"])
        precision[node.id] = result
        if node.phase == "forward":
            output_id = result["output"]["id"]
            if replay:
                result["recompute"] = _compute(compiler, replay_values, node, role, "recompute", policy, ep, meta, caps)
                mem["backward_workspace_bytes"] = max(mem["backward_workspace_bytes"],
                                                      result["recompute"]["workspace_bytes"])
            else:
                replay_values[output_id] = result["output"]
        elif caps["ce"]:
            amount = layout(result["output"]["shape"], result["output"]["dtype"])["bytes"]
            if policy["joint_ce"]:
                amount += 6*meta["supervised"]*hidden
            mem[workspace] = max(mem[workspace],amount)
        if caps["dispatch"] and node.phase == "forward":
            if policy["hybrid_ep_metadata"]:
                slots = _ceil(rows, 16)*16
                move(node.id, "expert.token_max", "ep", "all_reduce", 8, ep, reduction="max", dtype="int64")
                move(node.id, "expert.routing_map", "ep", "all_gather", slots*structure["experts"]*ep, ep, dtype="bool")
            elif policy["dynamic_ep"]:
                move(node.id, "expert.counts", "ep", "all_to_all", 4*structure["experts"], ep)
        if caps["dispatch"] or caps["combine"]:
            dispatch = caps["dispatch"]
            backward = node.phase == "backward"
            if backward and not dispatch and not node.inputs.get("gates"):
                continue
            name = ("expert.dispatch" if dispatch else "expert.combine") + (".grad" if backward else "")
            routes = _routes(rows, ep, train["gpus_per_node"], policy["ep_protocol"],
                             structure["experts"], structure["choices"])
            for suffix, group, stride, vectors in (routes if dispatch or backward else reversed(routes)):
                codec = policy["ep_dispatch"] if dispatch and not backward else "bf16"
                overhead = 8*meta["experts"]["assignments"] if dispatch and not backward else 0
                wire = packet(node.id, name+suffix, "ep", "all_to_all", (vectors, hidden), group, codec, stride,
                              "after" if dispatch != backward else "before", overhead)
                if dispatch and not backward:
                    for target in (values, replay_values):
                        target[output_id] = dict(target[output_id], dtype=wire["output"]["dtype"],
                                                 encoding=wire["output"]["encoding"])
        if node.phase == "forward" and not caps["view"]:
            stored = replay_values[output_id]
            size = layout(stored["shape"], stored["dtype"], stored["encoding"])["bytes"]
            mem["replay_bytes" if replay else "activation_bytes"] += size

    for first, second in pairs.values():
        _join(precision[first], precision[second])
        precision[second]["fused_into"] = first
        if "recompute" in precision[first]:
            _join(precision[first]["recompute"], precision[second]["recompute"])
    updates = {node.inputs["weight"].spec.parameter.name: node.id for node in builder.calls
               if node.phase == "update" and node.inputs.get("weight")}

    payload = dict(shape=(rows,structure["streams"],hidden),dtype="bf16")
    meta["pipeline"] = {phase:compiler.transfer("pipeline",phase,payload) for phase in ("forward","backward")}
    calls.extend(("pipeline",phase,()) for phase in meta["pipeline"])
    meta.update(placement=placements, precision=precision, storage=storage, transfers=transfers,
                pipeline_bytes=2*rows*structure["streams"]*hidden)
    initial = {n.outputs["done"].state: n.id for n in builder.calls if n.phase == "initialize"}
    aggregates = meta["aggregation"]
    owned = [0] * train["pp"]
    packets = [policy["expert_packet_cache_bytes"]] * train["pp"]
    for (layer, group), refs in reversed(tuple(buckets.items())):
        forward = boundaries[layer, "forward"][0]
        backward = boundaries[layer, "backward"][0]
        last = boundaries[layer, "backward"][-1]
        mem = storage[layer]
        expert = group == "expert"
        stride = ep if expert else 1
        participants = ranks // stride
        sparse = group == "engram"
        shards = policy["engram_shards" if sparse else "expert_fsdp" if expert else "fsdp"]
        owners_count = participants if policy["optimizer_shard"] and not sparse else shards
        accumulate = not sparse and policy[group + "_grad_accum"] and (
            expert or policy["dense_grad_scope"] == "all" or 0 <= layer < depth)
        count = active = trainable = matrix_elements = 0
        for ref in refs:
            name = ref.name
            role, visual = owners[name]
            elements = prod(ref.shape) // stride
            count += elements
            inactive = visual and not meta["patches"]
            active += 0 if inactive else elements
            full = _ceil(ref.shape[0], shards)*ref.shape[1] if sparse else _ceil(elements, shards)
            host = sparse and policy["engram_offload"] == "full"
            mem["host_bytes" if host else "parameter_bytes"] += 2*full
            if ref.frozen:
                continue
            key = updates[name]
            opts = builder.calls[key.index].attrs["group"]
            muon = "shape" in opts
            state_bytes = 8 if muon else 12
            local = _ceil(elements, owners_count)
            if sparse:
                maximum = max(shape[f"refs.{layer}"] for shape in counts)
                unique = min(full, maximum * train["wave_count"] * ref.shape[1] * (ranks//shards))
                local = full
            else:
                unique = elements if accumulate else full
            offload = sparse and policy["engram_offload"] != "none"
            grad_bytes = unique * grad_width + (8*(unique // ref.shape[1]) if sparse else 0)
            mem["host_bytes" if offload else "gradient_bytes"] += grad_bytes
            mem["host_bytes" if offload else "optimizer_bytes"] += local*state_bytes
            if inactive:
                meta.setdefault("inactive", []).append(key)
                continue
            trainable += elements
            owned[placements[forward]["pp"]] += (unique if sparse else elements) * stride
            if sparse:
                local = unique
            assign(key, layer, "optimizer", role)
            shape = (local // ref.shape[1], ref.shape[1]) if sparse else (local,)
            name = ("engram" if sparse else role) + (".momentum" if muon else ".adamw")
            ops = [dict(name=name, shape=shape,
                        inputs=("fp32", policy["gradient_dtype"]), output_encoding={"format": "bf16"},
                        flops=(8 if muon else 16)*local, bytes=(2*state_bytes+grad_width+2)*local, dtype="fp32")]
            precision[key] = dict(ops=[dict(ops[0], host=True)] if offload else ops, matrices=[],
                                  audit=dict(ops[0], phase="optimizer", output_shape=shape, host=offload))
            if muon:
                shape = (ref.shape[0]//stride, *ref.shape[1:]) if expert else ref.shape
                matrix_elements += elements
                a, b = sorted(shape[-2:])
                mem["optimizer_workspace_bytes"] = max(mem["optimizer_workspace_bytes"], 4*(a*b+a*a))
                for result in _matrix(compiler, role, shape, opts["iterations"], owners_count):
                    ops.extend(result["ops"])
                    audit = result["audit"]
                    precision[key]["matrices"].append(audit)
                    calls.append((audit["name"], audit["phase"], audit["inputs"]))

            if not sparse and train["wave_count"] > 1 and (accumulate or shards == 1):
                precision[last]["ops"].append(_accumulate(role, elements, policy["gradient_dtype"]))

        mem.setdefault("parameter_groups", {})[group] = dict(elements=count, trainable=trainable, shards=shards)
        if sparse:
            references = meta[f"refs.{layer}"]
            width = structure["table_width"]
            touched = unique // width if trainable else 0
            mem["parameter_groups"][group].update(references=references, touched_rows=touched, owner_rows=full//width)
            move(forward, "engram.request", "dp", "all_to_all", references*8, shards, timing="before")
            if policy["engram_offload"] == "full":
                move(forward, "engram.ids", "host", "p2p", references*8, 2, timing="before", direction="D2H")
                packet(forward, "engram.rows", "host", "p2p", (references,width), 2,
                       policy["engram_row_comm"], timing="before", direction="H2D")
            packet(forward, "engram.reply", "dp", "all_to_all", (references,width), shards,
                   policy["engram_row_comm"], timing="before")
            if trainable:
                sync = aggregates[refs[0].name]
                assign(sync, layer, "sync", "engram.replicas")
                fmt = policy["gradient_dtype"]
                packet(last, "engram.grad", "dp", "all_to_all", (references,width), shards, fmt,
                       metadata=8*references, source=fmt)
                packet(sync, "engram.replicas", "dp", "all_reduce", (touched,width), ranks//shards, fmt,
                       stride=shards, metadata=8*touched, source=fmt)
                if offload:
                    packet(last, "engram.grad.offload", "host", "p2p", (references,width), 2, fmt,
                           metadata=8*references, source=fmt, direction="D2H")
                    if policy["engram_offload"] == "optimizer":
                        move(key, "engram.refresh", "host", "p2p", 2*touched*width, 2, direction="H2D")
            continue
        domain = "edp" if expert else "dp"
        codec = policy["expert_weight_comm" if expert else "weight_comm"]
        gradient = policy["expert_gradient_comm" if expert else "gradient_comm"]
        retained = depth - policy["keep_" + group + "_layers"] <= layer < depth
        if shards > 1 and active:
            if retained and not expert and policy["dense_across"]:
                forward = initial[refs[0].name]
                assign(forward, layer, "setup", group + ".weights")
            width = structure["intermediate"] if expert else 1
            shape = (active//width, width) if expert else (active,)
            name = group + ".weights"
            fetch = packet(forward, name, domain, "all_gather", shape, shards, codec, stride, "before", prefetch=True)
            expanded = layout(shape, fetch["output"]["dtype"], fetch["output"]["encoding"])["bytes"]
            if retained:
                mem["retained_weight_bytes"] += expanded
            else:
                mem["forward_expanded_bytes"] += expanded
                mem["prefetch_bytes"] += fetch["wire_bytes"]
                rank = placements[forward]["pp"]
                rule = compiler.resolve(name, "backward", dict(communication=codec))["communication"]
                wire = layout(shape, rule["format"], rule)
                cached = expert and wire == fetch["audit"]["wire"] and packets[rank] >= wire["bytes"]
                if cached:
                    packets[rank] -= wire["bytes"]
                    mem["retained_weight_bytes"] += wire["bytes"]
                if trainable and (layer != -1 or meta["patches"] and not frozen_vision):
                    result = packet(backward, name, domain, "all_gather", shape, shards, codec, stride, "before",
                                    cached=cached, prefetch=True)
                    value = result["output"]
                    mem["backward_expanded_bytes"] += layout(shape, value["dtype"], value["encoding"])["bytes"]
        if trainable:
            owner = next(ref.name for ref in refs if ref.name in updates)
            sync = aggregates[owner]
            assign(sync, layer, "sync", group + ".gradients")
            if shards > 1:
                key = sync if accumulate else last
                packet(key, group + ".gradients", domain, "reduce_scatter", (trainable,), shards, gradient,
                       stride, source=policy["gradient_dtype"])
                if not accumulate:
                    mem["gradient_bucket_bytes"] += trainable*grad_width
                    if train["wave_count"] > 1:
                        amount = _ceil(trainable, shards)
                        precision[key]["ops"].append(_accumulate(group+".gradients", amount, policy["gradient_dtype"]))
            replicas = participants//shards
            collective = "reduce_scatter" if policy["optimizer_shard"] else "all_reduce"
            move(sync, group+".gradients", domain, collective, layout((_ceil(trainable, shards),), gradient)["bytes"],
                 replicas, stride*shards)
            if matrix_elements:
                for direction, timing in (("assemble", "before"), ("scatter", "after")):
                    move(updates[owner], group+".muon."+direction, domain, "all_to_all",
                         2*_ceil(matrix_elements, owners_count), owners_count, stride, timing)
            if policy["optimizer_shard"]:
                move(updates[owner], group+".publish", domain, "all_gather", 2*_ceil(trainable,shards),
                     replicas, stride*shards)

    # Each gradient element contributes once, independently of optimizer state replication.
    norm = next(n for n in builder.calls if n.traits.get("norm_owners"))
    assign(norm.id, 0, "barrier", norm.op)
    size = norm.traits["reduce_bytes"]
    precision[norm.id] = dict(ops=[
        dict(name=norm.op, shape=(n,), dtype="fp32", flops=sum(norm_work(n).counts.values()),
             bytes=n*grad_width+size)
        for n in (_ceil(elements, ranks) for elements in owned)])
    move(norm.id, norm.op+".reduce", "global", "all_reduce", size, train["world_size"])
    shared = set()
    for layer, (ratio, kv, index, candidate) in enumerate(template.metadata["sources"]):
        forward = attention[layer, "forward", False]
        backward = attention[layer, "backward", False]
        if cp > 1:
            size = 2*meta["halo"]*structure["head_width"]*train["micro_batch_size"]
            move(forward, "window.halo", "cp", "p2p", size, 2, timing="before")
            move(backward, "window.halo.grad", "cp", "p2p", size, 2)
        if not ratio:
            continue
        groups = meta[f"global_groups.{index}"]
        width = structure["index_width"]
        latent = template.metadata["index_projection"] == "latent"
        key_width = width if latent else width*structure["index_heads"]
        key_dtype = compiler.resolve("index.k", "forward", dict(output="bf16"))["output"]["format"]
        key_bytes = layout((groups,key_width),key_dtype)["bytes"]
        for name, source, size in (("kv", kv, 2*groups*structure["head_width"]),
                                   ("index", index, 4*rows*structure["topk"]),
                                   ("index.keys", kv if latent else index, key_bytes),
                                   ("candidate", candidate, 4*rows*structure["blocks"])):
            if source is None or (name == "index.keys" and layer != index):
                continue
            origin = attention[source, "forward", False]
            src, dst = placements[origin]["pp"], placements[forward]["pp"]
            if (source, name, dst) in shared:
                continue
            shared.add((source, name, dst))
            if name == "kv" and cp > 1:
                shape = groups, structure["head_width"]
                packet(forward, "compressed.kv", "cp", "all_gather", shape, cp, "bf16", timing="before")
                packet(backward, "compressed.dkv", "cp", "reduce_scatter", shape, cp, "bf16")
            if name == "index.keys" and cp > 1:
                packet(attention[layer,"forward",True], name, "cp", "all_gather", (groups, key_width),
                       cp, "bf16", timing="before")
            if src != dst:
                stride = abs(src-dst)*ranks
                amount = _ceil(size, cp) if name in ("kv", "index.keys") else size
                move(origin, name+".send", "pp", "p2p", amount, 2, stride, source=src, destination=dst, replay=False,
                     target_pp_rank=dst, target_layer=layer)
                if name == "kv":
                    move(backward, "kv.grad", "pp", "p2p", amount, 2, stride, source=dst, destination=src,
                         target_pp_rank=src, target_layer=source)
    total = meta["vision_total_rows"]
    if total:
        replicas = meta["replicas"] // cp
        local_rows = meta["merged"] * cp
        products = 1 if frozen_vision else 3
        meta["group_flops"] = (total - local_rows)*2*products*structure["vision_width"]*hidden*replicas
        for phase in ("forward",) if frozen_vision else ("forward", "backward"):
            name = "vision.features" if phase == "forward" else "vision.features.grad"
            packet(boundaries[-1, phase][-1], name, "cp", "all_reduce", (total, hidden), cp, "bf16")
    # Decode scratch expires before gradient reduction consumes the bucket.
    for mem in storage.values():
        mem["forward_workspace_bytes"] += mem["forward_expanded_bytes"]
        mem["backward_workspace_bytes"] = (mem["backward_expanded_bytes"] + mem["replay_bytes"]
            + max(mem["backward_workspace_bytes"], mem["gradient_bucket_bytes"]))
        mem["workspace_bytes"] = max(mem[k+"_workspace_bytes"] for k in ("forward", "backward", "optimizer"))
    validate_policy(policy["precision_policy"], calls)


def _accumulate(role, elements, dtype):
    return dict(name=role + ".add_previous", dtype="fp32", inputs=(dtype, dtype), output_encoding={"format": dtype},
                shape=(elements,), flops=elements, bytes=BITS[dtype]//8*elements, after_first_wave=True)


def _join(first, second):
    """Two homogeneous projections share a single packed physical launch."""
    left, right = first["audit"], second["audit"]
    if any(left[key] != right[key] for key in ("compute", "output", "accumulate", "output_shape")):
        raise ValueError("incompatible paired projection formats")
    op, = (item for item in first["ops"] if "conversion" not in item)
    other, = (item for item in second["ops"] if "conversion" not in item)
    left["name"] = op["name"] = "expert.gate_up"
    op["shape"] = (*op["shape"][:-1], 2 * op["shape"][-1])
    for key in ("flops", "bytes"):
        op[key] += other[key]
        left[key] = op[key]
    second["ops"].remove(other)
