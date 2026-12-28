"""Local tensor, storage and communication demands for symmetric, counted workloads."""
from collections import defaultdict
from dataclasses import replace
from math import comb, prod

from ..common.contracts import InputError, check, count, require, validate, validate_fields as fields
from ..common.encoding import byte_size
from .operators.optimizer import norm_work
from .precision import BITS, PrecisionCompiler, conversion_cost, layout, validate_policy, workspace_peak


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


def _compute(compiler, values, node, role, phase, policy, ep, meta, caps, reduction=None):
    inputs, refs = {}, {}
    extra = 0
    for key, ref in node.inputs.items():
        if not hasattr(ref, "spec"):
            continue
        if ref.spec.dtype.lower() not in BITS:
            extra += byte_size(ref.spec.shape, ref.spec.dtype)
        else:
            port = {"weights": "w", "keys": "k", "compressed": "global_kv"}.get(key.name, str(key))
            inputs[port] = _tensor(ref, values, ep)
            refs[port] = ref
    output = node.outputs.entries[0][1]
    shape = output.spec.shape
    domain = node.domain.dims
    if caps["lookup"]:
        # Sparse table reads and scatter writes touch the referenced rows only.
        if "table" in inputs:
            inputs["table"] = dict(inputs["table"], shape=shape)
        else:
            shape = (domain["refs"],domain["width"])
    shared_reads = {}
    def gather(port, name, shape):
        inputs[port] = dict(inputs[port], shape=shape)
        if meta["cp"] > 1:
            encoding = compiler.resolve(name, phase, dict(output="bf16"))["output"]
            inputs[port].update(dtype=encoding["format"], encoding=encoding)
        if prod(shape):
            shared_reads[refs[port].value_id] = name, inputs[port]

    if caps["scan"]:
        gather("k", "index.keys", (meta[f"global_groups.{node.attrs['layer']}"], inputs["k"]["shape"][1]))
    if caps["sparse"] and "global_kv" in inputs and meta["cp"] > 1:
        gather("global_kv", "compressed.kv", (meta["attention"][caps["ratio"]]["groups"], meta["head_width"]))
    cost = node.work.flops if "pairs" in domain else node.work.flops or sum(node.work.counts.values())
    # A query shard contributes to the entire gathered KV bank. Sum all
    # contributions on the source stage before returning the local CP slice.
    if caps["sparse"] and node.attrs.get("target") == "compressed" and meta["cp"] > 1:
        shape = inputs["global_kv"]["shape"]
    elif reduction:
        shape = reduction
        require(all(tuple(t["shape"]) == shape for t in inputs.values()), "gradient_shape", node.id, pending=True)
        cost = (len(inputs)-1) * prod(shape)
    matrix = "k" in domain and "n" in domain
    if caps["routed"] and not caps["combine"]:
        rows, padded = meta["experts"]["assignments"], meta["experts"]["padded"]
        if matrix:
            cost = cost * padded // rows
        if len(shape) == 3 and phase == "dw":
            shape = (shape[0] // ep, *shape[1:])
        elif len(shape) == 2 and shape[0] == rows:
            shape = (padded, shape[1])
    if caps["view"] and not node.attrs.get("strides"):
        port, source = next(iter(inputs.items()))
        result = compiler.convert(role, phase, dict(source, shape=shape), source.get("encoding", source["dtype"]),
                                  output_id=output.value_id)
        audit = result["audit"]
        audit.update(bytes=0, flops=0, inputs={port: audit["inputs"]["value"]})
        values[output.value_id] = result["output"]
        return dict(result, spans=[], alias=True)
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
    compute = policy["precision"] if matrix else "fp32"
    if caps["score"]:
        compute = policy["router_precision"]
    if caps["head"]:
        compute = policy["output_forward_precision" if phase == "forward" else "output_precision"]
        if phase == "forward":
            dtype = policy["output_precision"]
    if caps["index"] or caps["sparse"]:
        compute = "bf16"
    if caps["score"] or caps["ce"] or (caps["combine"] and policy["moe_output_in_fp32"]):
        dtype = "fp32"
    defaults = dict(compute=compute, output=dtype, native_inputs=not matrix and compute != "bf16")
    auxiliary = {aux.value_id: byte_size(aux.spec.shape, aux.spec.dtype)
                 for _, aux in node.outputs.entries[1:] if hasattr(aux, "spec")}
    floating = output.spec.dtype.lower() in BITS
    fixed_bytes = 0 if floating else byte_size(shape, output.spec.dtype)
    # Integer indices bypass the floating epilogue, including its default quantization.
    result = compiler.compile(role, phase, inputs, shape if floating else (0,), cost, defaults=defaults,
                              matrix=matrix, op_shape=shape, output_id=output.value_id,
                              extra_bytes=extra + fixed_bytes + sum(auxiliary.values()),
                              override=None if floating else {"output": "bf16"})
    if not floating:
        dtype = output.spec.dtype
        result["output"].update(shape=shape, dtype=dtype, encoding={"format": dtype})
        result["audit"]["output_shape"] = list(shape)
        for record in (result["audit"], result["ops"][result["compute_index"]]):
            record.update(output=dtype, output_encoding={"format": dtype})
    if auxiliary:
        result["auxiliary"] = auxiliary
    if shared_reads:
        result["shared_reads"] = shared_reads
    result["input_reads"] = defaultdict(list)
    result["weight_reads"] = defaultdict(list)
    for _, value in node.inputs.items():
        if hasattr(value, "spec") and value.spec.dtype.lower() not in BITS:
            result["input_reads"][value.value_id].append(result["compute_index"])
    for port, ref in refs.items():
        trace = result["audit"]["inputs"][port]
        if trace["reused"]:
            continue
        reader = result["reads"][port]
        if ref.spec.parameter:
            category = ref.spec.parameter.category
            if category != "engram":
                result["weight_reads"]["expert" if category == "routed" else "dense"].append(reader)
        else:
            result["input_reads"][ref.value_id].append(reader)
    if floating and phase == "dw" and result["output"]["dtype"] != policy["gradient_dtype"]:
        correction = compiler.convert(role + ".dw.accumulate", phase, result["output"], policy["gradient_dtype"],
                                      output_id=output.value_id)
        initial = layout(shape, result["output"]["dtype"], result["output"]["encoding"])["bytes"]
        start = result["write_index"]
        for op in correction["ops"]:
            result["spans"].append(("workspace", initial, start, len(result["ops"])))
            initial, start = op["temporary_bytes"], len(result["ops"])
            result["ops"].append(op)
        result["write_index"] = start
        result["accumulation"] = correction["audit"]
        result["output"] = correction["output"]
        result["workspace_bytes"] = workspace_peak(result["spans"])
    values[output.value_id] = stored = result["output"]
    result["material_bytes"] = (layout(shape, stored["dtype"], stored["encoding"])["bytes"]
                                if floating else fixed_bytes)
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
    check(not ep % node, "node EP protocol requires full equal-sized nodes")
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
        main = result["ops"][result["compute_index"]]
        for op in result["ops"]:
            op["bytes"] = _ceil(op["bytes"]*iterations, shards)
            if "instructions" in op:
                op["instructions"] = {key: _ceil(n*iterations, shards) for key, n in op["instructions"].items()}
                op["flops"] = sum(op["instructions"].values())
            else:
                op["flops"] = _ceil(op["flops"]*iterations, shards)
        result["audit"].update(iterations=iterations, owner_count=shards,
                               bytes=main["bytes"], flops=main["flops"], **conversion_cost(result["ops"]))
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

    def retained_phase(layer, group):
        if depth - policy["keep_" + group + "_layers"] <= layer < depth:
            return "setup" if group == "dense" and policy["dense_across"] else "forward"

    def assign(key, layer, phase, role, replay=False):
        region = min(max(0, layer), depth - 1) // chunk
        placements[key] = dict(layer=layer, pp=region % train["pp"], vpp=region // train["pp"],
                               role=role, phase=phase, replay=replay)
        boundaries[layer, phase].append(key)

    def move(key, name, domain, kind, size, group, stride=1, timing="after", **extra):
        if size and group > 1:
            if placements[key]["phase"] == "optimizer" and kind == "all_gather" and not train["overlap_param_gather"]:
                extra["slots"] = 1
            transfers[key].append(dict(name=name, domain=domain, collective=kind, bytes=size,
                                       group_size=group, stride=stride, timing=timing, cp_size=cp, **extra))

    def decoded(key, first):
        """Each explicit codec output survives to the next link in a route."""
        record = precision[key]
        last = len(transfers[key])-1
        for i in range(first,last):
            record.setdefault("handoffs", {})[i] = i+1
        active = any(m.get("before") or m.get("after") for m in transfers[key][first:])
        if active:
            record["route"] = first, last
        return active

    def packet(key, name, domain, kind, shape, group, codec, stride=1, timing="after", metadata=0,
               source="bf16", cached=False, collect=None, material=None, **attrs):
        phase = placements[key]["phase"]
        if group <= 1:
            calls.append((name, phase, ()))
            return
        piece = (_ceil(shape[0], group), *shape[1:])
        if collect is not None:
            material = values[collect]
        tensor = dict(material or {"dtype":source}, shape=shape, id=None)
        result = compiler.transfer(name, phase, tensor,
                                   defaults=dict(communication=codec, output=source),
                                   send_shape=() if cached else piece if kind == "all_gather" else shape,
                                   receive_shape=piece if kind == "reduce_scatter" else shape)
        if domain == "host":
            # Conversion runs at the endpoint which owns the unencoded row.
            for op in result["before" if attrs["direction"] == "H2D" else "after"]:
                op["host"] = True
        calls.append((name, phase, result["audit"]["inputs"]))
        record = precision.setdefault(key, dict(ops=[]))
        record.setdefault("messages", []).append(result["audit"])
        if not cached:
            record.setdefault("packets", {})[len(transfers[key])] = result["audit"]["inputs"]
        if collect is not None and result["wire_bytes"]:
            index = len(transfers[key])
            record["collect"] = index, collect, result["output"]
            if replay := record.get("recompute"):
                local = values if placements[collect.node]["layer"] != placements[key]["layer"] else replay_values
                price = compiler.transfer(name, "recompute", dict(local[collect], shape=shape, id=None),
                                          defaults=dict(communication=codec, output=source), send_shape=piece)
                replay["collect"] = index, collect, price["output"]
                replay["packets"] = {index: price["audit"]["inputs"]}
                replay["messages"] = [price["audit"]]
                replay["replace_transfer"] = dict(bytes=price["wire_bytes"], encoding=price["audit"]["wire"]["encoding"],
                                                   before=price["before"], after=price["after"])
        workspace = phase + "_workspace_bytes"
        memory = storage[placements[key]["layer"]]
        memory[workspace] = max(memory.get(workspace, 0), result["workspace_bytes"])
        if cached:
            record.setdefault("gather", []).extend(result["after"])
        else:
            move(key, name, domain, kind, result["wire_bytes"] + metadata, group, stride, timing,
                 encoding=result["audit"]["wire"]["encoding"], before=result["before"], after=result["after"], **attrs)
        return result

    reductions, lookups = {}, {}
    for node in builder.calls:
        if node.phase not in ("forward", "backward"):
            continue
        base = builder.calls[node.forward.index] if node.forward is not None else node
        caps = template.metadata["regions"][base.id]
        layer, role = caps["layer"], caps["role"]
        phase = meta.get("precision_gradients", {}).get(node.id, node.phase)
        if node.phase == "backward" and not base.inputs.parameters():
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
        for value in node.inputs.parameters():
            ref = value.spec.parameter
            if ref.name not in owners:
                owners[ref.name] = role, caps["visual"]
                group = {"routed": "expert", "engram": "engram"}.get(ref.category, "dense")
                buckets[layer, group].append(ref)
                if group != "engram" and policy["expert_fsdp" if group == "expert" else "fsdp"] > 1:
                    retained = retained_phase(layer, group)
                    for target, direction in ((values, "forward"), (replay_values, "backward")):
                        spec = compiler.resolve(group + ".weights", retained or direction, dict(output="bf16"))["output"]
                        target[value.value_id] = dict(_tensor(value, {}, ep), dtype=spec["format"], encoding=spec)
        mem = storage[layer]
        source = values if node.phase == "forward" else replay_values
        if cp > 1 and node.phase == "forward" and caps["sparse"] and (bank := node.inputs.get("compressed")):
            value = bank.value_id
            require(value in builder.gradients, "missing_payload_gradient", value, pending=True)
            grad = builder.gradients[value].value_id.node
            reductions[grad] = meta["attention"][caps["ratio"]]["groups"], meta["head_width"]
        result = _compute(compiler, source, node, role, phase, policy, ep, meta, caps, reductions.get(node.id))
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
            result["material_kind"] = "ce"
            if policy["joint_ce"]:
                extra = 6*meta["supervised"]*hidden
                amount += extra
                index = result["compute_index"]
                result["spans"].append(("ce_workspace", extra, index, index))
            mem[workspace] = max(mem[workspace],amount)
        if node.id in reductions and prod(reductions[node.id]):
            tensor = result["output"]
            wire = packet(node.id, "compressed.dkv", "cp", "reduce_scatter", reductions[node.id], cp, "bf16",
                          material=tensor)
            received = wire["output"]
            require(tuple(received["shape"]) == tuple(node.outputs.entries[0][1].spec.shape),
                    "gradient_shard", node.id, pending=True)
            replay_values[tensor["id"]] = dict(received, id=tensor["id"])
            result["send_bytes"] = result["material_bytes"]
            result["material_bytes"] = layout(received["shape"], received["dtype"], received["encoding"])["bytes"]
            result["material_transfer"] = len(transfers[node.id])-1
        if caps["lookup"] and node.phase == "forward":
            lookups[layer] = node.id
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
            if routes:
                first = len(transfers[node.id])
                incoming = dispatch == backward
                port = "dy" if backward else "x"
                operand = node.inputs[port].value_id if incoming else None
                tensor = source[operand] if incoming else result["output"]
                for suffix, group, stride, vectors in (routes if dispatch or backward else reversed(routes)):
                    codec = policy["ep_dispatch"] if dispatch and not backward else "bf16"
                    overhead = 8*meta["experts"]["assignments"] if dispatch and not backward else 0
                    wire = packet(node.id, name+suffix, "ep", "all_to_all", (vectors, hidden), group, codec, stride,
                                  "before" if incoming else "after", overhead, material=tensor)
                    tensor = wire["output"]
                if decoded(node.id, first):
                    for price in (result, result.get("recompute")):
                        if price is None:
                            continue
                        if incoming:
                            target = source[operand]
                            boundary = compiler.convert(name, phase, dict(tensor, shape=target["shape"]),
                                                        target["encoding"])
                            if boundary["ops"]:
                                price.setdefault("adapters", {})[operand] = boundary["ops"]
                            price["ingress"] = operand
                        else:
                            desc = price["output"]
                            price["send_bytes"] = price["material_bytes"]
                            price["material_bytes"] = layout(desc["shape"], tensor["dtype"], tensor["encoding"])["bytes"]
                            price["material_transfer"] = len(transfers[node.id])-1
                            for target in (source,) if backward else (values, replay_values):
                                target[desc["id"]] = dict(desc, dtype=tensor["dtype"], encoding=tensor["encoding"])
        if node.phase == "forward" and not caps["view"]:
            stored = result.get("recompute", result)
            size = stored["material_bytes"] + sum(stored.get("auxiliary", {}).values())
            mem["replay_bytes" if replay else "activation_bytes"] += size

    for first, second in pairs.values():
        site = placements[first]
        mem = storage[site["layer"]]
        left, right = precision[first], precision[second]
        key = site["phase"] + "_workspace_bytes"
        mem[key] = max(mem[key], _join(left, right))
        if "recompute" in left:
            peak = _join(left["recompute"], right["recompute"])
            mem["backward_workspace_bytes"] = max(mem["backward_workspace_bytes"], peak)
        precision[second] = dict(ops=[], fused_into=first)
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
        slices = []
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
            producer = builder.calls[aggregates[name].index].inputs["gradient"].value_id.node
            precision[producer].pop("material_bytes", None)
            slices.append((producer, elements * grad_width))
            owned[placements[forward]["pp"]] += min(elements, unique * shards) if sparse else elements * stride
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
                spans = precision[key]["spans"] = []
                for result in _matrix(compiler, role, shape, opts["iterations"], owners_count):
                    # Each owner iterates complete matrices with the same scratch.
                    for kind, size, start, end in result["spans"]:
                        spans.append((kind, _ceil(size, prod(shape[:-2])), len(ops)+start, len(ops)+end))
                    ops.extend(result["ops"])
                    audit = result["audit"]
                    precision[key]["matrices"].append(audit)
                    calls.append((audit["name"], audit["phase"], audit["inputs"]))
                spans.append(("optimizer_workspace", 4*(a*b+a*a), 0, len(ops)-1))

            if not sparse and train["wave_count"] > 1 and (accumulate or shards == 1):
                record = precision[last]
                record.setdefault("accumulates", {})[len(record["ops"])] = producer, elements * grad_width
                record["ops"].append(_accumulate(role, elements, policy["gradient_dtype"]))

        mem.setdefault("parameter_groups", {})[group] = dict(elements=count, trainable=trainable, shards=shards)
        if sparse:
            references = meta[f"refs.{layer}"]
            width = structure["table_width"]
            touched = unique // width if trainable else 0
            mem["parameter_groups"][group].update(references=references, touched_rows=touched, owner_rows=full//width)
            move(forward, "engram.request", "dp", "all_to_all", references*8, shards, timing="before")
            rows_packet = None
            if policy["engram_offload"] == "full":
                move(forward, "engram.ids", "host", "p2p", references*8, 2, timing="before", direction="D2H")
                rows_packet = packet(forward, "engram.rows", "host", "p2p", (references,width), 2,
                                     policy["engram_row_comm"], timing="before", direction="H2D")
            if rows_packet and shards > 1 and references:
                i = len(transfers[forward])-1
                precision[forward].setdefault("handoffs", {})[i] = i+1
            reply = packet(forward, "engram.reply", "dp", "all_to_all", (references,width), shards,
                           policy["engram_row_comm"], timing="before", material=rows_packet and rows_packet["output"])
            if (rows_packet or shards > 1) and references:
                lookup = lookups[layer]
                precision[forward].setdefault("row_packets", {})[len(transfers[forward])-1] = lookup
                received = reply["output"] if shards > 1 else rows_packet["output"]
                for price in (precision[lookup], precision[lookup].get("recompute")):
                    if price:
                        price["row_read"] = price["reads"]["table"]
                        trace = price["audit"]["inputs"]["table"]
                        if received["dtype"] != trace["source"]:
                            change = compiler.convert("engram.reply", price["audit"]["phase"], received, trace["source"])
                            price["row_adapter"] = change["ops"]
            if trainable:
                sync = aggregates[refs[0].name]
                assign(sync, layer, "sync", "engram.replicas")
                fmt = policy["gradient_dtype"]
                first = len(transfers[last])
                grad = packet(last, "engram.grad", "dp", "all_to_all", (references,width), shards, fmt,
                              metadata=8*references, source=fmt)
                packet(sync, "engram.replicas", "dp", "all_reduce", (touched,width), ranks//shards, fmt,
                       stride=shards, metadata=8*touched, source=fmt)
                if offload:
                    if references:
                        precision[last]["row_gradient"] = first, producer, references*(grad_width*width + 8)
                        if shards > 1:
                            precision[last].setdefault("handoffs", {})[first] = first+1
                            precision[last]["row_tags"] = first, 8*references
                    packet(last, "engram.grad.offload", "host", "p2p", (references,width), 2, fmt,
                           metadata=8*references, source=fmt, direction="D2H",
                           material=grad["output"] if shards > 1 else None)
                    if policy["engram_offload"] == "optimizer":
                        move(key, "engram.refresh", "host", "p2p", 2*touched*width, 2, direction="H2D")
            continue
        domain = "edp" if expert else "dp"
        codec = policy["expert_weight_comm" if expert else "weight_comm"]
        gradient = policy["expert_gradient_comm" if expert else "gradient_comm"]
        phase = retained_phase(layer, group)
        retained = phase is not None
        if shards > 1 and active:
            if phase == "setup":
                forward = initial[refs[0].name]
                assign(forward, layer, "setup", group + ".weights")
            width = structure["intermediate"] if expert else 1
            shape = (active//width, width) if expert else (active,)
            name = group + ".weights"
            fetch = packet(forward, name, domain, "all_gather", shape, shards, codec, stride, "before", prefetch=True)
            expanded = layout(shape, fetch["output"]["dtype"], fetch["output"]["encoding"])["bytes"]
            weight = dict(group=group, size=expanded, retained=retained, index=len(transfers[forward])-1)
            precision[forward].setdefault("weights", []).append(weight)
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
                    size = layout(shape, value["dtype"], value["encoding"])["bytes"]
                    mem["backward_expanded_bytes"] += size
                    weight["cached"] = cached
                    index = None if cached else len(transfers[backward])-1
                    precision[backward].setdefault("weights", []).append(
                        dict(group=group, size=size, cached=cached, index=index))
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
                    precision[key].setdefault("buckets", {})[len(transfers[key])-1] = slices
                    if train["wave_count"] > 1:
                        amount = _ceil(trainable, shards)
                        record = precision[key]
                        record.setdefault("post_reduce", {})[len(record["ops"])] = len(transfers[key])-1, amount * grad_width
                        record["ops"].append(_accumulate(group+".gradients", amount, policy["gradient_dtype"]))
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
        for name, source, consumer, port in (
                ("kv", kv, forward, "compressed"),
                ("index", index, forward, "index"),
                ("index.keys", kv if latent else index, attention.get((layer,"forward",True)), "keys"),
                ("candidate", candidate, attention.get((candidate,"forward",True)), "candidates")):
            if source is None or (name == "index.keys" and layer != index):
                continue
            origin = attention[source, "forward", False]
            src, dst = placements[origin]["pp"], placements[forward]["pp"]
            if (source, name, dst) in shared:
                continue
            shared.add((source, name, dst))
            payload = builder.calls[consumer.index].inputs.get(port) if consumer else None
            require(payload is not None, "missing_payload", (layer, port), pending=True)
            value = payload.value_id
            if name == "kv" and cp > 1:
                shape = groups, structure["head_width"]
                packet(forward, "compressed.kv", "cp", "all_gather", shape, cp, "bf16", timing="before", collect=value)
            if name == "index.keys" and cp > 1:
                packet(attention[layer,"forward",True], name, "cp", "all_gather", (groups, key_width),
                       cp, "bf16", timing="before", collect=value)
            amount = (precision[value.node]["material_bytes"] if value.node in placements
                      else byte_size(payload.spec.shape, payload.spec.dtype))
            if src != dst and amount:
                stride = abs(src-dst)*ranks
                # Keep the source value's identity across layers. The transfer
                # anchor may be a different operation from the tensor writer.
                if value.node not in placements:
                    require(builder.calls[value.node.index].phase == "source" and placements[consumer]["pp"] == src,
                            "missing_payload", value, pending=True)
                    precision[consumer].setdefault("staged_inputs", {})[value] = amount
                precision[origin].setdefault("payloads", {})[len(transfers[origin])] = (value,)
                move(origin, name+".send", "pp", "p2p", amount, 2, stride, source=src, destination=dst, replay=False,
                     target_pp_rank=dst, target_layer=layer)
                if name == "kv":
                    require(value in builder.gradients, "missing_payload_gradient", value, pending=True)
                    grad = builder.gradients[value].value_id.node
                    terms = tuple(v.value_id for _,v in builder.calls[grad.index].inputs.items()
                                  if hasattr(v, "value_id") and v.value_id.node in placements
                                  and placements[v.value_id.node]["pp"] == dst)
                    precision[backward].setdefault("payloads", {})[len(transfers[backward])] = terms
                    grad_size = sum(precision[term.node]["material_bytes"] for term in terms)
                    move(backward, "kv.grad", "pp", "p2p", grad_size, 2, stride, source=dst, destination=src,
                         target_pp_rank=src, target_layer=source)
    # Resolve every consumer against the materialized value on this rank.
    # Only the producer's own region can use a recomputed local copy.
    gathered = {}
    for key, record in precision.items():
        site = placements[key]
        for replay, price in ((False, record), (True, record.get("recompute"))):
            if not price or "shared_reads" not in price:
                continue
            layer = site["layer"] if replay or site["phase"] == "backward" else None
            if "collect" in price:
                _, value, tensor = price["collect"]
                gathered[site["pp"], value, layer] = (key, replay), tensor
            for value, (name, target) in price.pop("shared_reads").items():
                if value not in price["input_reads"]:
                    continue
                if cp > 1:
                    location = site["pp"], value, layer
                    if location not in gathered:
                        location = site["pp"], value, None
                    require(location in gathered, "missing_collect", location, pending=True)
                    anchor, actual = gathered[location]
                    price.setdefault("aggregate_from", {})[value] = anchor
                else:
                    local = replay_values if placements[value.node]["layer"] == layer else values
                    actual = local[value]
                require(tuple(actual["shape"]) == tuple(target["shape"]), "shared_shape", value, pending=True)
                spec = target.get("encoding", {"format":target["dtype"]})
                conversion = compiler.convert(name, "recompute" if replay else site["phase"], actual, spec)
                if conversion["ops"]:
                    price.setdefault("adapters", {})[value] = conversion["ops"]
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
    a, b = first["compute_index"], second["compute_index"]
    op, other = first["ops"][a], second["ops"][b]
    check(all(left[k] == right[k] for k in ("compute","output_encoding","accumulate","output_shape"))
          and op["inputs"] == other["inputs"] and op["output_encoding"] == other["output_encoding"],
          "incompatible paired projection formats")
    # Both conversion chains survive. Only the two matrix operations share a leaf.
    ops = first["ops"][:a] + second["ops"][:b] + [op] + first["ops"][a+1:] + second["ops"][b+1:]
    positions = {id(item): i for i, item in enumerate(ops)}
    positions[id(other)] = a + b
    spans, reads, slots, inputs = [], {}, {}, {}
    input_reads, weight_reads = defaultdict(list), defaultdict(list)
    for part, prefix in ((first, ""), (second, right["name"] + ".")):
        index = [positions[id(item)] for item in part["ops"]]
        spans.extend((kind, size, index[i], index[j]) for kind, size, i, j in part["spans"])
        reads.update((prefix + port, index[i]) for port, i in part["reads"].items())
        slots.update((prefix + port, slot) for port, slot in part["slots"].items())
        inputs.update((prefix + port, trace) for port, trace in part["audit"]["inputs"].items())
        for target, field in ((input_reads, "input_reads"), (weight_reads, "weight_reads")):
            for key, readers in part[field].items():
                target[key].extend(index[i] for i in readers)
    first.update(ops=ops, compute_index=a+b, write_index=max(i for i, item in enumerate(ops) if not item.get("fused")),
                 spans=spans, reads=reads, slots=slots, input_reads=input_reads, weight_reads=weight_reads)
    if "material_bytes" in second:
        first["material_bytes"] += second["material_bytes"]
    first["workspace_bytes"] = left["workspace_bytes"] = workspace_peak(spans)
    for key in ("cache_bytes", "weight_cache_bytes"):
        first[key] += second[key]
        left[key] = first[key]
    left["name"] = op["name"] = "expert.gate_up"
    left["output_shape"] = op["shape"] = (*op["shape"][:-1], 2 * op["shape"][-1])
    left.update(inputs=inputs, **conversion_cost(ops))
    for key in ("flops", "bytes"):
        op[key] += other[key]
        left[key] = op[key]
    return first["workspace_bytes"]


def bind_regions(graph, task, catalog):
    """Bind an explicitly replicated single-stage region through ordinary kernel rules."""
    train = task.get("placement", {})
    fields(train, "region", ("pp", "world_size"), ("vpp", "cp", "wave_count", "expand_replicas"))
    if (graph.attempts or "placement" in graph.metadata or task.get("precision_policy")
            or task.get("precision_overrides") or graph.metadata.get("precision_instances")
            or any(type(train.get(k, 1)) is not int or train.get(k, 1) != 1
                   for k in ("pp", "vpp", "cp", "wave_count"))):
        raise InputError("unsupported_region", "placement")
    placement, precision, transfers, storage = {}, {}, {}, {}
    for node in graph.calls:
        choices = [] if node.phase == "source" else [r for r in catalog.kernels(node, None) if "region" in r]
        if not choices:
            continue
        validate(len(choices)==1, "ambiguous_region", node.id)
        rule, = choices
        fields(rule, "kernel", ("op","id","version","region","family"), ("match",))
        region = rule["region"]
        fields(region, "region", ("bytes","dtype"), ("storage","transfers"))
        phase = {"initialize":"setup","update":"optimizer"}.get(node.phase, node.phase)
        placement[node.id] = dict(layer=0, pp=0, vpp=0, phase=phase)
        output = node.outputs.entries[0][1]
        op = dict(name=node.op, shape=getattr(getattr(output, "spec", None), "shape", ()),
                  implementation=(rule["id"],rule["version"]), dtype=region["dtype"],
                  bytes=count(region["bytes"]), flops=node.work.flops or sum(node.work.counts.values()))
        precision[node.id] = dict(ops=(op,))
        transfers[node.id] = region.get("transfers", ())
        for move in transfers[node.id]:
            fields(move, "transfer", ("name","bytes","domain","collective","group_size","stride"))
            validate(move["domain"]=="dp" and move["group_size"]==train["world_size"]
                     and move["stride"]==1 and count(move["bytes"]), "placement", node.id)
        for name, size in region.get("storage", {}).items():
            if name in storage or name not in ("parameter_bytes","activation_bytes","gradient_bytes","optimizer_bytes"):
                raise InputError("storage", node.id, name)
            storage[name] = count(size)
    required = {"activation_bytes","parameter_bytes"} if graph.parameters else {"activation_bytes"}
    validate(required <= storage.keys(),"storage","region")
    return replace(graph, metadata=dict(graph.metadata, placement=placement, precision=precision,
                                       storage={0:storage}, transfers=transfers, replicas=train["world_size"], waves=(0,)))
