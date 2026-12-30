"""Bind logical precision policies to physical materializations and serial services."""
from collections import Counter, defaultdict
from dataclasses import replace

from ..common.contracts import require
from ..common.encoding import byte_size, contiguous_strides
from ..model.model import precision_target
from ..model.precision import BF16_PRODUCTS, BITS, PrecisionCompiler, layout, workspace_peak


def enabled(graph):
    return bool(graph.metadata.get("precision_policy") or graph.metadata.get("precision_instances"))


class LocalPolicy:
    """Resolve the forward call's policy even when its VJP has a different op name."""

    def __init__(self, recovery):
        self.graph = recovery.sharded.graph
        self.policy = PrecisionCompiler(self.graph.metadata.get("precision_policy"))
        self.instances = self.graph.metadata.get("precision_instances", {})
        self.formats = {}
        self.sources = {t.result: t.sources[0] for t in recovery.transfers
                        if t.sources and t.demand.kind != "GradientSum"}
        for call in recovery.calls:
            for (key, port), material in call.writes.items():
                node = self.graph.calls[key[0]]
                dtype = material.shard.version.dtype.lower()
                if dtype not in BITS:
                    continue
                _, _, rule = self.resolve(node, call.purpose)
                spec = rule.get("output", {"format": dtype})
                # A view does not materialize a new encoding.
                alias = self.graph.values.aliases.get(material.shard.version.value)
                if alias is not None:
                    source = next(m for m in call.reads.values() if m.shard.version.value == alias)
                    spec = self.format(source)
                self.formats[material] = spec

    def resolve(self, node, purpose):
        node, phase, name, role = precision_target(self.graph, node)
        if purpose == "replay":
            phase = "recompute"
        if phase in ("source", "initialize"):
            return name, "setup", {}
        rule = self.policy.resolve(name, phase, role=role)
        if node.id in self.instances:
            instance = PrecisionCompiler({"default": self.instances[node.id]})
            rule = instance.resolve(name, phase, defaults=rule)
        return role or name, phase, rule

    def format(self, material):
        while material in self.sources:
            material = self.sources[material]
        return self.formats.get(material, {"format": material.shard.version.dtype.lower()})


def _conversion_stage(stage, op):
    """Service identity must include the actual codec work and local shape."""
    shape = tuple(op["shape"])
    strides = contiguous_strides(shape)
    key = dict(stage["key"])
    key.pop("grouped", None)
    key.update(kind="compute", kernel=op["conversion"], kernel_version=1, stage="body",
               layout="C", precision=op["dtype"].upper(), accumulate="FP32",
               inputs=(op["src_dtype"].upper(),), outputs=(op["dst_dtype"].upper(),),
               shape=(shape, shape), strides=(op.get("strides", strides), op.get("output_strides", strides)),
               tile=(1,), fusion=False,
               alignment=op["dst_encoding"].get("alignment", 1),
               src_encoding=op["src_encoding"], dst_encoding=op["dst_encoding"],
               instructions=op["instructions"], bytes=op["bytes"],
               scale_bytes=op["scale_bytes"], padding_bytes=op["padding_bytes"])
    if "quantization" in op:
        key["quantization"] = op["quantization"]
    return dict(key=key, location=op["name"], discrete=stage.get("discrete", {}),
                peaks=stage.get("peaks", {}), essential=({"FP32": op["flops"], "HBM": op["bytes"]},))


def _work(work, conversions, flops):
    counts = Counter(work.counts)
    for op in conversions:
        counts.update(op["instructions"])
    return replace(work, flops=flops, counts=counts)


def _services(stages, audit, before, after, inputs, outputs):
    fused = [op for op in (*before, *after) if op.get("fused")]
    materialized = {op["port"] for op in before if "port" in op and not op.get("fused")}
    materialized.update(port for port, trace in audit["inputs"].items() if trace["reused"])
    converted = {i for i, port in enumerate(inputs) if port in materialized}
    converted.update(op["output_index"] for op in after if "output_index" in op)
    precision = audit["compute"]
    physical = dict(precision=precision.upper(), accumulate=audit["accumulate"].upper(),
                    inputs=tuple(inputs.values()), outputs=tuple(outputs.values()),
                    operand_formats={port: trace["result"].get("encoding", trace["target"])
                                     for port, trace in audit["inputs"].items()})
    if precision in BF16_PRODUCTS:
        physical.update(precision="BF16", components=audit["components"], products=audit["products"])
    arithmetic = physical["precision"]
    if physical["accumulate"] != "FP32":
        arithmetic += "+" + physical["accumulate"]
    essential = {arithmetic: audit["flops"], "HBM": audit["bytes"]}
    if fused:
        physical["fusion"] = tuple((op["name"].rsplit(".", 2)[-2], op["conversion"],
                                    op["src_encoding"], op["dst_encoding"]) for op in fused)
        essential["FP32"] = essential.get("FP32", 0) + sum(op["flops"] for op in fused)
    result = [_conversion_stage(stages[0], op) for op in before if not op.get("fused")]
    for i, stage in enumerate(stages):
        key = {**stage["key"], **physical}
        if converted and "strides" in key:
            steps = list(key["strides"])
            for index in converted:
                steps[index] = contiguous_strides(key["shape"][index])
            key["strides"] = tuple(steps)
        result.append(dict(stage, key=key, essential=(essential,) if i == 0 else ()))
    result.extend(_conversion_stage(stages[-1], op) for op in after if not op.get("fused"))
    return result


def _ports(local, template, sharded, output=False):
    """Restore schema order (the immutable maps themselves have canonical key order)."""
    bindings = template.writes if output else template.reads
    for key in template.attrs["covered"]:
        call = sharded.calls[key]
        for port,block in call.operands(output):
            if (key,port) not in bindings:
                continue
            name = port if key == local.key else f"{key[0]}.{port}"
            yield name, block, bindings[key, port]


def _operand_shape(template, block, index):
    # Emission may tile or pad the local launch beyond its valid shard.
    shapes = template.stages[0]["key"].get("shape", ())
    if len(template.attrs["covered"]) == 1 and index < len(shapes):
        return tuple(shapes[index])
    return block.physical


def _compile_kernel(compiler, policy, sharded, template, local, work):
    name, phase, rule = policy.resolve(local.node, template.id.purpose)
    inputs, dtypes, outputs, emitted = {}, {}, {}, {}
    extra = 0
    native = "compute" not in rule
    key = template.stages[0]["key"]
    declared = (bool(rule.get("inputs")) or bool(set(rule) - {"inputs", "accumulate", "communication"})
                or rule["accumulate"].upper() != key.get("accumulate"))
    rule.setdefault("compute", key.get("precision", sharded.graph.metadata["dtype"]))
    rule.setdefault("native_inputs", native)
    for output, types in enumerate((dtypes,emitted)):
        for i,(port,block,material) in enumerate(_ports(local,template,sharded,output)):
            shape = block.physical if output else _operand_shape(template,block,i)
            dtype = types[port] = block.shard.version.dtype
            if dtype.lower() not in BITS:
                extra += byte_size(shape,dtype)
                continue
            spec = policy.format(material)
            if output:
                if template.attrs.get("emitted_rows") and shape:
                    shape = (template.attrs["emitted_rows"],*shape[1:])
                outputs[port] = shape, spec, len(dtypes) + i
                continue
            if local.phase == "update":
                owner = sharded.graph.producer(material.shard.version.value)
                param = block.parameter or owner.attrs.get("name")
                if (param,local.rank) in sharded.parameters:
                    shape = (sharded.parameters[param,local.rank].resident.extent,)
            weight = block.parameter is not None
            identity = (material.shard.version,local.rank,block.indices) if weight else (
                material,block.indices,template.attrs.get("offset"))
            inputs[port] = dict(shape=shape,dtype=spec["format"],encoding=spec,id=identity,weight=weight)
            if i < len(key.get("strides", ())) and key["strides"][i] != contiguous_strides(shape):
                inputs[port]["strides"] = key["strides"][i]
            # An unconfigured consumer still expects its schema's original dtype.
            ports = rule["inputs"]
            base_port = port.partition("[")[0]
            if base_port in ports:
                ports.setdefault(port,ports[base_port])
            if native and port not in ports and spec["format"].lower()!=dtype.lower():
                ports[port] = {"storage":dtype}

    before, after = [], []
    audit = None
    # An effect-only update carries no physical operand shapes to split.
    require(rule["compute"] not in BF16_PRODUCTS or not work.flops or inputs,
            "unbound_precision_shape",local.key,pending=True)
    # Auxiliary outputs use their own shape/format without issuing another main op.
    for port, (shape, spec, index) in (outputs or {None: ((0,), {"format": "bf16"}, 0)}).items():
        part = compiler.compile(name, phase, inputs if audit is None else {}, shape,
                                work.flops if audit is None else 0, defaults=dict(rule, output=spec),
                                extra_bytes=extra if audit is None else 0, op_name=local.op,
                                matrix=local.node.traits.get("matrix", False))
        split = part["compute_index"]
        main = part["ops"][split]
        before.extend(part["ops"][:split])
        # Auxiliary accumulators start at the same kernel, then encode in series.
        if audit is None:
            spans = part["spans"]
        else:
            shift = len(before) + len(after)
            for kind, size, start, end in part["spans"]:
                spans.append((kind, size, shift + start if start else len(before), shift + end))
        following = part["ops"][split+1:]
        if following and not following[-1].get("fused"):
            if index < len(key.get("strides", ())) and key["strides"][index] != contiguous_strides(shape):
                following[-1].update(output_index=index, output_strides=key["strides"][index])
        after.extend(following)
        if audit is None:
            audit = part["audit"]
            audit["outputs"] = {}
            audit["intermediates"] = []
        else:
            audit["bytes"] += main["bytes"]
            for field in ("conversions", "conversion_bytes", "conversion_instructions"):
                audit[field] += part["audit"][field]
        audit["intermediates"].extend(part["intermediates"])
        if port is not None:
            emitted[port] = main["output"].upper()
            audit["outputs"][port] = layout(shape, spec["format"], spec)
    if len(outputs) > 1:
        audit["workspace_bytes"] = workspace_peak(spans)
    for port, trace in audit["inputs"].items():
        dtypes[port] = (trace["source"] if trace["fused"] else trace["target"]).upper()
    stages = template.stages
    if declared or before or after or any(trace["reused"] for trace in audit["inputs"].values()):
        stages = _services(stages, audit, before, after, dtypes, emitted)
    audit["internal_bytes"] = 2 * sum(size for _, size in audit["intermediates"])
    return audit, stages, _work(work, audit["conversions"], audit["flops"])


def lower_precision(ir, recovery, order):
    """Keep a cache per compiled update. Every use waits on the producing launch."""
    policy = LocalPolicy(recovery)
    compiler = PrecisionCompiler()
    owners = {}
    prototypes = {}
    for key, template in ir.templates.items():
        if template.kind == "compute" and template.stages and "local" in template.attrs:
            prototypes.setdefault(key.rank, template.stages[0])
    for key in order:
        template = ir.templates[key]
        formats = {port: policy.format(m) for port, m in template.writes.items()
                   if m.shard.version.dtype.lower() in BITS}
        if formats:
            template = replace(template, attrs=dict(template.attrs, storage_formats=formats))
            ir.templates[key] = template
        if "index" in template.attrs:
            _exchange_stages(ir, template, prototypes)
            continue
        if template.kind != "compute" or "local" not in template.attrs:
            continue
        local = ir.s.calls[template.attrs["local"]]
        kernel = ir.kernels.get(key)
        require(template.stages and not getattr(template.attrs.get("expr"),"symbols",()),
                "unbound_precision_shape",local.key,pending=True)
        work = kernel.executed if kernel else template.cost.executedWork
        audit, stages, executed = _compile_kernel(compiler, policy, ir.s, template, local, work)
        owners[audit["precision_id"]] = key
        for trace in audit["inputs"].values():
            if trace["reused"]:
                owner = owners[trace["producer"]]
                if owner != key:
                    ir.edges[key][owner] = "precision_cache"
        for category in ("workspace","cache","weight_cache"):
            if size := audit[category + "_bytes"]:
                ir.scratch[key].append(("precision_" + category,size,()))
        if kernel:
            ir.kernels[key] = replace(kernel, stages=stages, executed=executed)
        ir.templates[key] = replace(template, stages=stages, attrs=dict(template.attrs, precision=audit),
                                    cost=replace(template.cost, executedWork=executed))


def _floating_request(policy, req, sharded, material):
    if material.shard.version.dtype.lower() not in BITS:
        return None
    node = policy.graph.producer(material.shard.version.value)
    name, phase, rule = policy.resolve(node, material.purpose)
    if "communication" not in rule and "target" in req.attributes:
        local = sharded.calls[req.attributes["target"]]
        name, phase, rule = policy.resolve(local.node, "original")
    spec = policy.format(material)
    if "communication" not in rule and spec["format"].lower() == material.shard.version.dtype.lower():
        return None
    return name, phase, spec, rule.get("communication", spec)


def encode_requests(recovery, requests):
    """Encode logical pieces before the exchange algorithm selects blocks and routes."""
    policy = LocalPolicy(recovery)
    compiler = PrecisionCompiler()
    result = []
    gradients = {}
    for req in requests:
        selected = _floating_request(policy, req, recovery.sharded, req.inputs[0]) if req.inputs else None
        if "bucket" in req.attributes:
            for material in req.inputs[1:]:
                other = _floating_request(policy, req, recovery.sharded, material)
                require((other and other[2:]) == (selected and selected[2:]), "mixed_bucket_precision",
                        req.position, req.attributes["bucket"], pending=True)
        if req.purpose == "gradient" and selected:
            for name in req.attributes.get("bucket", (req.attributes["name"],)):
                gradients[name] = selected, req.attributes.get("dtype", req.inputs[0].shard.version.dtype)
        if req.purpose in ("replica", "broadcast_gradient"):
            selected, dtype = gradients.get(req.attributes["name"], (None, None))
            if selected and "dtype" not in req.attributes:
                req = replace(req, attributes=dict(req.attributes, dtype=dtype))
        if selected is None or len(req.members) == 1:
            result.append(req)
            continue
        result.append(_encode_request(compiler, req, *selected))
    return result


def _encode_request(compiler, req, name, phase, source, wire):
    team = req.members
    endpoints = defaultdict(list)
    pieces = req.attributes.get("pieces", {})
    tensor_shapes = {m.shard.rank: tuple(i.valid for i in m.shard.indices) for m in req.inputs}
    storage = req.attributes.get("dtype", req.inputs[0].shard.version.dtype if req.inputs else None)
    width = BITS[storage.lower()] if storage else None

    def shape_for(pair, size):
        src, dst = pair
        if src in pieces.get(dst, {}):
            return tuple(i.valid for i in pieces[dst][src])
        require(width and not size*8%width,"unbound_precision_shape",req.position,pending=True)
        return (size * 8 // width,)

    def payload(shape, senders, receivers):
        tensor = dict(dtype=source["format"], encoding=source, shape=shape)
        options = dict(communication=wire, output=source)
        size = layout(shape, wire.get("format", source["format"]), wire)["bytes"]
        for side, ranks in (("send", senders), ("receive", receivers)):
            for rank in ranks:
                part = compiler.transfer(name, phase, tensor, defaults=options,
                                         send_shape=None if side == "send" else (),
                                         receive_shape=None if side == "receive" else ())
                endpoints[rank, side].append(part["audit"])
        return size

    matrix = {}
    sizes = []
    if req.kind in ("Direct", "P2P", "AllToAll", "Sparse"):
        matrix = {(src,dst):payload(shape_for((src,dst),n),(src,),(dst,))
                  for (src,dst),n in req.matrix.items() if src!=dst and n}
        if req.parts:
            incoming = {}
            for (_, dst), amount in matrix.items():
                incoming.setdefault(dst, amount)
            sizes = [incoming.get(rank, 0) for rank in team]
        size = sum(sizes if req.parts else matrix.values())
    elif req.parts:
        for rank, amount in zip(team, req.parts):
            if not amount:
                sizes.append(0)
                continue
            if req.kind == "AllGather" and pieces:
                dst = next((dst for dst in pieces if req.matrix.get((rank, dst)) == amount), None)
                require(dst is not None, "unbound_precision_shape", req.position, pending=True)
                shape = shape_for((rank, dst), amount)
            elif req.kind in ("AllGather", "Context"):
                shape = tensor_shapes[rank]
            else:
                shape = shape_for((team[0], rank), amount)
            endpoints_for_part = (team,(rank,)) if req.kind=="ReduceScatter" else ((rank,),team)
            sizes.append(payload(shape,*endpoints_for_part))
        size = sum(sizes)
    else:
        shape = next(iter(tensor_shapes.values()), None) or shape_for((None, None), req.size)
        size = payload(shape, team, team)
    attrs = dict(req.attributes, precision_endpoints=endpoints, wire_format=wire)
    return replace(req, size=size, parts=sizes, matrix=matrix, attributes=attrs)


def _exchange_stages(ir, template, prototypes):
    key = template.id
    req = ir.ex.calls[template.attrs["index"]].request
    if "wire_format" not in req.attributes:
        return
    wire = req.attributes["wire_format"]
    if key.purpose == "send" and template.attrs["message"].kind == "data":
        stages = []
        for stage in template.stages or ({"key": {"kind": "transfer"}},):
            service = dict(stage["key"], encoding=wire, precision=wire.get("format", "native").upper())
            stages.append(dict(stage, key=service))
        ir.templates[key] = replace(template, stages=stages)
        return
    side = {"submit": "send", "complete": "receive"}.get(key.purpose)
    audits = req.attributes["precision_endpoints"].get((key.rank, side), ())
    if not audits:
        return
    stages = []
    conversions = []
    prototype = prototypes.get(key.rank, {"key": {}})
    for audit in audits:
        ops = audit["conversions"]
        conversions.extend(ops)
        if ops and all(op.get("fused") for op in ops):
            instructions = Counter()
            for op in ops:
                instructions.update(op["instructions"])
            combined = dict(ops[-1], conversion="Encode" if side == "send" else "Decode",
                            instructions=instructions, flops=sum(instructions.values()),
                            bytes=audit["conversion_bytes"], src_dtype=ops[0]["src_dtype"],
                            src_encoding=ops[0]["src_encoding"])
            stages.append(_conversion_stage(prototype, combined))
        else:
            stages.extend(_conversion_stage(prototype, op) for op in ops)
    peak = max(a["workspace_bytes"] for a in audits)
    ir.scratch[key].append(("precision_workspace", peak, ()))
    work = _work(template.cost.executedWork, conversions, template.cost.executedWork.flops)
    attrs = dict(template.attrs, precision_transfers=audits)
    ir.templates[key] = replace(template, stages=stages, attrs=attrs,
                                cost=replace(template.cost, executedWork=work))
