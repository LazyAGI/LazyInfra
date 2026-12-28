"""Compile per-operand policies on *local* shapes, after tensor partitioning.

PrecisionCompiler(policy).compile(name, phase, inputs, output_shape, flops, *,
    defaults=None, output_id=None, extra_bytes=0, op_name=None, op_shape=None)
accepts {port: {"shape": tuple, "dtype": str, "id": optional stable identity,
                "weight": optional bool}}. Each identity belongs to a version,
shard and microbatch. The returned dict has ops (serial, each containing name,
dtype, shape, bytes, flops, precision_id), output (a reusable tensor descriptor),
audit, workspace_bytes, cache_bytes and weight_cache_bytes. once_per_step ops
are executed on first use. reset(keep_weights=True) starts the next microbatch.

transfer(name, phase, tensor, *, defaults=None, send_shape=None, receive_shape=None)
accepts the full logical payload and optional local shapes. Empty tuple disables
one side. It returns before and after op lists around wire_bytes plus the same
audit, output and residency fields. defaults describes one concrete direction.
Policy maps default and operators[selector] to phase dictionaries. Exact names
override matching trailing-star prefixes. Recompute inherits forward.
"""

from collections import ChainMap, Counter
from collections.abc import Mapping
from itertools import accumulate
from math import prod

from ..common.contracts import check, count, elements, validate, validate_fields
from ..common.encoding import align, encoded


PHASES = ("forward", "dx", "dw", "backward", "recompute", "optimizer", "setup", "sync")
BITS = {"fp32": 32, "bf16": 16, "fp16": 16, "fp8": 8, "fp4": 4}
ACCUMULATORS = ("fp16", "bf16", "fp32")
BF16_PRODUCTS = {"bf16x3": (2, 3), "bf16x9": (3, 9)}
ENCODINGS = {"e4m3": "fp8", "e5m2": "fp8", "e2m1": "fp4"}
SCALES = {"fp32": 4, "bf16": 2, "fp16": 2, "ue8m0": 1, "e4m3": 1, "none": 0}
PORT_FIELDS = {"storage", "format", "group", "group_rows", "scale_dtype",
               "scale_bytes", "alignment", "pad", "fuse"}
INPUT_FLAGS = {"materialize_qdq", "transpose_copy"}
FLAGS = {"fuse", "reuse_inputs", "cache_weights", "native_inputs"}
RULE_FIELDS = FLAGS | {"inputs", "compute", "output", "accumulate", "communication"}


def _dtype(value, *, compute=False):
    name = str(value).lower()
    if name in BITS or compute and (name in BF16_PRODUCTS or name == "tf32"):
        return name
    check(name in ENCODINGS, f"unsupported precision {value!r}")
    return ENCODINGS[name]


def _port(value, *, operand=False):
    if isinstance(value, str):
        value = {"format": value}
    validate_fields(value, "precision input", optional=PORT_FIELDS | INPUT_FLAGS if operand else PORT_FIELDS,
                    flags=("pad","fuse",*INPUT_FLAGS))
    port = dict(value)
    if "storage" in port:
        port["storage"] = _dtype(port["storage"])
    if "format" in port:
        _dtype(port["format"])
        port["format"] = port["format"].lower()
    if scale := _scale(port):
        port["scale_dtype"] = scale
    return port


def _scale(port):
    for key in ("group", "group_rows", "alignment"):
        check(count(port.get(key,1), key), f"{key} must be positive")
    if "scale_bytes" in port:
        check(count(port["scale_bytes"], "scale_bytes") in SCALES.values(), "unsupported scale width")
    if "scale_dtype" in port:
        scale = str(port["scale_dtype"]).lower()
        check(scale in SCALES and port.get("scale_bytes",SCALES[scale]) == SCALES[scale], "inconsistent scale format")
        return scale


def _rule(data):
    validate_fields(data, "precision rule", optional=RULE_FIELDS, flags=FLAGS)
    result = dict(data)
    for key in ("output", "communication"):
        if key in result:
            result[key] = _port(result[key])
            check("format" in result[key], f"{key} requires format")
    for key in ("compute", "accumulate"):
        if key in result:
            result[key] = _dtype(result[key], compute=key == "compute")
    check(result.get("accumulate", "fp32") in ACCUMULATORS, f"accumulate must be one of {ACCUMULATORS}")
    inputs = result.get("inputs", {})
    check(isinstance(inputs, Mapping) and all(isinstance(k,str) and k for k in inputs), "expected named inputs")
    result["inputs"] = {key: _port(port, operand=True) for key, port in inputs.items()}
    return result


def _directions(data):
    validate_fields(data, "precision phases", optional=PHASES)
    return {phase: _rule(rule) for phase, rule in data.items()}


def _matches(selector, name):
    return name == selector or selector.endswith("*") and name.startswith(selector[:-1])


def validate_ports(selector, directions, matches):
    """Check the union of floating ports for each active direction."""
    for phase, rule in directions.items():
        if not rule.get("inputs"):
            continue
        # Replay has the forward signature even if the plan retains every value.
        direction = "forward" if phase == "recompute" else phase
        active = [ports[direction] for ports in matches if direction in ports]
        if not active:
            continue
        valid = set().union(*active)
        unknown = rule["inputs"].keys() - valid
        validate(not unknown, "unknown_precision_port", f"{selector}.{phase}.inputs", sorted(unknown), sorted(valid))


def validate_policy(policy, calls):
    available = {}
    for name, phase, ports in calls:
        available.setdefault(name, {}).setdefault(phase, set()).update(ports)
    validate_ports("default", policy.get("default", {}), available.values())
    for selector, directions in policy.get("operators", {}).items():
        matches = [ports for name, ports in available.items() if _matches(selector, name)]
        validate(matches, "unknown_selector", "model.precision_policy.operators", selector)
        validate_ports(selector, directions, matches)


def _merge(base, rule):
    inputs = base.setdefault("inputs", {})
    for name, spec in rule.get("inputs", {}).items():
        target = inputs.setdefault(name, {})
        # A more specific width replaces an inherited scale representation.
        if "scale_bytes" in spec or "scale_dtype" in spec:
            target.pop("scale_bytes", None)
            target.pop("scale_dtype", None)
        target.update(spec)
    base.update((key, value) for key, value in rule.items() if key != "inputs")


def _encoding(dtype, spec):
    """Canonical storage-only identity, independent of a kernel's fusion policy."""
    codec = spec.get("format", dtype).lower()
    if _dtype(codec) != _dtype(dtype):
        codec = dtype
    codec = {"fp8": "e4m3", "fp4": "e2m1"}.get(codec, codec)
    result = dict(format=codec, alignment=spec.get("alignment", 1))
    if _dtype(dtype) in ("fp4", "fp8"):
        scale = _scale(spec)
        if scale is None:
            scale = {0: "none", 1: "ue8m0", 2: "fp16", 4: "fp32"}.get(spec.get("scale_bytes", 4))
            check(scale is not None, "unsupported scale width")
        result.update(scale_dtype=scale, scale_bytes=SCALES[scale], group=spec.get("group", 128),
                      group_rows=spec.get("group_rows", 1), pad=spec.get("pad", False))
    return result


def layout(shape, dtype, spec=None):
    """Return payload and scale bytes, keeping separate groups in each matrix."""
    shape = tuple(shape)
    n = elements(shape)
    spec = _encoding(str(dtype).lower(), spec or {})
    dtype = _dtype(dtype)
    width = shape[-1] if shape else 1
    rows = shape[-2] if len(shape) > 1 else 1
    batch = prod(shape[:-2])
    group = spec.get("group", 128)
    height = spec.get("group_rows", 1)
    low = dtype in ("fp4", "fp8")
    groups = batch * ((rows + height - 1) // height) * ((width + group - 1) // group) if low else 0
    scales = spec.get("scale_bytes", 0) * groups
    padded = groups * group * height if low and spec.get("pad", False) else n
    columns = align(width, group) if low and spec.get("pad", False) else width
    payload = encoded(padded, BITS[dtype], columns=columns or 1)
    total = align(payload + scales, spec.get("alignment", 1))
    # Packed codecs write their padded packets. Dense tensors only reserve alignment slack.
    return dict(dtype=dtype, encoding=spec, bytes=total, access_bytes=total if low else payload,
                groups=groups, scale_bytes=scales,
                padding_bytes=total - scales - (n * BITS[dtype] + 7) // 8,
                padded_elements=padded, elements=n)


def conversion_cost(ops):
    conversions = [op for op in ops if "conversion" in op]
    return dict(conversions=conversions, conversion_bytes=sum(op["bytes"] for op in conversions),
                conversion_instructions=sum(op["flops"] for op in conversions))


def workspace_peak(spans):
    """Peak over inclusive lifetimes after several outputs share one launch."""
    changes = Counter()
    for kind, size, start, end in spans:
        if kind == "workspace":
            changes[start] += size
            changes[end + 1] -= size
    return max(accumulate(changes[i] for i in sorted(changes)), default=0)


class PrecisionCompiler:
    def __init__(self, policy=None):
        policy = {} if policy is None else policy
        validate_fields(policy, "precision policy", optional=("default","operators"))
        self.default = _directions(policy.get("default", {}))
        operators = policy.get("operators", {})
        check(isinstance(operators,Mapping) and all(isinstance(k,str) and k and "*" not in k[:-1] for k in operators),
              "precision selectors are names or trailing-star prefixes")
        order = sorted(operators, key=lambda key: (not key.endswith("*"), len(key)))
        self.operators = {key: _directions(operators[key]) for key in order}
        self.cache = {}
        self.serial = 0

    def reset(self, keep_weights=False):
        self.cache = {key: value for key, value in self.cache.items() if keep_weights and key[0]}

    def invalidate(self, identity):
        """A received or updated value invalidates all local casts of its previous content."""
        if identity is not None:
            self.cache = {key: value for key, value in self.cache.items() if key[1] != identity}

    def resolve(self, name, phase, defaults=None, override=None, *, role=None):
        check(phase in PHASES, f"unknown precision phase {phase}")
        matches = (directions for selector, directions in self.operators.items()
                   if selector != role and (_matches(selector, name) or role and _matches(selector, role)))
        result = _rule(defaults or {})
        for directions in (self.default, *matches, self.operators.get(role, {})):
            if phase == "recompute":
                _merge(result, directions.get("forward", {}))
            _merge(result, directions.get(phase, {}))
        if override is not None:
            _merge(result, _rule(override))
        result.setdefault("accumulate", "fp32")
        return result

    def _operand(self, name, port, tensor, spec, rule, target, *, transfer=False, buffers=None, slots=None, cache=None):
        shape = tuple(tensor["shape"])
        start = layout(shape, tensor["dtype"], tensor.get("encoding"))
        source = start["dtype"]
        storage = spec.get("storage", source)
        codec = _dtype(spec.get("format", storage))
        fused = spec.get("fuse", rule.get("fuse", False))
        materialize = spec.get("materialize_qdq", False)
        transpose = spec.get("transpose_copy", False)
        if (materialize or transpose) and (fused or transfer or target not in ACCUMULATORS):
            raise ValueError("materialized operands require an unfused dense compute input")
        if materialize and (codec not in ("fp4", "fp8") or storage not in ACCUMULATORS):
            raise ValueError("materialize_qdq requires dense storage and an FP4 or FP8 format")
        check(not transpose or len(shape) >= 2, "transpose_copy requires a matrix or matrix bank")
        weight = tensor.get("weight", False)
        identity = tensor.get("id")
        reusable = identity is not None and cache is not None and not fused and rule.get(
            "cache_weights" if weight else "reuse_inputs", False)
        trace = dict(source=source, storage=storage, format=spec.get("format", codec),
                     target=target, shape=list(shape), weight=weight, fused=fused,
                     reused=False, source_bytes=start["access_bytes"], policy=spec)
        if reusable:
            key = (weight, identity, tensor.get("version"), shape, tuple(tensor.get("strides") or ()), source,
                   tuple(sorted(start["encoding"].items())), storage,
                   tuple(sorted(_encoding(codec, spec).items())), target, transpose, materialize)
            if key in cache:
                slots[port] = key
                result, owner = cache[key]
                trace.update(reused=True, producer=owner, result=result)
                return [], result["access_bytes"], 0, 0, trace
        chain = _Conversion(name, port, shape, start, self.serial)
        if storage != source:
            chain.convert(storage, spec)
        if materialize:
            chain.qdq(codec, spec, target)
        elif "format" in spec or (codec in ("fp4", "fp8") and set(spec) - {"fuse", "storage"} - INPUT_FLAGS):
            chain.convert(codec, spec)
        if target in BF16_PRODUCTS:
            chain.convert("fp32", {})
            chain.split(target)
        elif chain.current["dtype"] != target:
            chain.convert(target, spec if target in ("fp4", "fp8") else {})
        if transpose:
            chain.emit("TransposeCopy", chain.current, dict(copy=prod(shape)))
        result = chain.current
        trace["result"] = result
        if not chain.ops:
            return [], start["access_bytes"], 0, 0, trace
        if tensor.get("strides") is not None:
            chain.ops[0].update(port=port, strides=tensor["strides"])
        if fused:
            # Intermediate encodings live in registers. An isolated transport
            # still needs an encoded boundary buffer at each endpoint.
            for op in chain.ops:
                op.update(fused=True, bytes=0, temporary_bytes=0)
            if transfer:
                chain.ops[-1]["bytes"] = start["access_bytes"] + result["access_bytes"]
            return chain.ops, start["access_bytes"], 0, 0, trace
        if reusable:
            slots[port] = key
            cache[key] = result, self.serial
            for op in chain.ops:
                op["once_per_step"] = weight
        if buffers is not None:
            buffers.extend(("workspace", size) for size in chain.writes[:-1])
            cache_kind = "weight_cache" if weight else "cache"
            buffers.append((cache_kind if reusable else "workspace", result["access_bytes"]))
        peak = chain.before_last if reusable else chain.peak
        return chain.ops, result["access_bytes"], peak, result["bytes"] if reusable else 0, trace

    def compile(self, name, phase, inputs, output_shape, flops, *, defaults=None,
                output_id=None, extra_bytes=0, op_name=None, op_shape=None, override=None,
                matrix=None):
        rule = self.resolve(name, phase, defaults, override)
        self.serial += 1
        shape = tuple(output_shape)
        compute = rule.get("compute", "bf16")
        if compute in BF16_PRODUCTS:
            if matrix is None:
                matrix = not (defaults or {}).get("native_inputs", False) and any(
                    len(tensor["shape"]) >= 2 for tensor in inputs.values())
            check(matrix, f"{name}: {compute} requires a matrix product")
            check(compute != "bf16x9" or rule["accumulate"] == "fp32", "bf16x9 requires FP32 accumulation")
        target_output = "fp32" if compute == "bf16x9" else "bf16"
        output_spec = rule.get("output", {"format": target_output})
        output = _dtype(output_spec["format"])
        total = count(extra_bytes, "extra_bytes")
        ops, traces, buffers = [], {}, []
        spans, reads, slots = [], {}, {}
        # Allow same-launch reuse but publish casts only after the entire launch succeeds.
        cache = ChainMap({}, self.cache)
        live = peak = 0
        residency = Counter()
        for port, tensor in inputs.items():
            spec = rule["inputs"].get(port, {})
            target = "fp32" if compute == "tf32" else compute
            native = compute in BITS and rule.get("native_inputs") and "format" not in spec
            if native or (compute in BF16_PRODUCTS and port == "bias"):
                target = spec.get("storage", _dtype(tensor["dtype"]))
            conversions, size, scratch, saved, trace = self._operand(
                name, port, tensor, spec, rule, target, buffers=buffers, slots=slots, cache=cache)
            total += size
            reads[port] = len(ops) if conversions and not trace["fused"] else None
            for index, op in enumerate(conversions, len(ops)):
                last = index + 1 == len(ops) + len(conversions)
                if op["temporary_bytes"] and not (last and saved and trace["weight"]):
                    spans.append(("cache" if last and saved else "workspace", op["temporary_bytes"],
                                  index, None if last else index + 1))
            ops.extend(conversions)
            traces[port] = trace
            peak = max(peak, live + scratch)
            if saved:
                residency["weights" if trace["weight"] else "cache"] += saved
            elif conversions and not trace["fused"]:
                live += trace["result"]["bytes"]
        # Dense GEMMs store their epilogue dtype directly. A compressed output
        # requires scale production and encoding after the accumulator is ready.
        emitted = rule["accumulate"] if output in ("fp4", "fp8") else output
        written = layout(shape, emitted, output_spec if emitted == output else None)
        components, products = BF16_PRODUCTS.get(compute, (1, 1))
        main = dict(name=op_name or name, shape=list(shape if op_shape is None else op_shape),
                    flops=count(flops, "flops") * products,
                    bytes=total + written["access_bytes"],
                    dtype="bf16" if compute in BF16_PRODUCTS else compute,
                    accumulate=rule["accumulate"], output=emitted, precision_id=self.serial)
        compute_index = len(ops)
        reads = {port: compute_index if i is None else i for port, i in reads.items()}
        spans = [(kind, n, i, compute_index if j is None else j) for kind, n, i, j in spans]
        ops.append(main)
        if output != emitted:
            conversion = _Conversion(name, "output", shape, written, self.serial)
            conversion.convert(output, output_spec)
            if output_spec.get("fuse", rule.get("fuse", False)):
                main["bytes"] = total + conversion.current["access_bytes"]
                main["output"] = output
                for op in conversion.ops:
                    op.update(fused=True, bytes=0, temporary_bytes=0)
            else:
                # The accumulator coexists with the input casts during the kernel.
                # The last conversion writes directly into the allocated output.
                peak = max(peak, written["bytes"] + max(live, conversion.before_last))
                spans.append(("workspace", written["bytes"], compute_index, compute_index + 1))
                for index, op in enumerate(conversion.ops[:-1], len(ops)):
                    spans.append(("workspace", op["temporary_bytes"], index, index + 1))
                buffers.append(("workspace", written["access_bytes"]))
                buffers.extend(("workspace", size) for size in conversion.writes[:-1])
            ops.extend(conversion.ops)
        audit = dict(compute=compute, accumulate=rule["accumulate"], flops=main["flops"], bytes=main["bytes"])
        if compute in BF16_PRODUCTS:
            for record in (main, audit):
                record.update(components=components, products=products)
        result = self._report(name, phase, traces, ops, peak, shape, output_spec, output_id,
                              **residency, **audit)
        main.update(inputs=tuple((key, trace["target"]) for key, trace in traces.items()),
                    output_encoding=result["output"]["encoding"] if main["output"] == output else written["encoding"])
        self.cache.update(cache.maps[0])
        self.invalidate(output_id)
        return dict(result, ops=ops, intermediates=buffers, spans=spans, reads=reads,
                    slots=slots, compute_index=compute_index,
                    write_index=compute_index if ops[-1].get("fused") else len(ops)-1)

    def convert(self, name, phase, tensor, output_dtype, *, output_id=None):
        """Materialize a storage boundary such as a gradient accumulation buffer."""
        check(phase in PHASES, f"unknown precision phase {phase}")
        self.serial += 1
        spec = _port(output_dtype)
        check("format" in spec, "conversion requires format")
        output = _dtype(spec["format"])
        ops, _, peak, _, trace = self._operand(name, "value", tensor, spec, {}, output)
        result = self._report(name, phase, {"value": trace}, ops, peak, tuple(tensor["shape"]), spec, output_id)
        self.invalidate(output_id)
        return dict(result, ops=ops)

    def transfer(self, name, phase, tensor, *, defaults=None, send_shape=None, receive_shape=None):
        rule = self.resolve(name, phase, defaults)
        self.serial += 1
        original = _encoding(str(tensor["dtype"]).lower(), tensor.get("encoding", {}))
        spec = rule.get("communication", original)
        wire = _dtype(spec.get("format", tensor["dtype"]))
        output_spec = rule.get("output", original)
        output = _dtype(output_spec["format"])
        shape = tuple(tensor["shape"])
        send = shape if send_shape is None else tuple(send_shape)
        receive = shape if receive_shape is None else tuple(receive_shape)
        packet = layout(shape, wire, spec)
        before, after, peak = [], [], 0
        traces = {}
        if send_shape is None or send:
            before, _, peak, _, traces["send"] = self._operand(
                name, "send", dict(tensor, shape=send), spec, rule, wire, transfer=True)
        if receive_shape is None or receive:
            source = dict(dtype=wire, shape=receive, encoding=packet["encoding"])
            receive_spec = dict(output_spec, fuse=spec.get("fuse", rule.get("fuse", False)))
            after, _, scratch, _, traces["receive"] = self._operand(
                name, "receive", source, receive_spec, rule, output, transfer=True)
            peak = max(peak, scratch)
        result = self._report(name, phase, traces, before + after, peak, receive, output_spec,
                              tensor.get("id"), communication=spec, wire=packet)
        if "receive" in traces:
            self.invalidate(tensor.get("id"))
        return dict(result, before=before, after=after, wire_bytes=packet["bytes"])

    def _report(self, name, phase, inputs, ops, peak, shape, spec, identity, *, cache=0, weights=0, **audit):
        dtype = _dtype(spec["format"])
        output = dict(shape=shape, dtype=dtype, id=identity, encoding=_encoding(dtype, spec))
        details = dict(workspace_bytes=peak, cache_bytes=cache, weight_cache_bytes=weights)
        audit.update(details, precision_id=self.serial, name=name, phase=phase, inputs=inputs,
                     output=dtype, output_shape=list(shape), output_encoding=output["encoding"],
                     **conversion_cost(ops))
        return dict(output=output, audit=audit, **details)


class _Conversion:
    def __init__(self, name, port, shape, source, serial):
        self.prefix = f"{name}.{port}"
        self.serial = serial
        self.shape = shape
        self.current = source
        self.ops = []
        self.writes = []
        self.peak = self.before_last = 0

    def emit(self, kind, result, instructions):
        incoming = self.current["bytes"]
        outgoing = result["bytes"]
        self.before_last = self.peak
        self.peak = max(self.peak, outgoing + (incoming if self.ops else 0))
        self.writes.append(result["access_bytes"])
        self.ops.append(dict(name=f"{self.prefix}.{kind}", conversion=kind,
                             dtype="fp32", shape=list(self.shape), precision_id=self.serial,
                             flops=sum(instructions.values()), instructions=instructions,
                             bytes=self.current["access_bytes"] + result["access_bytes"],
                             temporary_bytes=outgoing,
                             inputs=(self.current["dtype"],), output_encoding=result["encoding"],
                             scale_bytes=result["scale_bytes"], padding_bytes=result["padding_bytes"],
                             src_dtype=self.current["dtype"], dst_dtype=result["dtype"],
                             src_encoding=self.current["encoding"], dst_encoding=result["encoding"]))
        self.current = result

    def split(self, mode):
        n = prod(self.shape)
        components, _ = BF16_PRODUCTS[mode]
        target = dict(self.current, dtype=mode, encoding={"format": mode},
                      bytes=2*components*n, access_bytes=2*components*n)
        self.emit("SplitBF16", target,
                  dict(cast=components*n, subtract=(components-1)*n))

    @staticmethod
    def _quantize(n, groups):
        return dict(absolute=n, maximum=n-groups, reciprocal=groups, multiply=n, cast=n)

    @staticmethod
    def _dequantize(n):
        return dict(cast=n, multiply=n)

    def qdq(self, codec, spec, target):
        # A standalone QDQ kernel keeps codes and scales in registers. Only
        # the restored dense operand escapes to memory for a subsequent GEMM.
        encoded = layout(self.shape, codec, spec)
        n = encoded["elements"]
        instructions = Counter(self._quantize(n, encoded["groups"]))
        instructions.update(self._dequantize(n))
        self.emit("QDQ", layout(self.shape, target), dict(instructions))
        self.ops[-1]["quantization"] = encoded["encoding"]

    def convert(self, dtype, spec):
        old = self.current["dtype"]
        result = layout(self.shape, dtype, spec)
        if old == dtype:
            if result["encoding"] == self.current["encoding"]:
                return
            if dtype not in ("fp8", "fp4"):
                self.emit("Pack", result, dict(copy=prod(self.shape)))
                return
        n = result["elements"]
        if old in ("fp8", "fp4"):
            if old == "fp4" or self.current["padding_bytes"]:
                size = n + self.current["scale_bytes"]
                unpacked = dict(self.current, bytes=size, access_bytes=size, padding_bytes=0)
                self.emit("Unpack", unpacked, dict(extract=n))
            target = layout(self.shape, "fp32") if dtype in ("fp8", "fp4") else result
            self.emit("Dequantize", target, self._dequantize(n))
        if dtype in ("fp4", "fp8"):
            packed = dtype == "fp4" or result["padding_bytes"] > 0
            size = n + result["scale_bytes"]
            unpacked = dict(result, bytes=size, access_bytes=size, padding_bytes=0)
            self.emit("Quantize", unpacked if packed else result, self._quantize(n, result["groups"]))
            if packed:
                self.emit("Pack", result, dict(insert=n, pad=result["padded_elements"]-n))
        elif old not in ("fp8", "fp4"):
            self.emit("Cast", result, dict(cast=n))
