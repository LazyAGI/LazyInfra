"""Bind local Flash tensor identities and schedule the common precision compiler."""

from collections import defaultdict
from math import prod

from .precision import PrecisionCompiler, layout


def _balance_muon(result, iterations, shards):
    """Repeat the full local shapes, spreading matrix owners across the group."""
    def scale(value):
        return (value * iterations + shards - 1) // shards

    audit = result["audit"]
    audit.update(iterations=iterations, owner_count=shards)
    for op in result["ops"]:
        op["bytes"] = scale(op["bytes"])
        op["flops"] = scale(op["flops"])
        if "conversion" in op:
            op["instructions"] = {k: scale(v) for k, v in op["instructions"].items()}
        else:
            audit.update(flops=op["flops"], bytes=op["bytes"])
    audit["conversion_bytes"] = sum(op["bytes"] for op in audit["conversions"])
    audit["conversion_instructions"] = sum(op["flops"] for op in audit["conversions"])


def tensor(identity, shape, dtype="bf16", weight=False):
    return dict(id=identity, shape=tuple(shape), dtype=dtype, weight=weight)


def packet(shape, dtype="bf16", codec=None, metadata=0, identity=None, output=None, source=None,
           expanded_shape=None):
    """Non-floating metadata remains exact, even when vector payloads are quantized."""
    return dict(tensor=tensor(identity, shape, dtype), codec=codec or dtype, metadata=metadata,
                output=output or dtype, source=source, expanded_shape=expanded_shape)


def _local(shape, parts):
    """Shard the leading axis, preserving matrix rows and per-row group tails."""
    return ((shape[0] + parts - 1) // parts,) + tuple(shape[1:])


def _transfer(compiler, event, phase):
    info = event["_packet"]
    tensor_spec = info["tensor"]
    shape = tensor_spec["shape"]
    defaults = dict(communication=info["codec"], output=info["output"])
    send = receive = shape
    if event["collective"] == "all_gather":
        send = _local(shape, event["group_size"])
    elif event["collective"] == "reduce_scatter":
        receive = _local(shape, event["group_size"])
    if event.get("_cached") or event.get("direction") == "h2d":
        send = ()
    if event.get("direction") == "d2h":
        receive = ()
    return compiler.transfer(event["name"], phase, tensor_spec, defaults=defaults,
                             send_shape=send, receive_shape=receive)


def expert_packet_size(model, shape):
    """Reuse requires the same wire encoding, including scale groups and alignment."""
    event = dict(name="expert.weights", collective="all_gather", group_size=model["expert_fsdp"],
                 _packet=packet(shape, codec=model["expert_weight_comm"]))
    compiler = PrecisionCompiler(model["precision_policy"])
    forward = _transfer(compiler, event, "forward")["audit"]["wire"]
    backward = _transfer(compiler, event, "backward")["audit"]["wire"]
    if forward["encoding"] != backward["encoding"]:
        return 0
    return forward["bytes"]


class FlashPrecision:
    def __init__(self, block):
        self.block = block
        self.record = block.record
        self.compiler = PrecisionCompiler(block.model["precision_policy"])
        self.values = {}
        self.head_live = 0
        self.optimizer_cache = 0
        training = block.training
        self.multiple_waves = training["global_batch_size"] > training["micro_batch_size"] * training["dp"]
        self.record["precision_audit"] = []

    def _account(self, phase, result):
        self.record["precision_audit"].append(result["audit"])
        workspace = result["workspace_bytes"]
        if phase in ("optimizer", "sync"):
            self.block.workspace(workspace, ("optimizer",))
        elif phase in ("forward", "setup"):
            self.block.workspace(workspace, ("forward",))
        else:
            self.block.workspace(workspace, ("backward",))
        self.record["retained_weight_bytes"] += result.get("weight_cache_bytes", 0)
        if phase in ("optimizer", "sync"):
            self.optimizer_cache += result["cache_bytes"]
        elif phase in ("recompute", "backward"):
            self.block.replay_bytes += result["cache_bytes"]
        else:
            self.record["activation_bytes"] += result["cache_bytes"]

    def _operand(self, ref):
        if ref["weight"]:
            bucket = self.block.weight_buckets.get(ref["id"])
            weight = self.values.get(bucket)
            if weight:
                return dict(ref, dtype=weight["dtype"], encoding=weight.get("encoding", {}))
        value = self.values.get(ref["id"])
        if value is None:
            return ref
        if prod(value["shape"]) != prod(ref["shape"]):
            raise ValueError(f"Flash tensor {ref['id']} changed size between its producer and consumer")
        return dict(ref, id=value["id"], dtype=value["dtype"], encoding=value.get("encoding", {}))

    def _store(self, phase, name, value):
        self.values[name] = value
        if self.block.shared_keys is not None and name in ("index.k", "index.keys"):
            self.block.shared_keys.setdefault(phase, {})[name] = value
        if self.block.saved.get(name) != phase:
            return
        del self.block.saved[name]
        actual = layout(value["shape"], value["dtype"], value.get("encoding"))["bytes"]
        if phase == "recompute":
            self.block.replay_bytes += actual
        else:
            self.record["activation_bytes"] += actual

    def _head_backward(self, name, result):
        """Only a joint node keeps the softmax live through both projections."""
        workspace = result["workspace_bytes"]
        if name == "head.output.dw":
            self.block.workspace(self.head_live + workspace, ("backward",))
            return
        if name not in ("loss.grad", "head.output.dx"):
            return

        value = result["output"]
        size = layout(value["shape"], value["dtype"], value["encoding"])["bytes"]
        self.block.workspace(self.head_live + workspace + size, ("backward",))
        joint = self.block.model["joint_ce"]
        if name == "loss.grad":
            # Separate autograd nodes can recycle the consumed softmax.
            released = 0 if joint else result["audit"]["inputs"]["logits"]["source_bytes"]
            self.head_live = max(0, size - released)
            return
        if not joint:
            return

        # Joint CE runs DX before DW and returns DX in the hidden-state dtype.
        self.head_live += size
        hidden = self.values.get("head.selected") or self.values["head.reduce"]
        if value["dtype"] != hidden["dtype"]:
            cast = self.compiler.convert(name + ".cast", "dx", value, hidden["dtype"],
                                         output_id=value["id"] + ".cast")
            self._account("backward", cast)
            result["ops"].extend(cast["ops"])
            result["output"] = cast["output"]
            self.head_live += cast["workspace_bytes"]
            self.block.workspace(self.head_live, ("backward",))

    def _operator(self, phase, event):
        signature = event.pop("_precision")
        target = signature["output"]
        direction = signature.get("direction") or phase
        uid = f"{phase}/{target['id']}"
        args = {port: self._operand(ref) for port, ref in signature["inputs"].items()}
        extra_bytes = signature["extra_bytes"]
        if self.block.model["joint_ce"] and event["name"] in ("loss.cross_entropy", "loss.grad"):
            # Native CE writes probabilities in place, then mutates them again
            # while emitting a separate gradient in the declared edge dtype.
            logits = args["logits"]
            extra_bytes += layout(
                logits["shape"], logits["dtype"], logits.get("encoding"))["access_bytes"]
        result = self.compiler.compile(
            signature.get("policy_name") or event["name"], direction, args, target["shape"],
            event["flops"], defaults=signature["defaults"], output_id=uid, matrix=signature["matrix"],
            op_name=event["name"], op_shape=event["shape"], extra_bytes=extra_bytes)
        if "_iterations" in event:
            _balance_muon(result, *event["_iterations"])
        self._account(phase, result)
        if phase == "backward" and self.record["kind"] == "head":
            self._head_backward(event["name"], result)
        self._store(phase, target["id"], result["output"])
        for name, shape in signature["views"].items():
            self._store(phase, name, dict(result["output"], id=f"{uid}/{name}", shape=shape))
        if direction == "dw" and result["output"]["dtype"] != self.block.model["gradient_dtype"]:
            accumulated = self.compiler.convert(
                event["name"] + ".accumulate", direction, result["output"],
                self.block.model["gradient_dtype"], output_id=uid + ".accumulated")
            self._account(phase, accumulated)
            result["ops"].extend(accumulated["ops"])
        if self.multiple_waves and signature["accumulate_local"]:
            self._accumulate(result["ops"], result["audit"], event["name"], target["shape"])
        return result["ops"]

    def _accumulate(self, ops, audit, name, shape):
        # The DW write (or RS receive) already stores the updated result.
        # From the second microbatch its epilogue also reads the old buffer.
        dtype = self.block.model["gradient_dtype"]
        read = layout(shape, dtype)["bytes"]
        audit["gradient_accumulation"] = dict(shape=list(shape), dtype=dtype, added_bytes=read,
                                              adds=prod(shape), after_first_wave=True)
        ops.append(dict(name=name + ".add_previous", shape=list(shape), bytes=read,
                        flops=prod(shape), dtype="fp32", after_first_wave=True,
                        precision_id=audit["precision_id"]))

    def _wire(self, phase, event, ops, messages):
        if "_packet" not in event:
            # Metadata and direct PP copies have no codec conversion.
            if event["name"] == "index.keys.send":
                value = self.values["index.k"]
                shape = (self.record["attention"]["groups"], value["shape"][-1])
                size = layout(shape, value["dtype"], value["encoding"])["bytes"]
                cp = self.block.training["cp"]
                event["bytes"] = (size + cp - 1) // cp
            messages.append(dict(event, before_op=len(ops)))
            return
        info = event["_packet"]
        source = self.values.get(info["source"])
        if source is not None:
            # Scatter, fan-out and segment packing may change the number of
            # rows, but each row has the producer's actual representation.
            info = dict(info, tensor=dict(info["tensor"], dtype=source["dtype"],
                                         encoding=source.get("encoding", {})))
            event["_packet"] = info
        result = _transfer(self.compiler, event, phase)
        self._account(phase, result)
        info = event.pop("_packet")
        event["bytes"] = result["wire_bytes"] + info["metadata"]
        event["precision_id"] = result["audit"]["precision_id"]
        if result["output"]["id"] is not None and result["output"]["shape"]:
            identity = result["output"]["id"]
            local_shape = info["expanded_shape"] or result["output"]["shape"]
            self._store(phase, identity, dict(result["output"], id=f"{phase}/{identity}", shape=local_shape))
            if identity in ("dense.weights", "expert.weights"):
                group = identity.split(".")[0]
                retained = self.block.groups[group]["retained"]
                value = result["output"]
                expanded = layout(local_shape, value["dtype"], value.get("encoding"))["bytes"]
                if retained:
                    self.record["retained_weight_bytes"] += expanded
                else:
                    self.block.expanded[phase] += expanded
                    # Only the wire packet can arrive before the previous block
                    # finishes. A cached expert packet is already resident.
                    if group != "expert" or not self.block.packet_cache:
                        spec = self.record[phase]
                        spec["prefetch_bytes"] = spec.get("prefetch_bytes", 0) + event["bytes"]
        if phase == "optimizer" and event.get("timing") == "after":
            for op in result["before"] + result["after"]:
                op["timing"] = "after"
        elif phase != "optimizer" and event.get("timing") == "before":
            for op in result["before"]:
                op["timing"] = "pack"
            for op in result["after"]:
                op["timing"] = "before"
        ops.extend(result["before"])
        if not event.pop("_cached", False):
            messages.append(dict(event, before_op=len(ops)))
        ops.extend(result["after"])
        if self.multiple_waves and phase == "backward" and event["collective"] == "reduce_scatter" and (
                event["domain"] in ("dp", "edp")):
            self._accumulate(ops, result["audit"], event["name"], result["output"]["shape"])

    def lower(self):
        # Rebuild boundaries around expanded primitive chains. Weight gathers
        # have explicit prefetch and decode dependencies before replay.
        for phase in ("setup", "forward", "backward", "sync", "optimizer"):
            spec = self.record[phase]
            pending = defaultdict(list)
            ops, messages = [], []
            for event in spec["comm"]:
                if phase == "backward" and event.get("timing") == "before":
                    self._wire(phase, event, ops, messages)
                else:
                    pending[event["before_op"]].append(event)
            if phase == "backward":
                replay = defaultdict(list)
                for event in self.record["recompute"]["comm"]:
                    replay[event["before_op"]].append(event)
                self._body("recompute", replay, [], [])
            self._body(phase, pending, ops, messages)
        self.record["optimizer_workspace_bytes"] += self.optimizer_cache

    def _body(self, phase, pending, ops, messages):
        spec = self.record[phase]
        # The KV owner is lowered first. Keep forward and replay layouts
        # separate when later index scans read the same projected keys.
        if self.block.shared_keys is not None:
            self.values.update(self.block.shared_keys.get(phase, {}))
        for i in range(len(spec["ops"]) + 1):
            for event in pending[i]:
                self._wire(phase, event, ops, messages)
            if i < len(spec["ops"]):
                ops.extend(self._operator(phase, spec["ops"][i]))
        spec.update(ops=ops, comm=messages)
