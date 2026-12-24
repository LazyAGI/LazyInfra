"""Per-rank tensor inventory and operation ledgers for the Flash ceiling model."""

from math import prod

from .absolute_precision import FlashPrecision, packet, tensor
from .architectures.flash import STRUCTURE
from .operators.common import gemm


def ceildiv(size, parts):
    return (size + parts - 1) // parts


def encoded_bytes(elements, dtype):
    """Payload only. Quantization scales and protocol headers need a codec manifest."""
    return ceildiv(elements * {"fp4": 4, "fp8": 8, "bf16": 16, "fp32": 32}[dtype], 8)


class Block:
    """One physical rank's share of a layer, repeated over data/context replicas."""

    def __init__(self, training, model, layer, kind):
        self.training = training
        # Scope the policy before pricing storage, DW accumulation and
        # synchronization, without changing the policy of adjacent blocks.
        if kind != "transformer" and model["dense_grad_scope"] == "transformer":
            model = dict(model, dense_grad_accum=False)
        self.model = model
        self.rows = training["sequence_length"] * training["micro_batch_size"] // training["cp"]
        self.ranks = training["world_size"] // training["pp"]
        depth = STRUCTURE["num_hidden_layers"]
        chunk_size = depth // (training["pp"] * training["vpp"])
        chunk = min(max(layer, 0), depth - 1) // chunk_size
        self.record = dict(layer=layer, kind=kind, pp_rank=chunk % training["pp"],
                           vpp_rank=chunk // training["pp"], parameters=0, parameter_bytes=0,
                           gradient_bytes=0, optimizer_bytes=0, forward_workspace_bytes=0,
                           backward_workspace_bytes=0, optimizer_workspace_bytes=0,
                           activation_bytes=0, host_bytes=0, retained_weight_bytes=0,
                           parameter_groups={})
        for phase in ("forward", "backward", "sync", "optimizer", "recompute", "setup"):
            self.record[phase] = {"ops": [], "comm": []}
        self.policy = model["recompute"] if kind == "transformer" else "none"
        self.replay_bytes = 0
        self.useful_flops = 0  # whole microbatch across CP and TP
        self.groups = {}
        self.saved = {}
        self.shared_keys = None
        self.weight_buckets = {}
        self.packet_cache = 0
        self.expanded = {"forward": 0, "backward": 0}
        self.gradient_buffer = 0

    def workspace(self, size, phases=("forward", "backward")):
        for phase in phases:
            key = phase + "_workspace_bytes"
            self.record[key] = max(self.record[key], size)

    def replay(self, region):
        return region and (self.policy == "full" or
                           (self.policy == "selective" and region == "attention"))

    def save_value(self, source, region=None):
        """Charge the producer's actual layout when its precision is known."""
        self.saved[source] = "recompute" if self.replay(region) else "forward"

    def save(self, size, region=None):
        if self.replay(region):
            self.replay_bytes += size
        else:
            self.record["activation_bytes"] += size

    def op(self, phase, name, flops, traffic, shape, dtype="fp32", region=None, *,
           inputs, output, matmul=None, direction=None, policy_name=None, views=None,
           native_inputs=True, accumulate_local=False):
        # Floating edges are repriced by the compiler. Keep non-floating state
        # (indices, masks and row statistics) and explicit extra reads separate.
        extra = 0
        defaults = matmul
        if matmul is None:
            defaults = dict(compute=dtype, output=output["dtype"], native_inputs=native_inputs)
            base = sum(encoded_bytes(prod(t["shape"]), t["dtype"]) for t in (*inputs.values(), output))
            extra = max(0, traffic - base)
        signature = dict(inputs=inputs, output=output, defaults=defaults, direction=direction,
                         policy_name=policy_name, extra_bytes=extra, views=views or {},
                         accumulate_local=accumulate_local, matrix=matmul is not None)
        entry = dict(name=name, flops=flops, shape=list(shape), _precision=signature)
        self.record[phase]["ops"].append(entry)
        if phase == "forward" and self.replay(region):
            self.record["recompute"]["ops"].append(dict(entry))

    def comm(self, phase, name, domain, collective, size, group, stride=1, region=None, **extra):
        if group <= 1 or not size:
            return
        position = 0 if extra.get("timing") == "before" else len(self.record[phase]["ops"])
        entry = dict(name=name, domain=domain, collective=collective, bytes=size,
                     group_size=group, stride=stride, before_op=position, **extra)
        if domain == "cp" and "microbatch_cp" in self.training.get("packed", {}):
            entry["cp_size"] = self.training["cp"]
        self.record[phase]["comm"].append(entry)
        if phase == "forward" and self.replay(region):
            self.record["recompute"]["comm"].append(
                dict(entry, before_op=len(self.record["recompute"]["ops"])))

    def parameter(self, name, k, n, matrices=1, expert=False, frozen=False, matrix=True, inactive=False,
                  muon_parts=1):
        """Local expanded parameter before FSDP. Trainable state has an FP32 master."""
        elements = matrices * k * n
        group = "expert" if expert else "dense"
        self.weight_buckets[name + ".weight"] = group + ".weights"
        group_size = self.ranks // self.training["ep"] if expert else self.ranks
        shard = self.model["expert_fsdp" if expert else "fsdp"]
        opt_shard = group_size if self.model["optimizer_shard"] else shard
        self.record["parameters"] += elements * (self.training["ep"] if expert else 1)
        inventory = self.groups.setdefault(group, {"elements": 0, "trainable": 0})
        inventory["elements"] += elements
        self.record["parameter_bytes"] += 2 * ceildiv(elements, shard)
        if inactive:
            inventory["inactive"] = inventory.get("inactive", 0) + elements
        if frozen:
            return
        grad_bytes = encoded_bytes(1, self.model["gradient_dtype"])
        grad_shards = 1 if self.model[group + "_grad_accum"] else shard
        self.record["gradient_bytes"] += grad_bytes * ceildiv(elements, grad_shards)
        muon = matrix and self.model["optimizer"] == "muon"
        local = ceildiv(elements, opt_shard)
        state_width = 8 if muon else 12
        self.record["optimizer_bytes"] += state_width * local
        if inactive:
            return
        inventory["trainable"] += elements
        traffic = local * (2 * state_width + grad_bytes + 2)
        self.op("optimizer", name + (".momentum" if muon else ".adamw"),
                (8 if muon else 16) * local, traffic, [local],
                inputs=dict(gradient=tensor(name + ".shard_grad", (local,), self.model["gradient_dtype"]),
                            state=tensor(name + ".state", (local, state_width//4), "fp32")),
                output=tensor(name + ".updated_state", (local, state_width//4), "fp32"))
        if muon:
            self._muon(name, k, n // muon_parts, matrices * muon_parts, opt_shard)
            inventory["muon"] = inventory.get("muon", 0) + elements

    def _muon(self, name, k, n, matrices, shards):
        """Matrix-preserving assignment. Average the cost, never shrink Gram dimensions."""
        a, b = sorted((k, n))
        steps = self.model["muon_steps"]
        momentum = name + ".momentum_matrix"
        gram = name + ".muon.gram"
        operands = {"gram": (momentum, momentum), "gram_square": (gram, gram),
                    "left": (name + ".muon.gram_square", momentum)}
        for op, dims in (("gram", (a, b, a)), ("gram_square", (a, a, a)), ("left", (a, a, b))):
            x, y, z = dims
            work = gemm(x, y, z, matrices=matrices)
            prefix = name + ".muon." + op
            lhs, rhs = operands[op]
            # Preserve each complete matrix's rows for scale grouping. The
            # optimizer balances whole updates across parameter owners.
            self.op("optimizer", prefix, work.flops, 0, [steps, matrices, shards, x, y, z], "bf16",
                    inputs=dict(x=tensor(lhs, (matrices, x, y), "fp32"),
                                w=tensor(rhs, (matrices, y, z), "fp32")),
                    output=tensor(prefix, (matrices, x, z)),
                    matmul=dict(compute="bf16", output="bf16", accumulate="fp32"))
            self.record["optimizer"]["ops"][-1]["_iterations"] = steps, shards
        self.op("optimizer", name + ".matrix_coefficients", ceildiv(5 * a*b * matrices * steps, shards),
                ceildiv(2 * (3*a*b + 3*a*a) * matrices * steps, shards), [steps, matrices, shards, a, b],
                inputs=dict(x=tensor(name + ".muon.update", (ceildiv(a*b*matrices, shards),))),
                output=tensor(name + ".muon.result", (ceildiv(a*b*matrices, shards),)))
        self.workspace(2 * (2*a*b + 2*a*a), ("optimizer",))

    def linear(self, name, m, k, n, region=None, matrices=1, expert=False,
               frozen=False, input_grad=True, dtype=None, useful_rows=None, input_id=None,
               forward_dtype=None, matrix=True, dy_id=None, muon_parts=1, dx_first=False):
        """A packed activation matrix and a batch of independent GEMM weights."""
        self.parameter(name, k, n, matrices, expert, frozen, matrix=matrix, muon_parts=muon_parts)
        useful_rows = m * self.training["cp"] if useful_rows is None else useful_rows
        operations = 1 if frozen else 2 + int(input_grad)
        self.useful_flops += operations * gemm(useful_rows, k, n).flops
        if not m:
            return  # This CP shard has no rows, but other shards can own work.
        work = gemm(m, k, n).flops
        x = tensor(input_id or name + ".input", (m, k))
        # A fused routed bank exposes a transposed [expert, out, in]
        # operand. Preserve its logical reduction axis for scale grouping.
        bank = (matrices, n, k) if expert and self.model["expert_gate_up"] else (matrices, k, n)
        w = tensor(name + ".weight", bank, weight=True)
        compute = dtype or self.model["precision"]
        forward = dict(compute=forward_dtype or compute, output="fp32" if compute == "fp32" else "bf16")
        y = tensor(name, (m, n), forward["output"])
        self.op("forward", name, work, 0, [matrices, m, k, n], region=region,
                inputs=dict(x=x, w=w), output=y, matmul=forward)
        if not frozen:
            dy = tensor(dy_id or name + ".dy", (m, n), y["dtype"])
            if input_grad:
                dx = dict(compute=compute, output="bf16")
                self.op("backward", name + ".dx", work, 0, [matrices, m, n, k],
                        inputs=dict(dy=dy, w=w), output=tensor(name + ".dx", (m, k)),
                        matmul=dx, direction="dx", policy_name=name)
            dw = dict(compute=compute, output=self.model["gradient_dtype"])
            shards = self.model["expert_fsdp" if expert else "fsdp"]
            delayed = self.model["expert_grad_accum" if expert else "dense_grad_accum"]
            self.op("backward", name + ".dw", work, 0, [matrices, k, m, n],
                    inputs=dict(x=x, dy=dy), output=tensor(name + ".dw", w["shape"], dw["output"]),
                    matmul=dw, direction="dw", policy_name=name, accumulate_local=shards == 1 or delayed)
            if dx_first and input_grad:
                # finish() reverses backward registrations.
                ops = self.record["backward"]["ops"]
                ops[-2], ops[-1] = ops[-1], ops[-2]

    def _sync(self, group, inventory):
        expert = group == "expert"
        domain = "edp" if expert else "dp"
        stride = self.training["ep"] if expert else 1
        participants = self.ranks // stride
        shards = self.model["expert_fsdp" if expert else "fsdp"]
        replicas = participants // shards
        codec = self.model["expert_weight_comm" if expert else "weight_comm"]
        elements = inventory["elements"] - inventory.get("inactive", 0)
        trainable = inventory["trainable"]
        gradient = self.model["expert_gradient_comm" if expert else "gradient_comm"]
        inventory.update(shards=shards, replicas=replicas, weight_comm=codec, gradient_comm=gradient)
        if shards > 1:
            layer = self.record["layer"]
            keep = STRUCTURE["num_hidden_layers"] - self.model["keep_" + group + "_layers"]
            retained = keep <= layer < STRUCTURE["num_hidden_layers"]
            inventory["retained"] = retained
            phase_f = "setup" if retained and not expert and self.model["dense_across"] else "forward"
            cached_packet = expert and self.packet_cache
            if cached_packet:
                self.record["retained_weight_bytes"] += self.packet_cache
            replay_index = self.policy == "full" and not self.model["index_cache"]
            for phase, count in ((phase_f, elements), ("backward", elements if replay_index else trainable)):
                if phase == "backward" and retained:
                    continue
                if phase == "backward" and self.record["kind"] == "embedding" and (
                        self.model["vision_frozen"] or not (self.model["vision_grids"] or self.model["vision_total_rows"])):
                    continue
                self.comm(phase, group + ".weights", domain, "all_gather",
                          2*count, shards, stride, timing="before",
                          _packet=packet(self.group_shape(group, count), codec=codec, identity=group + ".weights"),
                          _cached=phase == "backward" and cached_packet)
            delayed = self.model[group + "_grad_accum"]
            self.comm("sync" if delayed else "backward", group + ".gradients", domain, "reduce_scatter",
                      encoded_bytes(trainable, gradient), shards, stride,
                      _packet=packet(self.group_shape(group, trainable), self.model["gradient_dtype"], gradient))
            if not delayed:
                self.gradient_buffer += encoded_bytes(trainable, self.model["gradient_dtype"])
        payload = encoded_bytes(ceildiv(trainable, shards), gradient)
        collective = "reduce_scatter" if self.model["optimizer_shard"] else "all_reduce"
        local_shape = self.group_shape(group, ceildiv(trainable, shards))
        self.comm("sync", group + ".gradients", domain, collective, payload, replicas, stride * shards,
                  _packet=packet(local_shape, self.model["gradient_dtype"], gradient))
        opt_shards = participants if self.model["optimizer_shard"] else shards
        if "muon" in inventory and opt_shards > 1:
            for name, timing in (("assemble", "before"), ("scatter", "after")):
                self.comm("optimizer", group + ".muon." + name, domain, "all_to_all",
                          2 * ceildiv(inventory["muon"], opt_shards), opt_shards, stride,
                          timing=timing, _packet=packet((ceildiv(inventory["muon"], opt_shards),)))
        if replicas > 1 and self.model["optimizer_shard"]:
            self.comm("optimizer", group + ".publish", domain, "all_gather",
                      encoded_bytes(ceildiv(trainable, shards), codec),
                      replicas, stride * shards, timing="after",
                      _packet=packet(local_shape, codec=codec))

    @staticmethod
    def group_shape(group, count):
        # Routed packets concatenate each gate/up/down weight in row-major
        # H×I form. Dense FSDP uses a flat mixed-shape parameter bucket.
        width = STRUCTURE["intermediate"]
        return (count // width, width) if group == "expert" and count % width == 0 else (count,)

    def finish(self):
        # Gradients were registered next to their forward producers.
        backward = self.record["backward"]
        backward["ops"].reverse()
        backward["comm"].reverse()
        for event in backward["comm"]:
            event["before_op"] = len(backward["ops"]) - event["before_op"]
        for group, inventory in self.groups.items():
            self._sync(group, inventory)
        self.record["parameter_groups"].update(self.groups)
        FlashPrecision(self).lower()
        if self.saved:
            raise ValueError(f"missing activation producers: {sorted(self.saved)}")
        self.record["prefetch_bytes"] = self.record["forward"].get("prefetch_bytes", 0)
        self.record["forward_workspace_bytes"] += self.expanded["forward"]
        self.record["backward_workspace_bytes"] = (
            self.expanded["backward"] + self.replay_bytes +
            max(self.record["backward_workspace_bytes"], self.gradient_buffer))
        self.record["workspace_bytes"] = max(self.record[p + "_workspace_bytes"]
                                             for p in ("forward", "backward", "optimizer"))
        self.record["replay_bytes"] = self.replay_bytes
        self.record["useful_microbatch_flops"] = self.useful_flops
        return self.record
