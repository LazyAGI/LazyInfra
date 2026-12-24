"""Dense hardware ceilings and isolated primitive services for one training layout."""

from collections import Counter
from hashlib import sha256
import json
import math

from ..model.precision import ACCUMULATORS, BITS
from .calibration import estimate
from .performance import lower_bound


# Decimal TFLOP/s, GB/s and GB. NVLink and PCIe figures are one-way.
DEVICES = {
    "H200": dict(bf16_tflops=989.5, fp8_tflops=1979, fp32_tflops=67,
                 memory_gb=141, hbm_GBps=4800, nvlink_GBps=450,
                 pcie_GBps=64, nic_gbps=400),
    "B300": dict(bf16_tflops=2250, fp8_tflops=4500, fp4_tflops=14000, fp32_tflops=75,
                 memory_gb=270, hbm_GBps=7700, nvlink_GBps=900,
                 pcie_GBps=128, nic_gbps=800),
}


def fields(data, label, required, optional=()):
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be an object")
    missing = set(required) - data.keys()
    extra = data.keys() - set(required) - set(optional)
    if extra or missing:
        raise ValueError(f"{label}: missing {sorted(missing)}, unknown {sorted(extra)}")


def positive(value, label, *, integer=False, maximum=None):
    if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            or integer and type(value) is not int or maximum is not None and value > maximum):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def hardware(data):
    gpu = data.get("gpu") if isinstance(data, dict) else None
    if gpu not in ("H200", "B300"):
        raise ValueError("hardware.gpu must be H200 or B300")
    defaults = dict(DEVICES[gpu], compute_efficiency=0.9, memory_efficiency=0.9,
                    network_efficiency=0.9, reserve_gib=4, gpus_per_node=8)
    fields(data, "hardware", ("gpu",), (*defaults, "node_nic_gbps", "dense_tflops", "shared_hbm",
                                         "device_id", "software_id", "condition_id"))
    if type(data.get("shared_hbm", False)) is not bool:
        raise ValueError("hardware.shared_hbm must be boolean")
    # The table declares a peak for an exact issued instruction and accumulator.
    # Conversion and packing proxies remain on the device's vector FP32 rate.
    combinations = data.get("dense_tflops", {})
    allowed = {f"{compute}+{accumulate}" for compute in (*BITS, "tf32")
               for accumulate in ACCUMULATORS if compute != "fp4" or gpu == "B300"}
    fields(combinations, "hardware.dense_tflops", (), allowed)
    for pair, peak in combinations.items():
        positive(peak, f"dense_tflops.{pair}")
    result = {**defaults, **data}
    for key in ("device_id", "software_id", "condition_id"):
        if key in result and (not isinstance(result[key], str) or not result[key].strip()):
            raise ValueError(f"invalid hardware.{key}")
    for key in (*defaults, "node_nic_gbps"):
        if key not in result:
            continue
        if key == "reserve_gib" and type(result[key]) in (int, float) and result[key] == 0:
            continue
        positive(result[key], key, integer=key == "gpus_per_node",
                 maximum=1 if key.endswith("_efficiency") else None)
    result.setdefault("node_nic_gbps", result["gpus_per_node"] * result["nic_gbps"])
    if result["reserve_gib"] * 2**30 >= result["memory_gb"] * 10**9:
        raise ValueError("reserve_gib leaves no GPU memory")
    return result


def _observations(table, device):
    if table is None:
        return {}
    fields(table, "microbenchmarks", ("source", "points"))
    if table["source"] != "isolated_microbenchmark" or not all(
            device.get(k) for k in ("device_id", "software_id", "condition_id")):
        raise ValueError("isolated_microbenchmark requires device_id, software_id and condition_id")
    if not isinstance(table["points"], list) or not table["points"]:
        raise ValueError("missing isolated microbenchmark points")
    samples = {}
    for point in table["points"]:
        fields(point, "point", ("key", "groups_ns", "warmup", "resolution_ns", "timestamps", "counters"))
        key, values = point["key"], point["groups_ns"]
        if not isinstance(key, str) or key in samples or not isinstance(values, list) or not values:
            raise ValueError("invalid or duplicate isolated point")
        for group in values:
            if not isinstance(group, list):
                raise ValueError("groups_ns must be nested arrays")
            for value in group:
                positive(value, "groups_ns")
        positive(point["warmup"], "warmup", integer=True)
        positive(point["resolution_ns"], "resolution_ns")
        if point["timestamps"] is not True or point["counters"] is not True:
            raise ValueError("independent timestamps and counters required")
        samples[key] = point
    return samples


def traffic(comm, rank, width, node, cp=1):
    """Per-rank outgoing bytes. Equal incoming bytes use the other direction."""
    amount, size = comm["bytes"], comm["group_size"]
    kind = comm["collective"]
    if kind == "p2p":
        if comm["domain"] == "host":
            return {"pcie": amount}
        if comm["domain"] == "cp":
            cp = comm.get("cp_size", cp)
            return {"nvlink" if node % cp == 0 else "nic": amount}
        other = comm["target_pp_rank"]
        if rank == other:
            return {}
        first, last = sorted((rank, other))
        # All corresponding rank pairs must fit for an exclusively local transfer.
        local = first * width // node == ((last + 1) * width - 1) // node
        return {"nvlink" if local else "nic": amount}
    if size == 1:
        return {}
    stride = comm["stride"]
    # Contiguous, equally populated islands. Use a flat inter-node ring for
    # irregular alignments instead of assuming a fractional GPU per island.
    local = 1
    if node % (size * stride) == 0:
        local = size
    elif node % stride == 0 and (size * stride) % node == 0:
        local = node // stride
    if kind == "all_to_all":
        intra = amount * (local - 1) / size
        inter = amount * (size - local) / size
    elif kind in ("reduce_scatter", "all_gather", "all_reduce"):
        # Reduce-scatter locally, reduce across equal shard owners, then gather.
        factor = 2 if kind == "all_reduce" else 1
        intra = factor * amount * (local - 1) / local
        inter = factor * amount * (size - local) / (local * size)
    else:
        raise ValueError(f"unknown collective {kind}")
    return {link: value for link, value in (("nvlink", intra), ("nic", inter)) if value}


class Services:
    """Translate one issued operator or communication primitive into ns."""

    def __init__(self, config, table=None, catalog=False):
        device = config["hardware"]
        training = config["training"]
        self.node = device["gpus_per_node"]
        self.width = training["world_size"] // training["pp"]
        self.work_by_rank = [Counter() for _ in range(training["pp"])]
        self.cp = training["cp"]
        self.peaks = {key[:-7]: value * 1000 for key, value in device.items()
                      if key.endswith("_tflops") and key != "dense_tflops"}
        self.peaks.update({pair: value * 1000 for pair, value in device.get("dense_tflops", {}).items()})
        self.policy = config["model"].get("precision_policy")
        occupancy = min(training["world_size"], self.node)
        self.peaks.update(hbm=device["hbm_GBps"], nvlink=device["nvlink_GBps"],
                          pcie=device["pcie_GBps"],
                          nic=min(device["nic_gbps"], device["node_nic_gbps"] / occupancy) / 8)
        self.efficiency = {name: device["compute_efficiency"] for name in self.peaks}
        self.efficiency.update(hbm=device["memory_efficiency"])
        self.hbm_capacity = None
        if device.get("shared_hbm"):
            if table is not None:
                raise ValueError("shared_hbm requires theoretical services without microbenchmarks")
            self.hbm_capacity = self.peaks["hbm"] * self.efficiency["hbm"]
        for link in ("nvlink", "nic", "pcie"):
            self.efficiency[link] = device["network_efficiency"]
        self.measured = _observations(table, device)
        self.used = set()
        self.priced = 0
        self.hits = 0
        self.catalog = {} if catalog else None
        # condition_id identifies the measured layout, residency, clocks and power.
        condition = device.get("condition_id")
        self.context = dict(hardware=device["gpu"], device=device.get("device_id"),
                            software=device.get("software_id"), kernel_version="flash.v1",
                            layout=condition, cache=condition, residency=condition,
                            clock=condition, power=condition, stream="isolated",
                            precision=config["model"]["precision"], distribution=training["framework"])
        self.topology = dict(peaks=self.peaks, gpus_per_node=self.node)

    def compute_key(self, spec):
        dtype = spec["dtype"]
        if "conversion" in spec:
            return dtype
        accumulate = spec.get("accumulate", "fp32")
        pair = f"{dtype}+{accumulate}"
        if pair in self.peaks:
            return pair
        if accumulate == "fp32" and dtype in self.peaks:
            return dtype
        raise ValueError(f"unsupported dense precision for {spec['name']}: "
                         f"no hardware.dense_tflops peak for {pair}")

    def price(self, descriptor, spec, rank, is_transfer):
        if is_transfer:
            work = traffic(spec, rank, self.width, self.node, self.cp)
            # A causal halo has an interior rank reading its outgoing slice
            # and writing its incoming slice, except in a two-rank group.
            # PP charges its other endpoint to the target stage separately.
            duplex = spec["collective"] != "p2p" or (
                spec["domain"] == "cp" and spec.get("cp_size", self.cp) > 2)
            work["hbm"] = sum(work.values()) * (2 if duplex else 1)
            ports = tuple(k for k in work if k != "hbm")
            wire_ns = sum(work[k] / self.peaks[k] / self.efficiency[k] for k in ports)
            minimum = max((work[k] / self.peaks[k] for k in ports), default=0)
            body = max(wire_ns, work["hbm"] / self.peaks["hbm"] / self.efficiency["hbm"])
        else:
            dtype = self.compute_key(spec)
            work = {dtype: spec["flops"], "hbm": spec["bytes"]}
            ports = ()
            # Cast, packing and scale instructions use a vector-rate proxy.
            # Only mathematical FLOPs contribute to the physical resource bound.
            minimum = 0 if "conversion" in spec else float(
                lower_bound(({dtype: spec["flops"]},), self.peaks))
            body = max(work[k] / self.peaks[k] / self.efficiency[k] for k in work)
        self.priced += 1
        if self.catalog is not None or self.measured:
            primitive = {k: v for k, v in spec.items()
                         if k not in ("before_op", "timing", "target_layer", "target_pp_rank",
                                      "precision_id", "once_per_step", "after_first_wave")}
            entry = dict(self.context, kind="communication" if is_transfer else "operator",
                         stage=descriptor, primitive=primitive, kernel=spec["name"],
                         topology=self.topology if is_transfer else "local", links=ports)
            if not is_transfer:
                entry.update(precision=spec["dtype"], accumulate=spec.get("accumulate", "fp32"))
            key = sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
            if self.catalog is not None:
                self.catalog[key] = entry
            if key in self.measured:
                point = self.measured[key]
                observed = dict(key=entry, version="isolated.v1", groups=point["groups_ns"],
                                meta=dict(point, independent=True))
                body, _, _ = estimate(observed, "isolated.v1")
                if body < minimum:
                    raise ValueError(f"isolated point faster than resource limit: {key}")
                self.used.add(key)
                self.hits += 1
        return math.ceil(body), Counter(work), ports
