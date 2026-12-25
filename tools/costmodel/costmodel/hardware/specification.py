"""Hardware specifications, single-direction volumes and isolated evidence intake."""
import math

from ..model.precision import ACCUMULATORS, BITS
from ..common.units import ratio
from collections.abc import Mapping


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
    if not isinstance(data, Mapping):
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
    gpu = data.get("gpu") if isinstance(data, Mapping) else None
    if gpu not in ("H200", "B300"):
        raise ValueError("hardware.gpu must be H200 or B300")
    defaults = dict(DEVICES[gpu], compute_efficiency=0.9, memory_efficiency=0.9,
                    network_efficiency=0.9, reserve_gib=4, gpus_per_node=8)
    fields(data, "hardware", ("gpu",), (*defaults, "node_nic_gbps", "dense_tflops", "shared_hbm",
                                         "device_id", "software_id", "condition_id", "host_service"))
    if "host_service" in data:
        fields(data["host_service"], "hardware.host_service", ("fp32_Gflops", "memory_GBps"))
        for key, rate in data["host_service"].items():
            positive(rate, "host_service." + key)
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
    amount, size = ratio(comm["bytes"]), comm["group_size"]
    kind = comm["collective"]
    if kind in ("p2p", "Send"):
        if comm["domain"] == "host":
            return {"pcie": amount}
        if comm["domain"] == "cp":
            cp = comm.get("cp_size", cp)
            return {"nvlink" if node % cp == 0 else "nic": amount}
        other = comm["destination"] if "destination" in comm else comm["target_pp_rank"]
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
