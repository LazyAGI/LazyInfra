"""Hardware specifications, single-direction volumes and isolated evidence intake."""
import math
from collections import Counter

from ..model.precision import ACCUMULATORS, BITS
from ..common.contracts import check, uint64, validate_fields as fields
from ..common.units import ratio
from collections.abc import Mapping


# Decimal TFLOP/s, GB/s and GB. NVLink and PCIe figures are one-way.
DEVICES = {
    "H800": dict(sm_count=132, bf16_tflops=989.5, fp8_tflops=1979, fp32_tflops=67,
                 memory_gb=80, hbm_GBps=3350, nvlink_GBps=200,
                 pcie_GBps=64, nic_gbps=400),
    "H100": dict(sm_count=132, bf16_tflops=989.5, fp8_tflops=1979, fp32_tflops=67,
                 memory_gb=80, hbm_GBps=3350, nvlink_GBps=450,
                 pcie_GBps=64, nic_gbps=400),
    "H200": dict(sm_count=132, bf16_tflops=989.5, fp8_tflops=1979, fp32_tflops=67,
                 memory_gb=141, hbm_GBps=4800, nvlink_GBps=450,
                 pcie_GBps=64, nic_gbps=400),
    # NVIDIA HGX B300 baseboard: 108 dense FP4 PFLOP/s across 8 GPUs.
    # Unlike FP8/BF16, this column already lists both sparse and dense.
    "B300": dict(sm_count=148, bf16_tflops=2250, fp8_tflops=4500, fp4_tflops=13500, fp32_tflops=75,
                 memory_gb=270, hbm_GBps=7700, nvlink_GBps=900,
                 # HGX B300 exposes eight Gen5 x16 host links. Use raw
                 # one-way bandwidth here, like the other device presets.
                 pcie_GBps=64, nic_gbps=800),
}


def positive(value, label, *, integer=False, maximum=None):
    if (type(value) not in (int, float) or value <= 0 or type(value) is float and not math.isfinite(value)
            or integer and not uint64(value) or maximum is not None and value > maximum):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def hardware(data):
    gpu = data.get("gpu") if isinstance(data, Mapping) else None
    check(isinstance(gpu, str) and gpu.strip(), "missing hardware.gpu")
    defaults = dict(DEVICES.get(gpu, {}), compute_efficiency=0.9, memory_efficiency=0.9, concurrency=2,
                    network_efficiency=0.9, reserve_gib=4, gpus_per_node=8, queue_depth=2)
    required = DEVICES["H200"].keys() - defaults.keys()
    optional = {"node_nic_gbps", "shared_node_nic", "dense_tflops", "shared_hbm", "device_id", "software_id", "condition_id",
                "host_service", "host_queues", "submission_connections", "implementations",
                "sm_limits", "block_limits", "streams", "dma",
                "gemm_tflops", "l2_GBps", "l2_bytes", "fp32_lanes_per_sm", "scalar_tops", "sfu_tops", "cta_GBps",
                "node_pcie_GBps", "kernel_launch_ns", "shared_tensor_cores", "loop_limits"}
    hopper = gpu in ("H100", "H200", "H800")
    if not hopper:
        optional.add("fp4_tflops")
    fields(data, "hardware", ("gpu", *required), optional | defaults.keys(),
           flags=("shared_hbm", "shared_node_nic", "shared_tensor_cores"))
    check(data.get("shared_hbm", True), "shared_hbm=false requires separate read/write resources in MachineSpec")
    positive(data.get("host_queues", 1), "hardware.host_queues", integer=True)
    positive(data.get("submission_connections", 1), "hardware.submission_connections", integer=True, maximum=256)
    host = data.get("host_service", {})
    if "host_service" in data:
        fields(host, "hardware.host_service", ("fp32_Gflops", "memory_GBps"))
    # The table declares a peak for an exact issued instruction and accumulator.
    # Conversion and packing proxies remain on the device's vector FP32 rate.
    combinations = data.get("dense_tflops", {})
    allowed = {f"{compute}+{accumulate}" for compute in (*BITS, "tf32")
               for accumulate in ACCUMULATORS if compute != "fp4" or not hopper}
    fields(combinations, "hardware.dense_tflops", (), allowed)
    # Sustained matrix limits apply to physical implementations, never to
    # vector operations merely stored in the same dtype.
    for key in ("l2_bytes", "l2_GBps", "fp32_lanes_per_sm", "scalar_tops", "sfu_tops", "cta_GBps",
                "kernel_launch_ns"):
        if key in data:
            positive(data[key], "hardware."+key, integer=key in ("l2_bytes", "fp32_lanes_per_sm", "kernel_launch_ns"))
    if "node_pcie_GBps" in data:
        rates = data["node_pcie_GBps"]
        fields(rates, "hardware.node_pcie_GBps", ("H2D", "D2H"))
        for direction, rate in rates.items():
            positive(rate, "hardware.node_pcie_GBps."+direction)
    if "loop_limits" in data:
        limits = data["loop_limits"]
        fields(limits, "loop_limits", ("clock_MHz", "l2_cycles", "dram_cycles", "kernels"))
        for key in ("clock_MHz", "l2_cycles", "dram_cycles"):
            positive(limits[key], "loop_limits."+key)
        kernels = limits["kernels"]
        check(isinstance(kernels, Mapping) and kernels, "missing loop implementations")
        for name, loop in kernels.items():
            fields(loop, name, ("blocks_per_sm",), ("dependent_cycles", "sm_cycles"))
            positive(loop["blocks_per_sm"], name+".blocks_per_sm", integer=True)
            for key in ("dependent_cycles", "sm_cycles"):
                if key in loop:
                    positive(loop[key], name+"."+key)
    formats = {*BITS, "bf16x3", "bf16x9", "tf32"}
    grouped = {f"grouped.{fmt}.{p}" for fmt in formats for p in ("forward", "dx", "dw")}
    limits = data.get("gemm_tflops", {})
    fields(limits, "hardware.gemm_tflops", (), formats | grouped)
    for kind, limit in limits.items():
        positive(limit, "hardware.gemm_tflops."+kind)
    for group, rates in (("host_service", host), ("dense_tflops", combinations)):
        for key, rate in rates.items():
            positive(rate, f"{group}.{key}")
    result = {**defaults, **data}
    for key in ("device_id", "software_id", "condition_id"):
        if key in result and (not isinstance(result[key], str) or not result[key].strip()):
            raise ValueError(f"invalid hardware.{key}")
    for key in sorted(defaults.keys() | required | ({"node_nic_gbps", "fp4_tflops"} & result.keys())):
        if key == "reserve_gib" and type(result[key]) in (int, float) and result[key] == 0:
            continue
        positive(result[key], key, integer=key in ("gpus_per_node", "sm_count", "queue_depth", "concurrency"),
                 maximum=1 if key.endswith("_efficiency") else None)
    result.setdefault("node_nic_gbps", result["gpus_per_node"] * result["nic_gbps"])
    check(result["reserve_gib"] * 2**30 < result["memory_gb"] * 10**9, "reserve_gib leaves no GPU memory")
    return result


def _observations(table, device):
    if table is None:
        return {}
    fields(table, "microbenchmarks", ("source", "points"))
    if table["source"] != "isolated_microbenchmark" or not all(
            device.get(k) for k in ("device_id", "software_id", "condition_id")):
        raise ValueError("isolated_microbenchmark requires device_id, software_id and condition_id")
    check(isinstance(table["points"], list) and table["points"], "missing isolated microbenchmark points")
    samples = {}
    for point in table["points"]:
        fields(point, "point", ("key", "groups_ns", "warmup", "resolution_ns", "timestamps", "counters"))
        key, values = point["key"], point["groups_ns"]
        check(isinstance(key, str) and key not in samples and isinstance(values, list) and values,
              "invalid or duplicate isolated point")
        for group in values:
            check(isinstance(group, list), "groups_ns must be nested arrays")
            for value in group:
                positive(value, "groups_ns")
        positive(point["warmup"], "warmup", integer=True)
        positive(point["resolution_ns"], "resolution_ns")
        check(point["timestamps"] is True and point["counters"] is True, "independent timestamps and counters required")
        samples[key] = point
    return samples


def traffic(comm, rank, width, node, cp=1, *, members=()):
    """Per-rank outgoing bytes. Equal incoming bytes use the other direction."""
    amount = ratio(comm["bytes"])
    check(amount >= 0, "negative traffic")
    size = positive(comm["group_size"], "group_size", integer=True)
    positive(node, "gpus_per_node", integer=True)
    kind = comm["collective"]
    if kind in ("p2p", "Send"):
        if comm["domain"] == "host":
            return {"pcie": amount}
        if comm["domain"] == "cp" and "destination" not in comm:
            cp = positive(comm.get("cp_size", cp), "cp_size", integer=True)
            return {"nvlink" if node % cp == 0 else "nic": amount}
        other = comm["destination"] if "destination" in comm else comm["target_pp_rank"]
        if rank == other:
            return {}
        positive(width, "width", integer=True)
        first, last = sorted((rank, other))
        # All corresponding rank pairs must fit for an exclusively local transfer.
        local = first * width // node == ((last + 1) * width - 1) // node
        return {"nvlink" if local else "nic": amount}
    if members:
        check(len(members) == len(set(members)) == size and rank in members and all(map(uint64, members)),
              "invalid collective members")
    if size == 1:
        return {}
    stride = positive(comm["stride"], "stride", integer=True)
    # Contiguous, equally populated islands. Use a flat inter-node ring for
    # irregular alignments instead of assuming a fractional GPU per island.
    local = 1
    if members:
        islands = Counter(r//node for r in members)
        if kind == "all_to_all" or len(set(islands.values())) == 1:
            local = islands[rank//node]
    elif node % (size * stride) == 0:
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
