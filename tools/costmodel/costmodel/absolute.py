"""Predict one Flash training update from configuration and device ceilings."""

import argparse
from collections import defaultdict
from itertools import repeat
import json
import math
from pathlib import Path

from .common.units import NS_PER_MS, NS_PER_SECOND
from .hardware.roofline import Services, fields, hardware, positive
from .model.precision import validate_policy
from .simulation.absolute_pipeline import Stage, replay


def _packed(train):
    packed = train["packed"]
    wave_fields = ("microbatch_positions", "microbatch_cp", "microbatch_head_rows")
    fields(packed, "training.packed", ("microbatches", "positions_per_dp"), wave_fields)
    waves = positive(packed["microbatches"], "packed.microbatches", integer=True)
    total = positive(packed["positions_per_dp"], "packed.positions_per_dp", integer=True)
    quantum = train["cp"] * train["micro_batch_size"]
    max_size = train["sequence_length"] * train["micro_batch_size"]
    if total % quantum or not waves * quantum <= total <= waves * max_size:
        raise ValueError("packed positions must fit the microbatches and be divisible by cp * micro_batch_size")
    for field in wave_fields:
        if field not in packed:
            continue
        values = packed[field]
        if (not isinstance(values, list) or len(values) != waves
                or any(type(value) is not int for value in values)):
            raise ValueError(f"{field} must contain one integer per wave")
    if "microbatch_positions" in packed:
        sizes = packed["microbatch_positions"]
        if sum(sizes) != total or any(not 0 < s <= max_size or s % quantum for s in sizes):
            raise ValueError("microbatch_positions must match the count, total, capacity and CP layout")
        mode = "explicit"
    else:
        rows, tail = divmod(total // quantum, waves)
        sizes = [(rows + int(i < tail)) * quantum for i in range(waves)]
        mode = "balanced"
    result = dict(mode=mode, nominal_positions=train["global_batch_size"] * train["sequence_length"],
                  physical_positions=total * train["dp"], positions_per_dp=total,
                  microbatch_positions=sizes)
    if "microbatch_cp" in packed:
        # Position counters are in static DP units. Regroup the same local
        # rows across a wave, preserving the stage width and total tokens.
        width = train["dp"] * train["cp"]
        for cp, size in zip(packed["microbatch_cp"], sizes):
            if cp <= 0 or width % cp or size // train["cp"] * cp > max_size:
                raise ValueError("microbatch_cp must divide stage width and fit sequence_length")
        result["microbatch_cp"] = packed["microbatch_cp"]
    if "microbatch_head_rows" in packed:
        if any(not 0 <= m <= size // train["cp"]
               for m, size in zip(packed["microbatch_head_rows"], sizes)):
            raise ValueError("microbatch_head_rows must fit each local microbatch")
        result["microbatch_head_rows"] = packed["microbatch_head_rows"]
    return result


def _training(data):
    required = ("framework", "world_size", "global_batch_size", "sequence_length")
    degrees = dict(tp=1, cp=1, ep=1, pp=1, vpp=1, micro_batch_size=1)
    overlap = dict(overlap_p2p_comm=True, overlap_p2p_comm_warmup_flush=True,
                   overlap_grad_reduce=False, overlap_param_gather=False,
                   forward_prefetch=False, backward_prefetch=False)
    fields(data, "training", required, (*degrees, *overlap, "effective_tokens_per_step", "packed"))
    train = {**degrees, **overlap, **data}
    if train["framework"] not in ("titan", "megatron"):
        raise ValueError("framework must be titan or megatron")
    for key in (*required[1:], *degrees):
        positive(train[key], key, integer=True)
    for key in overlap:
        if type(train[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    world, pp, cp = train["world_size"], train["pp"], train["cp"]
    if train["tp"] != 1 or world % (pp * cp):
        raise ValueError("requires tp=1 and world_size divisible by pp * cp")
    if train["sequence_length"] % cp or 40 % (pp * train["vpp"]):
        raise ValueError("cp must divide sequence_length and pp * vpp must divide 40")
    if (world // pp) % train["ep"] or 384 % train["ep"]:
        raise ValueError("ep must divide both the stage width and 384")
    train["dp"] = world // (pp * cp)
    local_batch = train["dp"] * train["micro_batch_size"]
    packing = _packed(train) if "packed" in train else None
    if packing:
        train["waves"] = len(packing["microbatch_positions"])
        tokens = packing["physical_positions"]
    else:
        if train["global_batch_size"] % local_batch:
            raise ValueError("global_batch_size must be divisible by dp * micro_batch_size")
        train["waves"] = train["global_batch_size"] // local_batch
        tokens = train["global_batch_size"] * train["sequence_length"]
    positive(train.setdefault("effective_tokens_per_step", tokens), "effective_tokens_per_step",
             maximum=tokens)
    return train, packing


def _workloads(config, packing):
    """Compile each distinct local shape, preserving the global update schedule."""
    from .model.absolute_flash import build_flash_workload, engram_references

    train = config["training"]
    if not packing:
        return [(range(train["waves"]), build_flash_workload(config))]
    by_shape = defaultdict(list)
    if "microbatch_head_rows" in packing and "head_rows" in config["model"]:
        raise ValueError("use either model.head_rows or packed.microbatch_head_rows")
    group_sizes = packing.get("microbatch_cp", repeat(train["cp"]))
    selected = packing.get("microbatch_head_rows", repeat(None))
    for wave, (size, cp, head_rows) in enumerate(zip(packing["microbatch_positions"], group_sizes, selected)):
        by_shape[size // train["cp"], cp, head_rows].append(wave)
    docs = config["model"].get("document_lengths", [train["sequence_length"]])
    if (not isinstance(docs, list) or any(type(n) is not int or n <= 0 for n in docs)
            or sum(docs) != train["sequence_length"]):
        raise ValueError("packed document_lengths must sum to nominal sequence_length")
    packs = []
    for (local, cp, head_rows), indices in sorted(by_shape.items(), reverse=True):
        length = local * cp // train["micro_batch_size"]
        # Document boundaries are a common template, projected onto each pack.
        ends = [0]
        offset = 0
        for n in docs:
            offset += n
            ends.append(offset * length // train["sequence_length"])
        actual_docs = [b-a for a, b in zip(ends, ends[1:]) if b > a]
        model = dict(config["model"], document_lengths=actual_docs)
        if head_rows is not None:
            model["head_rows"] = head_rows
        # Flash sizes cumulative state from the actual number of microbatches.
        replicas = train["dp"] * train["cp"] // cp
        batch = train["waves"] * replicas * train["micro_batch_size"]
        actual = dict(train, sequence_length=length, global_batch_size=batch, cp=cp, dp=replicas)
        packs.append((indices, actual, model))

    # A shorter local wave can span longer documents after CP regrouping.
    # Only sparse step state uses this bound. Lookup traffic stays per wave.
    max_refs = max(engram_references(actual, model) for _, actual, model in packs)
    variants = []
    for indices, actual, model in packs:
        actual["max_engram_references"] = max_refs
        variants.append((indices, build_flash_workload(dict(config, training=actual, model=model))))
    return variants


def _precision_report(stages, policy, width):
    rows = [row for stage in stages for row in stage.audit]
    counts = {key: sum(stage.conversions[key] for stage in stages) * width
              for key in ("bytes", "instructions", "calls", "service_ns")}
    if policy:
        validate_policy(policy, ((row["name"], row["phase"], row["inputs"] if "compute" in row else ())
                                 for row in rows))
    return dict(templates=len(rows), conversion_totals=counts,
                reused_templates=sum(ref["reused"] for row in rows for ref in row["inputs"].values()))


def predict(config, *, catalog=False, audit=False):
    """Return a conditional estimate. No fit, history lookup or model execution."""

    fields(config, "input", ("training", "hardware", "model"), ("microbenchmarks",))
    if not isinstance(config["model"], dict):
        raise ValueError("model must be an object")
    if "microbenchmarks" in config and config["microbenchmarks"] is None:
        raise ValueError("microbenchmarks must be an object")
    train, packing = _training(config["training"])
    device = hardware(config["hardware"])
    normalized = dict(training=train, hardware=device, model=config["model"])
    variants = _workloads(normalized, packing)
    workload = variants[0][1]
    normalized["model"] = dict(workload["model"])
    if packing:
        normalized["model"]["document_lengths"] = config["model"].get(
            "document_lengths", [train["sequence_length"]])
        if "microbatch_head_rows" in packing:
            normalized["model"].pop("head_rows")
    model_flops = sum(item["model_flops"] // train["waves"] * len(indices)
                      for indices, item in variants)
    services = Services(normalized, config.get("microbenchmarks"), catalog)
    stages = [Stage(rank, train, services, variants) for rank in range(train["pp"])]
    unused = services.measured.keys() - services.used
    if unused:
        raise ValueError(f"unmatched isolated primitives: {sorted(unused)}")
    reports = [stage.report(services.peaks) for stage in stages]
    limit_ms, limiting_rank, resource = max(
        (duration, stage["pp_rank"], key) for stage in reports
        for key, duration in stage["resource_lower_ms"].items())
    peak = max(stage["peak_memory_bytes"] for stage in reports)
    budget = math.floor(device["memory_gb"] * 10**9 - device["reserve_gib"] * 2**30)
    fits = peak <= budget
    ns, path, nodes = replay(stages, train)
    if not ns or not 0 < limit_ms <= ns / NS_PER_MS:
        raise RuntimeError("resource bound inconsistent with schedule")
    physical = packing["physical_positions"] if packing else train["global_batch_size"] * train["sequence_length"]
    effective = train["effective_tokens_per_step"]
    scale = NS_PER_SECOND / ns / train["world_size"]
    result = dict(
        status="ESTIMATED" if fits else "OOM", qualification="PENDING", Q1_Q5="NOT_RUN",
        formal=False, mode="mixed" if services.used else "theoretical", config=normalized,
        measured_keys=sorted(services.used), model_flops=model_flops,
        primitive_templates=dict(measured=services.hits, theoretical=services.priced - services.hits),
        peak_memory_bytes=peak, budget_bytes=budget, lower_bound_ms=limit_ms,
        limiting_resource=dict(pp_rank=limiting_rank, resource=resource),
        upper_tokens_per_second_per_gpu=physical * 1000 / limit_ms / train["world_size"],
        upper_effective_tokens_per_second_per_gpu=effective * 1000 / limit_ms / train["world_size"],
        hypothetical_step_ms=ns / NS_PER_MS, step_ms=ns / NS_PER_MS if fits else None,
        tokens_per_second_per_gpu=physical * scale if fits else None,
        effective_tokens_per_second_per_gpu=effective * scale if fits else None,
        stages=reports, critical_path=path, nodes=nodes,
        precision_summary=_precision_report(stages, normalized["model"]["precision_policy"],
                                            train["world_size"] // train["pp"]),
        warnings=workload["warnings"],
        assumptions=list(workload["assumptions"]) + [
            "One drained update, symmetric ranks per PP group, balanced CP within each wave.",
            "Dense peaks keyed by compute and accumulator, zero launch and link startup, logical HBM traffic.",
            "Conversion instructions use the FP32 vector rate and are excluded from the FLOP bound.",
            "Separate compute and transfer lanes, FIFO shared directional ports.",
            "No additional host processing, allocator fragmentation or cache penalties.",
            "The resource ceiling assumes the specified work and routing.",
        ])
    if device.get("shared_hbm"):
        result["assumptions"].append(
            "No-cache pressure scenario: compute and transfer endpoints share HBM bandwidth "
            "by max-min fairness. SM interference and cache hits are unmeasured.")
    else:
        result["assumptions"].append("Compute and communication have independent HBM bandwidth.")
    if packing:
        result["packing"] = packing
        result["assumptions"].extend([
            "All replicas share each wave's local rows and CP size; contiguous groups reuse the same ranks across PP.",
            "Nominal document boundaries are rescaled to each sequence; per-step sparse state "
            "uses the maximum local reference count times the wave count.",
        ])
        result["warnings"].append(
            "Packed scheduling omits within-wave rank skew, heterogeneous CP groups and migration costs.")
    if audit:
        result["precision_audit"] = [row for stage in stages for row in stage.audit]
    if catalog:
        result["primitive_catalog"] = services.catalog
    return result


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key}")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("--catalog", action="store_true", help="include primitive measurement keys")
    parser.add_argument("--audit", action="store_true", help="include per-operator precision costs")
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        print(json.dumps(predict(data, catalog=args.catalog, audit=args.audit), allow_nan=False,
                         indent=2, ensure_ascii=False))
    except (OSError, ValueError, TypeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
