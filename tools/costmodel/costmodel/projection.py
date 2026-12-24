"""Baseline-conditioned full-step estimates from paired service observations."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean, median

from .baseline.projection_graph import fields, phases, pipeline, sequence
from .baseline.stage_engine import simulate
from .baseline.stage_services import services
from .common.units import NS_PER_MS, ms_to_ns, ratio


def calibrate(curves, calibration):
    """Transfer paired source changes onto matching target baseline work sizes."""
    if not isinstance(curves, dict) or not isinstance(calibration, dict):
        raise ValueError("expected curves and calibration objects")
    result = dict(curves)
    for name, spec in calibration.items():
        fields(spec, "base mode pairs")
        mode = spec["mode"]
        if name in result or mode not in ("ratio", "delta"):
            raise ValueError(f"{name}: expected a new curve and ratio or delta mode")
        samples = defaultdict(list)
        for work, before, after in spec["pairs"]:
            work, before, after = map(ratio, (work, before, after))
            if min(work, before, after) <= 0:
                raise ValueError(f"{name}: expected positive paired observations")
            samples[work].append(after / before if mode == "ratio" else after - before)
        points = []
        for work, duration in curves[spec["base"]]:
            values = samples.get(ratio(work))
            if not values:
                raise ValueError(f"{name}: missing source pairs at work {work}")
            estimate = (ratio(duration) * median(values) if mode == "ratio"
                        else ratio(duration) + mean(values))
            if estimate <= 0:
                raise ValueError(f"{name}: nonpositive calibrated service time")
            points.append([work, float(estimate)])
        result[name] = points
    return result


def _step(index, step, platform, curves, model):
    fields(step, "", "phases pipeline wall_ms")
    if ("phases" in step) == ("pipeline" in step):
        raise ValueError("each step requires either nonempty phases or a pipeline")
    if "phases" in step:
        before, after, anchors = phases(sequence(step["phases"], "phases"), platform, model)
    else:
        before, after, anchors = pipeline(sequence(step["pipeline"], "pipeline"), platform, model)
    record = {}
    for label, tasks in (("before", before), ("after", after)):
        result = simulate(platform, f"step{index}.{label}", curves, tasks)
        if label == "before":
            for key, expected in anchors.items():
                if ms_to_ns(result["ends_ms"][key]) != expected:
                    raise ValueError(f"{key}: inconsistent baseline timing or lane contention")
        record[label] = {key: result[key] for key in (
            "endpoint_ns", "endpoint_ms", "critical_path", "nodes", "cross_edges",
            "coverage", "lookups", "d08_matches_full", "graph_sha256",
        )}
    baseline = record["before"]["endpoint_ns"]
    wall = ms_to_ns(step["wall_ms"]) if "wall_ms" in step else baseline
    if wall < baseline:
        raise ValueError("step wall time is shorter than its modeled window")
    delta = record["after"]["endpoint_ns"] - baseline
    record.update(baseline_ms=wall / NS_PER_MS, predicted_ms=(wall + delta) / NS_PER_MS, delta_ns=delta)
    return record


def project(config):
    """Compare equal-work steps, optionally transferring mean template change.

    With wall_ms, preserve the part of the step outside the modeled window.
    Without it, use the simulated endpoints. An explicit target_wall_ms list
    scores a separate set of steps using the templates' mean signed delta.
    """
    fields(config, "platform curves steps", "calibration target_wall_ms")
    platform = config["platform"]
    if not isinstance(platform, str) or not platform:
        raise ValueError("expected a platform name")
    sequence(config["steps"], "steps")
    curves = calibrate(config["curves"], config.get("calibration", {}))
    model, _, _ = services(platform, curves)
    steps = [_step(i, step, platform, curves, model) for i, step in enumerate(config["steps"])]
    if "target_wall_ms" in config:
        baseline = [ms_to_ns(ms) for ms in sequence(config["target_wall_ms"], "target_wall_ms")]
        delta = round(Fraction(sum(s["delta_ns"] for s in steps), len(steps)))
        predicted = [wall + delta for wall in baseline]
    else:
        baseline = [ms_to_ns(s["baseline_ms"]) for s in steps]
        predicted = [wall + s["delta_ns"] for wall, s in zip(baseline, steps)]
    if min(baseline + predicted) <= 0:
        raise ValueError("expected positive baseline and predicted step times")
    total, forecast = sum(baseline), sum(predicted)
    return dict(formal=False, d03_status="PENDING", Q1_Q5="NOT_RUN",
                baseline_sum_ns=total, predicted_sum_ns=forecast,
                baseline_ms=total / len(baseline) / NS_PER_MS,
                predicted_ms=forecast / len(baseline) / NS_PER_MS,
                gain_pct=100 * (total / forecast - 1),
                target_step_baselines_ms=[v / NS_PER_MS for v in baseline],
                target_step_predictions_ms=[v / NS_PER_MS for v in predicted],
                steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON with platform, curves and steps")
    args = parser.parse_args()
    try:
        report = project(json.loads(args.config.read_text(encoding="utf-8")))
    except KeyError as exc:
        parser.error(f"missing field or service {exc}")
    except (OSError, TypeError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
