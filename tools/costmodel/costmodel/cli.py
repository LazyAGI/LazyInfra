"""Build and inspect the two portable IRs from a Flow program."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import monotonic_ns

from costmodel import CostModel, load_request
from costmodel import native as n
from costmodel.common.io import read, write, write_pair
from costmodel.compiler import partition
from costmodel.ir import GradientTargets, Mesh, trace

AXES = Mesh.option_names()


def prediction_summary(prediction):
    rows = []
    plans = Counter()
    for item in prediction.outcomes:
        row = {
            "candidate": item.candidate_id,
            "stage": item.stage,
            "reason": item.reason,
        }
        if item.strategy_index is not None:
            row["strategy_index"] = item.strategy_index
        if item.result is not None:
            plan = item.result.plan
            plans[item.candidate_id] += 1
            row.update(
                plan_id=plan.plan_id,
                strategy=plan.strategy,
                status=item.result.status.name,
                mock=item.result.mock,
            )
        rows.append(row)
    return {
        "mock": prediction.mock,
        "real_ir": ["ModelIR", "PartitionedIR"] if prediction.graphs else ["ModelIR"],
        "models": [
            {"entry": m.entry, "nodes": m.node_count} for m in prediction.models
        ],
        "by_microbatch": list(prediction.by_microbatch),
        "graphs": [
            {
                "candidate": g.candidate_id,
                "mock": g.mock,
                "placement": "placeholder",
                "devices": list(g.candidate.device_by_rank),
                "phases": [part.phase_count for part in g.partitions],
                "plans": plans[g.candidate_id],
            }
            for g in prediction.graphs
        ],
        "batch_sizes": list(prediction.batch_sizes),
        "outcomes": rows,
        "calls": prediction.calls,
        "stage_ns": prediction.stage_ns,
        "native_elapsed_ns": prediction.elapsed_ns,
        "cache": prediction.cache,
        "cache_hits": prediction.cache_hits,
        "cache_misses": prediction.cache_misses,
    }


def _predict(args):
    from costmodel.supervision import execute

    def prepare():
        start = monotonic_ns()
        cache = not args.no_cache
        n._progress("prepare", "start", 1, cache, 0, 0)
        try:
            request = load_request(
                args.source,
                args.config,
                mock=args.mock,
                batch_size=args.batch_size,
                cache=cache,
            )
        except BaseException:
            n._progress("prepare", "error", 1, cache, 0, 0)
            raise
        n._progress("prepare", "done", 1, cache, 0, 0)
        return n._predict_prepared(
            CostModel.mock()._driver, request, monotonic_ns() - start
        )

    def predict():
        report = n._request_boundary(prepare)
        print(
            json.dumps(prediction_summary(report), indent=2, ensure_ascii=False),
            flush=True,
        )
        return report

    execute(predict, source=args.source, config=args.config)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("build", "lower"):
        cmd = sub.add_parser(name)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("config", type=Path)
        cmd.add_argument("-o", type=Path, required=True)
        for axis in sorted(AXES):
            if axis == "sp":
                cmd.add_argument("--sp", action="store_true")
            else:
                cmd.add_argument("--" + axis.replace("_", "-"), type=int)
    cmd = sub.add_parser(
        "predict", help="run the pipeline with mock rank work and simulation"
    )
    cmd.add_argument("source", type=Path)
    cmd.add_argument("config", type=Path)
    cmd.add_argument("--mock", action="store_true", required=True)
    cmd.add_argument("--batch-size", type=int)
    cmd.add_argument("--no-cache", action="store_true")
    cmd = sub.add_parser("show")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("keys", nargs="*")
    args = p.parse_args()
    if args.command == "predict":
        return _predict(args)
    elif args.command == "show":
        result = read(args.source)
        for k in args.keys:
            result = result[int(k)] if isinstance(result, list) else result[k]
    else:
        config = read(args.config)
        training = config.get("training", {})
        if args.command == "build":
            model = trace(
                args.source.read_text(encoding="utf8"),
                config["inputs"],
                symbols=config.get("symbols"),
                arguments=config.get("arguments"),
                goals=GradientTargets.from_training(training),
            )
        else:
            model = read(args.source)
            for key in ("inputs", "symbols", "arguments"):
                field = "input_specs" if key == "inputs" else key
                if key in config and json.dumps(config[key], sort_keys=True) != json.dumps(model[field], sort_keys=True):
                    p.error(
                        f"{key} differ from bound Model IR, rebuild from the Flow source"
                    )
        mesh = Mesh(
            **{a: getattr(args, a) for a in AXES if getattr(args, a) is not None}
        )
        ir = partition(model, mesh, training)
        target = args.o / "distributed.json.gz"
        if args.command == "build":
            write_pair(args.o / "model.json.gz", model, target, ir)
        else:
            write(target, ir)
        result = ir["summary"]
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
