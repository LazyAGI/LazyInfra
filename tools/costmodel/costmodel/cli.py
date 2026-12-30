"""Build and inspect the two portable IRs from a Flow program."""

import argparse
import json
from pathlib import Path

from costmodel.common.io import read, write
from costmodel.compiler import distribute
from costmodel.ir import GradientTargets, Mesh, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("build", "lower"):
        cmd = sub.add_parser(name)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("config", type=Path)
        cmd.add_argument("-o", type=Path, required=True)
        for axis, field in Mesh.__dataclass_fields__.items():
            if axis == "sp":
                cmd.add_argument("--sp", action="store_true")
            else:
                cmd.add_argument("--" + axis.replace("_", "-"), type=int, default=field.default)
    cmd = sub.add_parser("show")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("keys", nargs="*")
    args = p.parse_args()
    if args.command == "show":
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
            write(args.o / "model.json.gz", model.portable())
        else:
            model = read(args.source)
            for key in ("inputs", "symbols", "arguments"):
                field = "input_specs" if key == "inputs" else key
                if key in config and config[key] != model[field]:
                    p.error(f"{key} differ from bound Model IR, rebuild from the Flow source")
        mesh = Mesh(**{a: getattr(args, a) for a in Mesh.__dataclass_fields__})
        ir = distribute(model, mesh, training)
        write(args.o / "distributed.json.gz", ir)
        result = ir["summary"]
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
