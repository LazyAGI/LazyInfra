"""One CPU-only prediction from a structural bundle and candidate inputs."""
import argparse
import json
from pathlib import Path
import sys

from costmodel.common.contracts import Failure, dumps, loads
from costmodel.prediction import predict
from costmodel.planning.archive import load_schedule
from costmodel.report import readable, summary


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def main():
    parser = argparse.ArgumentParser(prog="costmodel", description=__doc__)
    parser.add_argument("action", choices=("predict",))
    parser.add_argument("--input", type=Path, required=True, help="Task, training, hardware and catalogs JSON")
    parser.add_argument("--bundle", type=Path, help="ModelBundle snapshot instead of task.model")
    parser.add_argument("--allow-static", action="store_true", help="Allow conditional static estimates")
    parser.add_argument("--records", type=Path, help="Validation records read after prediction")
    parser.add_argument("--schedule", type=Path, help="Lock a complete Schedule snapshot")
    parser.add_argument("--without-services", action="store_true")
    parser.add_argument("--export", type=Path, help="Write the prediction to a new snapshot file")
    args = parser.parse_args()
    try:
        raw = json.loads(args.input.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        bundle = loads(args.bundle.read_text(encoding="utf-8")) if args.bundle else None
        schedule = load_schedule(args.schedule) if args.schedule else None
        result = predict(raw, bundle=bundle, schedule=schedule, allow_static=args.allow_static,
                         without_services=args.without_services)
        if args.export:
            saved = dumps(result)
            if loads(saved) != result:
                raise ValueError("snapshot round trip failed")
            with args.export.open("x", encoding="utf-8") as output:
                output.write(saved)
        report = summary(result, args.records)
        if not isinstance(result, Failure):
            report["planning"] = result.coverage
        print(json.dumps(readable(report), ensure_ascii=False, indent=2))
        return int(isinstance(result, Failure))
    except (TypeError, ValueError, LookupError, OSError, AttributeError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
