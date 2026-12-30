"""One CPU-only prediction from a structural bundle and candidate inputs."""
import argparse
import json
from pathlib import Path
import sys
from time import monotonic

from costmodel.common.contracts import Failure, loads, unique_object as _unique
from costmodel.prediction import CostModel, predict
from costmodel.common.deadline import bounded
from costmodel.planning.archive import _save, load_schedule
from costmodel.report import readable, summary


@bounded
def main():
    parser = argparse.ArgumentParser(prog="costmodel", description=__doc__)
    parser.add_argument("action", choices=("predict", "modalities"))
    parser.add_argument("--input", type=Path, required=True, help="Task, training, hardware and catalogs JSON")
    parser.add_argument("--bundle", type=Path, help="ModelBundle snapshot instead of task.model")
    parser.add_argument("--allow-static", action="store_true", help="Allow conditional static estimates")
    parser.add_argument("--records", type=Path, help="Validation records read after prediction")
    parser.add_argument("--schedule", type=Path, help="Lock a complete Schedule snapshot")
    parser.add_argument("--without-services", action="store_true")
    parser.add_argument("--export", type=Path, help="Write the prediction to a new snapshot file")
    args = parser.parse_args()
    try:
        start = monotonic()
        raw = json.loads(args.input.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        if args.action == "modalities":
            if any((args.bundle, args.records, args.schedule, args.export, args.without_services)):
                parser.error("modalities accepts a complete input JSON and --allow-static")
            if not args.allow_static:
                parser.error("conditional modality estimates require --allow-static")
            result = CostModel().predict_modalities(raw)
            print(json.dumps(readable(result), ensure_ascii=False, indent=2), flush=True)
            print(f"End-to-end seconds {monotonic()-start:.6f}", file=sys.stderr)
            return int(isinstance(result, Failure))
        bundle = loads(args.bundle.read_text(encoding="utf-8")) if args.bundle else None
        schedule = load_schedule(args.schedule) if args.schedule else None
        result = predict(raw, bundle=bundle, schedule=schedule, allow_static=args.allow_static,
                         without_services=args.without_services)
        report = summary(result, args.records)
        if not isinstance(result, Failure):
            report["planning"] = result.coverage
        text = json.dumps(readable(report), ensure_ascii=False, indent=2)
        if args.export:
            _save(args.export, result, verify=True)
        print(text)
        return int(isinstance(result, Failure))
    except (TypeError, ValueError, LookupError, OSError, AttributeError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
