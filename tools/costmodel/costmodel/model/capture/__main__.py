"""Capture a local, unsharded decoder as a new model version."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from ...common.contracts import Failure
from . import capture_ir


def main(framework=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if framework is None:
        parser.add_argument("framework", choices=("transformers", "ms-swift", "torchtitan"))
    parser.add_argument("config", type=Path, help="Local model directory or configuration file")
    parser.add_argument("output", type=Path, help="New library/<model>/<version>/model.yaml")
    parser.add_argument("--model-type", help="MS-Swift registry key for ambiguous architectures")
    args = parser.parse_args()
    framework = framework or args.framework
    path = args.output.resolve()
    if path.name != "model.yaml" or path.exists() or path.with_name("manifest.json").exists():
        parser.error("Choose a new model.yaml in a separate model version directory")
    if not args.config.exists() or args.model_type and framework != "ms-swift":
        parser.error("Use a local configuration and pass --model-type only for ms-swift")
    if framework == "ms-swift" and args.config.is_file() and args.config.name != "config.json":
        parser.error("Use an MS-Swift model directory or its config.json")
    try:
        options = {}
        if framework == "ms-swift":
            from .ms_swift import factory
            options["model_type"] = args.model_type
        elif framework == "torchtitan":
            from .torchtitan import factory
        else:
            from .transformers import factory
        build = factory(args.config.resolve(), path.parent.parent.name, path.parent.name, **options)
        draft = capture_ir(build, library=path.parent.parent.parent)
    except (ImportError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"{framework}: {exc}\n")
    if isinstance(draft, Failure):
        parser.exit(2, f"{draft.status}({draft.reason}) {draft.location} {draft.actual or draft.required}\n")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / path.name
            staged.write_text(draft.yaml, encoding="utf-8")
            path.hardlink_to(staged)
    except OSError as exc:
        parser.exit(2, f"{path}: {exc}\n")


if __name__ == "__main__":
    main()
