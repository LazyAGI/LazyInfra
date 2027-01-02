"""Run one selected backend. Any skipped case makes this command fail."""

import argparse
import os
import unittest
from pathlib import Path


def main():
    modules = sorted(path.stem[5:] for path in Path(__file__).parent.glob("test_*.py"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", choices=modules)
    parser.add_argument(
        "factory", nargs="?", help="zero-argument package.module:factory"
    )
    parser.add_argument("-k", choices=("Interface", "Behavior", "Boundary"))
    args = parser.parse_args()
    variable = f"COSTMODEL_TEST_{args.module.upper()}"
    if args.factory:
        os.environ[variable] = args.factory
    if not os.environ.get(variable):
        parser.error(f"supply a factory or set {variable}")

    loader = unittest.TestLoader()
    if args.k:
        loader.testNamePatterns = [f"*{args.k}.test_*"]
    suite = loader.loadTestsFromName(f"{__package__}.test_{args.module}")
    if not suite.countTestCases():
        parser.error("no matching test cases")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.skipped:
        parser.exit(
            1, f"Backend verification incomplete: {len(result.skipped)} skipped\n"
        )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
