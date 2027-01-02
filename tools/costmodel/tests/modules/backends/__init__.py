"""Independent backend contracts, discoverable with standard unittest.

Run from tools/costmodel, for example:

    timeout -s KILL 150s python -B -m tests.modules.backends simulator package.module:factory
    timeout -s KILL 150s python -B -m unittest tests.modules.backends.test_simulator
    timeout -s KILL 150s python -B -m unittest discover -s tests/modules/backends -t . -k Boundary

The first command checks one implementation and fails on skips. Use -k
Interface, Behavior or Boundary to run just that level. For ordinary discovery
or to omit the factory argument, set COSTMODEL_TEST_SIMULATOR to the import
path of a zero-argument factory (package.module:Class or package.module:factory).
The other suffixes are EXTRACTION, CALIBRATION, SEARCH, RANK_COMPILER, SCHEDULE
and EVALUATION. Each test gets a new instance. Input and reference checks run
unconditionally. In ordinary discovery an unset binding skips backend calls.
A broken import or a failing constructor is a test error.
"""

import os
import unittest
from pkgutil import resolve_name


def backend(name):
    variable = f"COSTMODEL_TEST_{name}"
    factory = os.environ.get(variable)
    if factory is None:
        raise unittest.SkipTest(f"Set {variable} to the real backend factory")
    return resolve_name(factory)()
