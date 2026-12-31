"""Independent backend contracts, discoverable with standard unittest.

Run from tools/costmodel, for example:

    timeout -s KILL 150s python -B -m unittest tests.modules.backends.test_simulator
    timeout -s KILL 150s python -B -m unittest discover -s tests/modules/backends -t . -k Boundary

To exercise a real implementation set COSTMODEL_TEST_SIMULATOR to the import
path of a zero-argument factory (package.module:Class or package.module:factory).
The other suffixes are EXTRACTION, CALIBRATION, SEARCH, RANK_COMPILER, SCHEDULE
and EVALUATION. Each test gets a new instance. Input and reference checks run
unconditionally. Only an unset binding skips backend calls, so a broken import
or a failing constructor is a test error.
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
