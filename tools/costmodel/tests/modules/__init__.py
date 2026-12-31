"""Independent CostModel tests. Run from tools/costmodel.

    timeout -s KILL 150s python -B -m unittest discover -s tests/modules -t .
    timeout -s KILL 150s python -B -m unittest tests.modules.test_workload
    timeout -s KILL 150s python -B -m unittest discover -s tests/modules -t . -k Behavior

Select Interface for input and output contracts, Behavior for hand-computed
examples, or Integration for multi-stage and full model regressions.
See backend_cases.py for the independently bindable tests of future backends.
"""
