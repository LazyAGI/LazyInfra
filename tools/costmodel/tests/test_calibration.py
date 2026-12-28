"""Synthetic service observations with exact, fitted and interpolated costs."""
from collections import Counter
from fractions import Fraction

from costmodel.hardware.calibration import line
from costmodel.hardware.performance import PerformanceModel, reserve_engines, weighted_rates
from tests import FieldChecks


def demand(size):
    return {"wire": size, "src": size, "dst": size}


def check(size, ns):
    return dict(id=f"check-{size}", x=size, window_ns=ns, independent=True,
                observed=dict(ns=ns, totals=demand(size), progress=1))


class CalibrationTests(FieldChecks):
    def setUp(self):
        key = dict(device="g0", hardware="h1", topology="t", software="s", precision="BF16",
                   layout="C", kernel="copy", kernel_version=1, stage="body", cache="cold",
                   residency=1, distribution="uniform", stream="default", clock=1500, power=200,
                   kind="transfer", direction="forward", path=2, protocol="p", channels=1,
                   size=200, transport="dma", mode="cut")
        metadata = dict(warmup=5, resolution_ns=1, timestamps=[0, 1000],
                        markers=[[0, 5], [100, 205], [200, 405]], counters=["wire"],
                        independent=True, synchronized=True)
        self.stage = dict(key=key, discrete={"engines": 1}, workspace=12,
                          essential=[{"wire": 200}], peaks={"wire": 15, "src": 32, "dst": 32})
        self.points = [
            dict(id=name, version="v1", key=dict(key, size=size), groups=[[ns] * 30 for _ in range(3)],
                 fixed=(0, 1, 0), totals=demand(size), workspace=12, meta=metadata)
            for name, size, ns in (("left", 50, 6), ("right", 250, 26))
        ]
        self.fit = dict(id="fit", version="v1", key=key, axis="size", points=["left", "right"],
                        interval=[50, 251], physical=15, workspace_bound=24, checks=[check(150, 16)],
                        coverage=["short", "saturation", "switch_left", "switch_right",
                                  "one_way", "two_way", "single", "shared"])

    def test_repeated_sizes_have_equal_weight(self):
        # The two observations at size 1 contribute their mean, 3, once.
        self.assertEqual(line([(1, 1), (1, 5), (2, 6), (3, 7)]), (2, Fraction(4, 3)))

    def test_residual_capacity_keeps_exact_demands(self):
        limits = dict(a=Fraction(1, 2), b=Fraction(3, 4))
        for amount in (0.1, "0.1", Fraction(1, 10)):
            rates = weighted_rates([dict(a=1, b=amount), dict(b=1)], limits, (1, 1), (1, 1))
            self.assertEqual(rates, (Fraction(1, 2), Fraction(7, 10)))

    def test_engine_counts_within_and_across_stages(self):
        key = (0, "tx")
        for engines, control in (({key: 2}, "tx"), ("tx", {key: 2})):
            stage = dict(engines=engines, control=control, nic="tx")
            slots = Counter()
            reserve_engines(0, [stage, dict(engines={key: 2})], slots)
            self.assertEqual(slots, {key: 3})
        for invalid in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                reserve_engines(0, [dict(engines={key: invalid})], Counter())

    def test_typed_measurement_and_lookup(self):
        left, right = self.points
        right["meta"] = dict(right["meta"], independent="false")
        model = PerformanceModel.build(dict(version="v1", points=self.points))
        self.assertEqual(model.disabled["right"], "metadata")
        key = dict(left["key"], kernel_version=True)
        stage = dict(self.stage, key=key, essential=[{"wire": 50}])
        self.assertEqual(model.lookup(stage).status, "PENDING")
        self.assertEqual(model.lookup(dict(stage, key=left["key"])).duration, 6)

    def test_fit_and_exact_point_precedence(self):
        model = PerformanceModel.build(dict(version="v1", points=self.points, fits=[self.fit]))
        profile = model.lookup(self.stage)
        self.assertFields(profile.basis, method="fit", dependencies=("left", "right", "check-150"))
        self.assertFields(profile, duration=21, body=20)
        self.assertEqual(profile.rates["wire"], 10)
        stage = dict(self.stage, key=self.points[0]["key"], essential=[{"wire": 50}])
        exact = model.lookup(stage)
        self.assertEqual(exact.basis.method, "exact")
        self.assertEqual(exact.basis.evidence["clock"], (2, 5))
        self.assertEqual(exact.duration, 6)

    def test_unusable_evidence_retains_physical_bound(self):
        for reason, change in (("fit_capacity", dict(physical=9)), ("coverage", dict(coverage=[])),
                               ("validation", dict(checks=[check(150, 14)]))):
            with self.subTest(reason=reason):
                table = dict(version="v1", points=self.points, fits=[dict(self.fit, **change)])
                profile = PerformanceModel.build(table).lookup(self.stage)
                self.assertFields(profile, status="PENDING", lower=Fraction(200, 15))
                self.assertIsNone(profile.duration)
                self.assertEqual(profile.disabled["fit"], reason)

    def test_unstable_measurement_invalidates_interpolation(self):
        interpolation = dict(self.fit, id="interp", checks=[check(50, 6), check(150, 16), check(250, 26)])
        table = dict(version="v1", points=self.points, interpolation=[interpolation])
        valid = PerformanceModel.build(table)
        self.points[0]["groups"][2] = [7] * 30
        invalid = PerformanceModel.build(table)
        profile = valid.lookup(self.stage)
        self.assertEqual(profile.basis.method, "interpolation")
        self.assertEqual(profile.duration, 21)
        self.assertEqual(invalid.disabled["interp"], "unstable")
        self.assertIsNone(invalid.lookup(self.stage).duration)
