import json
from pathlib import Path
import unittest

from costmodel.projection import calibrate, project


def example(name):
    path = Path(__file__).resolve().parents[1] / "examples" / (name + ".json")
    return json.loads(path.read_text(encoding="utf-8"))


class ProjectionTests(unittest.TestCase):
    def test_rank_wait_and_rival_switch(self):
        config = example("projection")
        report = project(config)
        # Critical exchange 10 -> 8. Update replaces 4 by max(1 + 1, 3).
        self.assertEqual((report["baseline_ms"], report["predicted_ms"]), (20, 17))
        self.assertAlmostEqual(report["gain_pct"], 100 * 3 / 17)
        after = report["steps"][0]["after"]
        self.assertIn("1.update.op0.team1.2.0", after["critical_path"])
        self.assertGreater(after["cross_edges"], 0)
        self.assertFalse(report["formal"])
        # Sharing one owner serializes the rival after its broadcast and rows.
        teams = config["steps"][0]["phases"][1]["terms"][0]["after_parallel"]
        teams[1]["ranks"] = [0]
        self.assertEqual(project(config)["predicted_ms"], 19)

    def test_pipeline_template_and_pooled_gain(self):
        config = example("pipeline")
        report = project(config)
        step = report["steps"][0]
        self.assertEqual((step["before"]["endpoint_ms"], step["after"]["endpoint_ms"]), (12, 10))
        self.assertEqual((step["baseline_ms"], step["predicted_ms"]), (14, 12))
        self.assertEqual(report["target_step_predictions_ms"], [13, 17])
        self.assertAlmostEqual(report["gain_pct"], 100 * (34 / 30 - 1))
        # A second, unchanged template halves the transported saving.
        config["steps"].append({"phases": [{"name": "fixed", "rank_ms": [7]}]})
        self.assertEqual(project(config)["target_step_predictions_ms"], [14, 18])
        del config["target_wall_ms"]
        self.assertAlmostEqual(project(config)["gain_pct"], 100 * (21 / 19 - 1))

    def test_contiguous_vs_strided_release(self):
        config = example("projection")
        exchange, tail = config["steps"][0]["phases"]
        # The early rank's original 1 ms wait is charged only once. Shrinking
        # the contiguous group removes it. A strided group has no skew here.
        tail.clear()
        tail.update(name="tail", rank_ms=[10, 0, 0, 0])
        self.assertEqual(project(config)["predicted_ms"], 15)
        exchange["groups"][0]["layout"] = "strided"
        self.assertEqual(project(config)["predicted_ms"], 16)

    def test_partial_coverage_and_work_change(self):
        config = example("pipeline")
        del config["target_wall_ms"]
        term = config["steps"][0]["pipeline"][0]["terms"][0]
        term.update(after_service="kernel", after_work=1, cover_ms=3)
        self.assertEqual(project(config)["predicted_ms"], 13)
        term["after_work"] = 3
        self.assertEqual(project(config)["predicted_ms"], 16)

    def test_calibration_matches_work_and_rejects_missing_pairs(self):
        curves = {"base": [[1, 4], [2, 10]]}
        pairs = [[1, 8, 4], [1, 8, 6], [1, 8, 80], [2, 2, 1]]
        source = {"other": {"base": "base", "mode": "ratio", "pairs": pairs}}
        self.assertEqual(calibrate(curves, source)["other"], [[1, 3], [2, 5]])
        pairs.pop()
        with self.assertRaisesRegex(ValueError, "missing source"):
            calibrate(curves, source)

    def test_infeasible_anchors_and_unsupported_inputs(self):
        config = example("projection")
        exchange, update = config["steps"][0]["phases"]
        branch = update["terms"][0]["parallel"][0]
        for ranks in ([0, 0], [4], [-1]):
            branch["ranks"] = ranks
            with self.assertRaisesRegex(ValueError, "rank"):
                project(config)
        branch["ranks"] = [0]
        exchange["rank_ms"][0] = 5
        with self.assertRaisesRegex(ValueError, "waiting"):
            project(config)
        config = example("pipeline")
        remote = config["steps"][0]["pipeline"][-1]
        remote["start_ms"] = 6
        with self.assertRaisesRegex(ValueError, "waiting"):
            project(config)
        remote["start_ms"] = 7
        remote["terms"] = [{"barrier": {"width": 1}}]
        with self.assertRaisesRegex(ValueError, "barrier"):
            project(config)
        remote["terms"] = [{"service": "send", "work": 1, "after_works": 2}]
        with self.assertRaisesRegex(ValueError, "unsupported"):
            project(config)
        remote["terms"] = [{"parallel": [{"ranks": [2], "terms": [None]}]}]
        with self.assertRaisesRegex(ValueError, "expected an object"):
            project(config)
