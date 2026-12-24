"""Exercise the installed-by-checkout entry points with only synthetic inputs."""
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from costmodel.common.contracts import NodeId, digest, dumps, loads
from costmodel.evaluation.replay import CostModel as ReplayModel
from costmodel.offline import CostModel
from costmodel.search.search import SearchSession
from costmodel.search.transactions import Policy, ResultStore
from costmodel.simulation.simulator import Simulator


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "f5.json"


class OfflineTests(unittest.TestCase):
    def test_search_exports(self):
        from costmodel import search

        self.assertIs(search.CostModel, CostModel)
        self.assertIs(search.SearchSession, SearchSession)

    def test_original_snapshot_format(self):
        from costmodel import contracts

        # The original on-disk type names also participate in content keys.
        payload = (
            '["D01.v1",["list",[["record","costmodel.contracts.NodeId",[["index",3]]],'
            '["record","costmodel.transactions.Policy",[["batch",1],["seed",0],'
            '["attempts",2],["lease_ns",300000000000]]]]]]'
        )
        records = (NodeId(3), Policy())
        self.assertEqual(loads(payload), records)
        self.assertEqual(contracts.loads(payload), records)
        self.assertEqual(contracts.dumps(records), payload)
        self.assertEqual(contracts.digest(records), digest(records))

    def cli(self, *args, cwd=ROOT, expected_exit=0):
        entry = ["-m", "costmodel.offline"] if cwd == ROOT else [ROOT / "costmodel" / "offline.py"]
        result = subprocess.run(
            [sys.executable, "-B", *entry, *args], cwd=cwd, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, expected_exit, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result

    def test_default_snapshot_and_locked_schedule(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            result = self.cli("--export", "snapshot.json", cwd=directory)
            report = json.loads(result.stdout)
            self.assertEqual(report["source"], "synthetic")
            self.assertEqual(report["work"], dict(complete=True, effective_flops=180, parameters=15, tokens=2))
            self.assertEqual(report["stopped"], "candidates")
            self.assertEqual(report["qualification"], "PENDING")
            self.assertEqual(report["Q"], {f"Q{i}": "NOT_RUN" for i in range(1, 6)})
            self.assertEqual(report["formal_ranking"], [])
            self.assertEqual(report["service_shapes"], 7)
            (key, row), = report["evaluations"].items()
            self.assertEqual(row["step_ns"], 7)
            self.assertEqual(row["records"][0]["endpoints_ns"], [7, 14, 21, 28, 35, 42])
            self.assertEqual(row["metrics"]["duration_ns"], 21)
            self.assertEqual(row["metrics"]["tgs"], "2000000000/7")
            self.assertEqual(row["metrics"]["mfu"], "9/350")
            device = next(c for c in row["capacity"] if c["resource"] == [0, "device"])
            self.assertEqual(device["peak_B"], 356)
            self.assertEqual(report["replay_checks"], {key: row["summary"]})

            data = loads((directory / "snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(data["search"].evaluations[key].summary, row["summary"])
            schedule = directory / "schedule.json"
            saved_schedule = data["search"].plans[key].schedule
            # The same schedule must still lock a search saved by the flat package.
            self.assertEqual(
                digest(saved_schedule),
                "27715415d3bdf07ec0e60ad8be22de50e52af83523b02c370362d9c025c0060e",
            )
            schedule.write_text(dumps(saved_schedule), encoding="utf-8")
            locked = self.cli("--input", "examples/f5.json", "--schedule", schedule)
            self.assertEqual(json.loads(locked.stdout)["replay_checks"], report["replay_checks"])

    def test_missing_service_is_not_zero_duration(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "study.json").write_text('{"source":"synthetic"}', encoding="utf-8")
            result = self.cli("--without-services", "--records", ".", cwd=folder)
        report = json.loads(result.stdout)
        row, = report["evaluations"].values()
        self.assertIsNone(row["step_ns"])
        self.assertEqual(row["status"], "PENDING")
        self.assertEqual(row["work"]["effective_flops"], 180)
        self.assertIn("uncovered", [item["reason"] for item in row["reasons"]])
        self.assertTrue(report["local_gaps"])
        self.assertEqual(report["gaps"][0]["reason"], "synthetic_only")
        self.assertEqual(report["formal_ranking"], [])

    def test_replay_uses_the_same_candidate_settings_as_search(self):
        raw = json.loads(EXAMPLE.read_text())
        model = CostModel()
        task = model.prepare(raw["task"], raw["hardware"], raw["catalogs"])
        budget = {"candidates": 1}
        result = model.optimize(task, {"training": {"inflight": 1}}, budget)
        key, = result.evaluations
        plan = result.plans[key]
        replay = model.replay(task, plan.base, plan.schedule)
        self.assertEqual(replay.summary, result.evaluations[key].summary)
        self.assertEqual(replay.step_ns, 7)

        for training in ({"inflight": 0}, {"pools": {(0, "device"): {"capacity": 1}}}):
            with self.subTest(training=training):
                failure = model.optimize(task, {"training": training}, budget)
                self.assertEqual(failure.status, "INVALID_INPUT")
                base = model.compile(task, training)
                schedule = replace(plan.schedule, base=base.fingerprint)
                for api in (model, ReplayModel()):
                    rejected = api.replay(task, base, schedule)
                    self.assertEqual(rejected.status, failure.status)
                    self.assertEqual(rejected.reasons[0].reason, failure.reason)
                    self.assertEqual(rejected.work, base.work)
                    self.assertIsNone(rejected.step_ns)

    def test_external_executable_is_checked_at_simulation_entry(self):
        raw = json.loads(EXAMPLE.read_text())
        model = CostModel()
        task = model.prepare(raw["task"], raw["hardware"], raw["catalogs"])
        session = SearchSession(task, {"training": {}}, {"candidates": 1})
        plan = session.next_work().plan
        failure = Simulator().run(replace(plan, terminals=())).failure
        self.assertEqual((failure.status, failure.reason), ("REJECTED", "terminal"))
        stale = model.replay(task, plan.base, replace(plan.schedule, base="stale"))
        self.assertEqual((stale.status, stale.reasons[0].reason), ("REJECTED", "base"))

    def test_invalid_input_and_existing_export(self):
        raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        raw["task"]["global_batch"] = 2
        with TemporaryDirectory() as folder:
            source = Path(folder) / "invalid.json"
            text = json.dumps(raw)
            source.write_text(text, encoding="utf-8")
            result = self.cli("--input", source, expected_exit=1)
            self.assertEqual(json.loads(result.stdout)["status"], "INVALID_INPUT")
            self.cli("--input", source, "--export", source, expected_exit=2)
            self.assertEqual(source.read_text(encoding="utf-8"), text)
            self.cli("--input", source.with_name("absent.json"), expected_exit=2)

    @unittest.skipUnless(find_spec("fcntl"), "Journal recovery requires POSIX fcntl")
    def test_recover_uncommitted_candidate(self):
        raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        model = CostModel()
        prepared = model.prepare(raw["task"], raw["hardware"], raw["catalogs"])

        def session():
            return SearchSession(prepared, {"training": {}}, {"candidates": 1})

        with TemporaryDirectory() as folder:
            db = Path(folder) / "search.db"
            with ResultStore(db, session(), memory=1) as store:
                lease, = store.claim_batch()
                store.checkpoint()
            with ResultStore(db, session(), memory=1) as store:
                recovered = store.run()
                self.assertEqual(store.tickets[lease.key].lease.attempt, 2)
                self.assertEqual(len(store.settled), 1)
            plan = recovered.plans[lease.key]
            base = model.compile(prepared, plan.base.training)
            replay = model.replay(prepared, base, plan.schedule)
            self.assertEqual(replay.step_ns, 7)
            self.assertEqual(replay.summary, recovered.evaluations[lease.key].summary)
