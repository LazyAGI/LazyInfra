"""Exercise the installed-by-checkout entry points with only synthetic inputs."""
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from costmodel.common.contracts import NodeId, digest, dumps, loads
from costmodel.evaluation.replay import CostModel as ReplayModel
from costmodel.prediction import CostModel, gain
from costmodel.search.search import SearchSession
from costmodel.search.transactions import Policy, ResultStore
from costmodel.simulation.simulator import Simulator
from tests.test_traffic import f5


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "f5.json"


class SyntheticCase(unittest.TestCase):
    def assertFields(self, row, **expected):
        for field, value in expected.items():
            self.assertEqual(row[field], value, field)

    def input_file(self, raw):
        folder = TemporaryDirectory(dir=ROOT)
        self.addCleanup(folder.cleanup)
        source = Path(folder.name) / "input.json"
        source.write_text(json.dumps(raw), encoding="utf-8")
        return source

    def cli(self, *args, cwd=ROOT, expected_exit=0):
        entry = ["-m", "costmodel", "predict", "--allow-static"]
        if "--input" not in args:
            entry.extend(("--input", EXAMPLE))
        result = subprocess.run(
            [sys.executable, "-B", *entry, *args], cwd=cwd, text=True, capture_output=True,
            env=dict(os.environ, PYTHONPATH=str(ROOT)),
        )
        self.assertEqual(result.returncode, expected_exit, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        if expected_exit != 2:
            return json.loads(result.stdout)

    def assertUncovered(self, report):
        row, = report["evaluations"].values()
        self.assertEqual(row["status"], "PENDING")
        self.assertIsNone(row["step_ns"])
        self.assertIn("uncovered", [item["reason"] for item in row["reasons"]])
        return row


class OfflineTests(SyntheticCase):
    @classmethod
    def setUpClass(cls):
        cls.model = CostModel()
        raw = f5()
        cls.prepared = cls.model.prepare(raw["task"], raw["hardware"], raw["catalogs"])

    def session(self):
        return SearchSession(self.prepared, {"training": {}}, {"candidates": 1})

    def regions(self, ranks=1, expanded=False):
        from costmodel.hardware.performance import theoretical_environment
        from costmodel.model.architectures.projection import ProjectionModel

        bundle = self.model.extract(ProjectionModel(dict(layers=[dict(width=5, transpose=True)])), loss="sum")
        train = dict(world_size=ranks, pp=1, vpp=1, cp=1, wave_count=1, expand_replicas=expanded)
        hw = dict(gpu="H200", gpus_per_node=2, node_nic_gbps=80)
        env = theoretical_environment(dict(hardware=hw), train)
        task = f5()["task"]
        del task["model"]
        env["task"] = dict(task, placement=train, hardware=hw, conditions=dict(reference_precision="BF16"))
        kernels = [dict(op=op, id=op, version=1, region=dict(dtype="bf16", bytes=8192)) for op in
                   ("Linear", "Loss", "LossGrad", "LinearDX", "LinearDW", "NormOverflow", "Elementwise")]
        kernels[0]["region"].update(storage=dict(activation_bytes=128, parameter_bytes=30), transfers=[
            dict(name="sync", bytes=4096, domain="dp", stride=1, collective="all_reduce", group_size=ranks)])
        env["catalogs"]["rules"]["kernels"] = kernels
        return bundle, train, env, dict(allow_static=True, window="drain")

    def test_region_requires_complete_services(self):
        for change in (dict(row_block=1), dict(schedule={"fetch": True}), dict(covered=[1])):
            bundle, train, env, policy = self.regions()
            env["catalogs"]["rules"]["kernels"][1].update(change)
            self.assertEqual(self.model.predict(bundle, train, env, policy).status, "INVALID_INPUT")
        bundle, train, env, policy = self.regions()
        rules = env["catalogs"]["rules"]["kernels"]
        del rules[1]["region"]["bytes"]
        self.assertEqual(self.model.predict(bundle, train, env, policy).status, "INVALID_INPUT")
        rules.pop(1)
        self.assertEqual(self.model.predict(bundle, train, env, policy).reason, "missing_placement")
        train["tp"] = 2
        self.assertEqual(self.model.predict(bundle, train, env, policy).status, "INVALID_INPUT")
        native = f5()
        del native["task"]["model"]
        regular = self.model.predict(bundle, {}, native, policy)
        self.assertEqual(regular.evaluation.step_ns, 7)

    def test_replica_equivalence_on_declared_projection_regions(self):
        def run(ranks, expanded):
            result = self.model.predict(*self.regions(ranks, expanded))
            self.assertEqual(result.status, "ESTIMATED", result)
            base, ev = result.plan.base, result.evaluation
            record, = ev.records
            self.assertIsNone(record.failure)
            if ranks == 1:
                self.assertEqual(loads(dumps(record)).fingerprint, record.fingerprint)
            rows = []
            for rank in base.ranks:
                self.assertCountEqual([n.id for n in result.prepared.graph.calls if not n.traits.get("control")],
                                      [k for t in base.ranks[rank].instructions for k in t.attrs.get("covered", ())])
                publications = [(c.time_ns, c.instance.instruction.operation) for c in record.select("publish")
                                if c.instance.instruction.rank == rank]
                total = Counter()
                for row in record.select("service"):
                    if row.instance.instruction.rank == rank:
                        quantities = row.detail["profile"].basis.totals
                        total.update({k.split(".", 1)[1]: v for k, v in quantities.items()})
                rows.append((ev.step_ns, ev.capacity[rank, "device"].peak, publications, total))
            return rows

        for ranks, ns, nic in ((1, 14, 0), (2, 25, 0), (4, 470, 2048), (8, 697, 3072)):
            representative = run(ranks, False)
            step, peak, published, amounts = representative[0]
            self.assertEqual((step, peak, published[-1]), (ns, 158, (ns, "Publish")))
            self.assertEqual((amounts["nic.tx"], amounts["nic.rx"]), (nic, nic))
            self.assertEqual(run(ranks, True), representative * ranks)

    def test_declared_group_and_host_services(self):
        from costmodel.common.contracts import Incompatible
        from costmodel.hardware.performance import stages
        from tests.test_counted import workload

        train = dict(world_size=64, pp=1, cp=1, ep=8, sequence_length=512, global_batch_size=64)
        meta = workload(train, engram_offload="full", expert_gate_up=True)
        precision = meta["precision"]
        fused = [p["fused_into"] for p in precision.values() if "fused_into" in p]
        self.assertTrue(fused and all(precision[k]["ops"] for k in fused))
        key, = [k for k,p in meta["placement"].items() if p["phase"] == "barrier"]
        op, = precision[key]["ops"]
        self.assertEqual(op["bytes"], 4*op["shape"][0]+5)
        self.assertEqual(meta["transfers"][key][0]["bytes"], 5)
        host = next(op for p in precision.values() for op in p["ops"] if op.get("host"))
        hw = dict(gpu="H200")
        with self.assertRaisesRegex(Incompatible, "missing_service"):
            stages(0, [host], train, hw)
        hw["host_service"] = dict(fp32_Gflops=1024, memory_GBps=320)
        spec, = stages(0, [host], train, hw)
        self.assertEqual(spec["totals"]["g0.host.memory_GBps"], host["bytes"])
        self.assertEqual(spec["effective"]["g0.host.fp32_Gflops"], 128)

    def test_parallel_boundaries(self):
        raw = f5()
        bundle = self.model.extract(raw["task"].pop("model"), loss="sum")
        plan = self.session().next_work().plan
        for training in ({"tp": 8, "world_size": 8}, {"world_size": 0}, {"cp": 2}, {"pp": 1}, {"cp": "8"}):
            fixed = self.model.predict(bundle, training, raw, {"allow_static": True})
            search = self.model.optimize(self.prepared, {"training": training}, {"candidates": 1})
            locked = self.model.optimize(self.prepared, {"training": {}, "fixed": training}, {"candidates": 1})
            compiled = self.model.compile(self.prepared, training)
            base = replace(plan.base, training=training)
            replay = self.model.replay(self.prepared, base, replace(plan.schedule, base=base.fingerprint))
            for result in (fixed, search, locked, compiled, replay):
                self.assertEqual(result.status, "INVALID_INPUT")
            self.assertIsNone(replay.metrics)
        raw["task"]["placement"] = {}
        for training in ({}, {"tp": 8, "world_size": 8}, {"world_size": 0}):
            fixed = self.model.predict(bundle, training, raw, {"allow_static": True})
            self.assertEqual(fixed.reason, "placement")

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

    def test_default_snapshot_and_locked_schedule(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            report = self.cli("--export", "snapshot.json", cwd=directory)
            work = dict(complete=True, effective_flops=180, parameters=15, tokens=2)
            self.assertFields(report, source="synthetic", work=work, status="ESTIMATED", qualification="PENDING",
                              Q={f"Q{i}": "NOT_RUN" for i in range(1, 6)}, service_shapes=7)
            self.assertFalse(report["formal"])
            (key, row), = report["evaluations"].items()
            self.assertEqual(row["step_ns"], 7)
            self.assertEqual(row["records"][0]["endpoints_ns"], [7, 14, 21, 28, 35, 42])
            self.assertFields(row["metrics"], duration_ns=21, tgs="2000000000/7", mfu="9/350")
            device = next(c for c in row["capacity"] if c["resource"] == [0, "device"])
            self.assertEqual(device["peak_B"], 356)
            self.assertEqual(key, row["plan"])

            data = loads((directory / "snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(data.evaluation.summary, row["summary"])
            replay = CostModel().replay(data.prepared, data.plan.base, data.plan.schedule)
            self.assertEqual(data.evaluation, replay)
            schedule = directory / "schedule.json"
            saved_schedule = data.plan.schedule
            # Original schedule encoding is readable. Its pre-bundle plan key is obsolete.
            old_base = "2ea690a86f8256515f48ea704a3385463cfa445be3919ae2f2f9683fa4125e77"
            legacy = replace(saved_schedule, base=old_base)
            self.assertNotEqual(legacy.base, saved_schedule.base)
            self.assertEqual(
                digest(legacy),
                "27715415d3bdf07ec0e60ad8be22de50e52af83523b02c370362d9c025c0060e",
            )
            schedule.write_text(dumps(saved_schedule), encoding="utf-8")
            locked = self.cli("--input", "examples/f5.json", "--schedule", schedule)
            self.assertEqual(locked["evaluations"], report["evaluations"])

    def test_missing_service_is_not_zero_duration(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "study.json").write_text('{"source":"synthetic"}', encoding="utf-8")
            report = self.cli("--without-services", "--records", ".", cwd=folder)
        row = self.assertUncovered(report)
        self.assertEqual(row["work"]["effective_flops"], 180)
        self.assertTrue(report["local_gaps"])
        self.assertEqual(report["gaps"][0]["reason"], "synthetic_only")
        self.assertFalse(report["formal"])

    def test_fixed_and_searched_candidate_agree(self):
        model, env = self.model, f5()
        bundle = model.extract(env["task"].pop("model"), loss="sum")
        self.assertEqual(model.predict(bundle, {}, env, {}).reason, "static")
        policy = {"allow_static": True}
        fixed = model.predict(loads(dumps(bundle)), {}, env, policy)
        self.assertEqual(fixed.status, "ESTIMATED")
        self.assertIsNone(gain(fixed, None))
        budget = {"candidates": 1}
        search = model.optimize(fixed.prepared, {"training": {}}, budget)
        key, = search.evaluations
        self.assertEqual(search.plans[key], fixed.plan)
        self.assertEqual(search.evaluations[key], fixed.evaluation)
        for invalid in ({"wall_ms": 1}, {"stage_times": [1]}, {"phase_timing": [1]}, {"step_time_s": 1},
                        {"train_step_time_ns": 999}, {"training_step_time_ns": 999},
                        {"baseline_time": 1}, {"stage_time": 1}, {"columns": ["id", "step_time_s"]},
                        {"table": [{"phase": {"time": 1}}]}):
            self.assertEqual(model.predict(bundle, invalid, env, policy).reason, "training_time")
            task = dict(env["task"], conditions=invalid)
            rejected = model.predict(bundle, {}, dict(env, task=task), policy)
            self.assertEqual(rejected.reason, "training_time")
            bad = model.optimize(fixed.prepared, {"training": invalid}, budget)
            self.assertEqual(bad.reason, "training_time")

    def test_replay_uses_the_same_candidate_settings_as_search(self):
        model, task = self.model, self.prepared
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
        plan = self.session().next_work().plan
        failure = Simulator().run(replace(plan, terminals=())).failure
        self.assertEqual((failure.status, failure.reason), ("REJECTED", "terminal"))
        stale = self.model.replay(self.prepared, plan.base, replace(plan.schedule, base="stale"))
        self.assertEqual((stale.status, stale.reasons[0].reason), ("REJECTED", "base"))

    def test_invalid_input_and_existing_export(self):
        raw = f5()
        raw["task"]["global_batch"] = 2
        source = self.input_file(raw)
        result = self.cli("--input", source, expected_exit=1)
        self.assertEqual(result["status"], "INVALID_INPUT")
        self.cli("--input", source, "--export", source, expected_exit=2)
        self.assertEqual(source.read_text(encoding="utf-8"), json.dumps(raw))
        self.cli("--input", source.with_name("absent.json"), expected_exit=2)

    @unittest.skipUnless(find_spec("fcntl"), "Journal recovery requires POSIX fcntl")
    def test_recover_uncommitted_candidate(self):
        with TemporaryDirectory() as folder:
            db = Path(folder) / "search.db"
            with ResultStore(db, self.session(), memory=1) as store:
                lease, = store.claim_batch()
                store.checkpoint()
            with ResultStore(db, self.session(), memory=1) as store:
                recovered = store.run()
                self.assertEqual(store.tickets[lease.key].lease.attempt, 2)
                self.assertEqual(len(store.settled), 1)
            plan = recovered.plans[lease.key]
            base = self.model.compile(self.prepared, plan.base.training)
            replay = self.model.replay(self.prepared, base, plan.schedule)
            self.assertEqual(replay.step_ns, 7)
            self.assertEqual(replay.summary, recovered.evaluations[lease.key].summary)
