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
from costmodel.prediction import CostModel, gain, predict
from costmodel.search.search import SearchSession
from costmodel.search.transactions import Policy, ResultStore
from costmodel.simulation.simulator import Simulator
from tests import FieldChecks, INPUTS, ROOT
from tests.test_traffic import f5


F5_INPUT = INPUTS / "f5.json"


class SyntheticCase(FieldChecks):
    def input_file(self, raw):
        folder = self.enterContext(TemporaryDirectory(dir=ROOT))
        source = Path(folder) / "input.json"
        source.write_text(json.dumps(raw), encoding="utf-8")
        return source

    def cli(self, *args, cwd=ROOT, expected_exit=0):
        entry = ["-m", "costmodel", "predict", "--allow-static"]
        if "--input" not in args:
            entry.extend(("--input", F5_INPUT))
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
        self.assertFields(row, status="PENDING", step_ns=None)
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

    def test_search_reservation_and_capacity_proof(self):
        session = SearchSession(self.prepared, {"training": {}}, {"candidates": 2})
        job = session.next_work()
        session.commit(job, session.evaluate(job))
        before = session.snapshot()
        self.assertIsNone(session.next_work(reserve=lambda old, new: False))
        self.assertEqual(session.snapshot(), before)

        raw = f5()
        raw["hardware"]["devices"][0]["memory"] = 1
        prepared = self.model.prepare(raw["task"], raw["hardware"], raw["catalogs"])
        search = self.model.optimize(prepared, dict(policies=[{"mode": "keep"}, {"mode": "layer"}]))
        self.assertEqual(search.coverage["splits"], 2)
        self.assertFalse(search.evaluations)
        self.assertEqual({o.evidence.reason for o in search.outcomes.values()}, {"necessary_capacity"})
        fixed = self.model.optimize(prepared, {"training": {}}, {"candidates": 1})
        self.assertEqual(len(fixed.evaluations), 1)

    def test_restored_result_requires_matching_proposal_and_evaluation(self):
        session = self.session()
        job = session.next_work()
        row = session.commit(job, session.evaluate(job))
        state = session.snapshot()
        for snapshot in (replace(state, evaluations={}),
                         replace(state, outcomes={job.key: replace(row, split="other")}),
                         replace(state, outcomes={job.key: replace(row, order=())})):
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                self.session().restore(snapshot)

    def test_rebound_job_identity(self):
        plan = self.session().next_work().plan
        legacy = replace(plan.schedule, schema="D06.v1", order=b"", lanes=b"", gates=())
        result = self.model.optimize(self.prepared, dict(training={}, schedule=legacy))
        key = result.best_schedule.fingerprint
        self.assertNotEqual(key, legacy.fingerprint)
        self.assertEqual(result.best_key, key)
        self.assertEqual(result.coverage["proposals"], (key,))
        self.assertEqual(result.evaluations[key], self.model.replay(self.prepared, plan.base, legacy))

    def test_implementation_budget(self):
        raw = f5()
        raw["task"]["conditions"]["simulation"] = dict(mode="drain")
        layouts = raw["catalogs"]["layouts"]
        layouts.append(dict(layouts[1], id="alternate-Loss"))
        train = dict(layouts={6:("local-Loss",1)}, locked=dict(layouts=[6]))
        kernels = raw["catalogs"]["kernels"]
        for name in ("a", "b"):
            kernels.append(dict(kernels[0], id=name, requires=dict(layouts={6:("alternate-Loss",1)})))
        for feasible in (True, False):
            if not feasible:
                kernels.pop(0)
            prepared = self.model.prepare(raw["task"], raw["hardware"], raw["catalogs"])
            for limit in (1, 2, 3):
                budget = dict(combinations=limit, solves=0)
                options = dict(training=train)
                result = self.model.optimize(prepared, options, budget)
                direct = predict(dict(raw, training=train, budget=budget), allow_static=True)
                count = min(limit, 2+feasible)
                self.assertFields(result.coverage, combinations=count, REJECTED=min(2,limit), solves=0)
                scan, = result.coverage["implementations"].values()
                self.assertEqual(len(scan["remaining"]), 2+feasible-count)
                self.assertEqual([f.reason for _,_,f in scan["checked"] if f], ["conflict"]*min(2,limit))
                if scan["remaining"]:
                    self.assertFields(result, status="INCOMPLETE", best_key=None)
                    self.assertFields(direct, status="INCOMPLETE", actual=result.coverage)
                    self.assertTrue(result.coverage["truncated"])
                    region, = result.assessment.unresolved
                    self.assertEqual(region.entry, scan["remaining"])
                elif feasible:
                    self.assertEqual(direct.status, "ESTIMATED")
                    self.assertEqual(direct.evaluation, result.evaluations[result.best_key])
                else:
                    self.assertFields(direct, status="REJECTED", reason="conflict")
                    self.assertEqual(result.status, "EXCLUDED")
                    self.assertFalse(result.coverage["truncated"])
                session = SearchSession(prepared, options, budget)
                session.advance()
                resumed = SearchSession(prepared, options, budget)
                resumed.restore(loads(dumps(session.snapshot())))
                self.assertEqual(resumed.run(), result)

    def test_update_route_replay(self):
        from tests.test_operator_reuse import ModelCase

        def route(ids):
            return dict(mode="actual", rows=[dict(experts=[i], gates=[1], valid=True) for i in ids])

        case = ModelCase()
        case.setUp()
        bundle = self.model.load("routed-rows")
        task = case.captured(bundle, pair=True)
        task["length"] = 4
        pack = dict(capacity=4, documents=[[0,4]], labels=[[0,1,1]])
        load = task["load"]
        load.update(length=4, layers=[0], sequences=[dict(updates=[dict(packs=[pack,pack])]*2)])
        local = [0]*4+[1]*4
        remote = local[::-1]
        partial = [0,0,1,1]*2
        policy = dict(window="drain", budget=dict(candidates=1))
        for first, second, selected in ((local,local,0), (remote,remote,1), (local,remote,0),
                                        (remote,local,1), (partial,partial[::-1],0)):
            load.update(routing=route(first), overrides=[dict(start=1, routing=route(second))])
            cfg = dict(D=2, E=2, expert_map={0:((0,), (1,))}, attempt=selected)
            result = self.model.predict(bundle, cfg, case.env, policy)
            plan, ev = result.plan, result.evaluation
            self.assertEqual(self.model.replay(result.prepared, plan.base, plan.schedule), ev)
            if first == second:
                self.assertEqual((ev.step_ns, len(ev.records[0].select("transfer"))),
                                 (31,12) if first == local else (50,28))
            else:
                self.assertFields(ev, status="PENDING", step_ns=None, records=(), plan=plan.fingerprint)
                self.assertFields(ev.reasons[0], reason="topology_change", actual="routes",
                                  location=str((0,1-selected)))

    def regions(self, ranks=1, expanded=False):
        from costmodel.hardware.performance import theoretical_environment

        bundle = self.model.load(dict(kind="projection", layers=[dict(width=5, transpose=True)]), loss="sum")
        train = dict(world_size=ranks, pp=1, vpp=1, cp=1, wave_count=1, expand_replicas=expanded)
        hw = dict(gpu="H200", gpus_per_node=2, node_nic_gbps=80, concurrency=1)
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
            self.assertEqual(self.model.replay(result.prepared, base, result.plan.schedule), ev)
            if ranks == 1:
                self.assertEqual(loads(dumps(record)).fingerprint, record.fingerprint)
            rows = []
            for rank in base.ranks:
                self.assertCountEqual([n.id for n in result.prepared.graph.calls if not n.traits.get("control")],
                                      [k for t in base.ranks[rank].instructions for k in t.attrs.get("covered", ())])
                publications = [(c.time_ns, c.instance.instruction.operation) for c in record.select("publish")
                                if c.instance.instruction.rank == rank]
                # DX and the gradient norm may exchange slots. Check the required paths independently.
                times = {name: time for time, name in publications}
                for path in (("Linear", "Loss", "LossGrad", "LinearDX"),
                             ("LossGrad", "LinearDW", "NormOverflow", "Elementwise")):
                    for left, right in zip(path, path[1:]):
                        self.assertLess(times[left], times[right])
                total = Counter()
                for row in record.select("service"):
                    if row.instance.instruction.rank == rank:
                        quantities = row.detail["profile"].basis.totals
                        total.update({k.split(".", 1)[1]: v for k, v in quantities.items()})
                rows.append((ev.step_ns, ev.capacity[rank, "device"].peak, publications[-1],
                             Counter(name for _, name in publications), Counter(t for t, _ in publications), total))
            return rows

        for ranks, ns, nic in ((1, 14, 0), (2, 25, 0), (4, 470, 2048), (8, 697, 3072)):
            representative = run(ranks, False)
            step, peak, final, _, _, amounts = representative[0]
            self.assertEqual((step, peak, final), (ns, 158, (ns, "Publish")))
            self.assertEqual((amounts["nic.tx"], amounts["nic.rx"]), (nic, nic))
            self.assertEqual(run(ranks, True), representative * ranks)

    def test_collective_submission_does_not_bypass_a_missing_rank(self):
        for depth in (1,2,3):
            bundle, train, env, policy = self.regions(2, True)
            for device in env["hardware"]["devices"]:
                device["capabilities"]["queue_depth"] = depth
            initial = self.model.predict(bundle, train, env, dict(policy, budget=dict(candidates=1)))
            ids = {(k.rank,k.operation):k for k in initial.plan.base.order}
            for rank in (0,1):
                for needed, name in enumerate(("sync","Loss","LossGrad"),1):
                    a, b = ids[rank,name], ids[1-rank,"Linear"]
                    streams = dict(threads={0:0,1:0}, locks=dict(submit=[(a,b)]))
                    search = self.model.optimize(initial.prepared, dict(training=train,streams=streams),
                                                 dict(candidates=1))
                    plan, = search.plans.values()
                    ev, = search.evaluations.values()
                    self.assertEqual(ev,self.model.replay(initial.prepared,plan.base,plan.schedule))
                    run, = ev.records
                    if depth < needed:
                        self.assertIsNone(search.best_key)
                        self.assertEqual(run.failure.reason,"deadlock")
                        self.assertFalse(any(e.instance.instruction.operation=="sync" for e in run.select("start")))
                    else:
                        order = [e.instance.instruction for e in run.select("submit")]
                        self.assertLess(order.index(a),order.index(b))
                        self.assertEqual(ev.step_ns,25)

    def test_collective_waits_for_remote_input_and_service(self):
        bundle, train, env, policy = self.regions(2, True)
        slow = env["hardware"]["devices"][1]
        slow["capabilities"] = dict(slow["capabilities"],record_ns=17,wait_ns=7)
        initial = self.model.predict(bundle, train, env, dict(policy,budget=dict(candidates=1)))
        plan = initial.plan.base
        ids = {(k.rank,k.operation):k for k in plan.order}
        stage, = plan.instructions[ids[0,"sync"]].stages
        key = digest(stage["key"])
        point = dict(key=key,groups_ns=[[100]*30]*3,warmup=5,resolution_ns=1,timestamps=True,counters=True)
        env["catalogs"]["performance"].update(mode="mixed", isolated={key:point})
        updated = self.model.predict(bundle, train, env, dict(policy,budget=dict(candidates=1)))
        placement = {ids[r,name]:int(name!="Linear") for r in (0,1) for name in ("Linear","sync","Loss","Publish")}
        streams = dict(locks=dict(placement=placement))
        result = self.model.optimize(updated.prepared,dict(training=train,streams=streams),dict(candidates=1))
        ev = result.evaluations[result.best_key]
        run, = ev.records

        def times(event, operation):
            return [e.time_ns for e in run.select(event) if e.instance.instruction.operation==operation]

        self.assertEqual(times("finish","Linear"),[2,19])
        self.assertEqual(times("service","sync"),[19,19])
        self.assertEqual(times("start","sync"),[19,19])
        self.assertEqual(times("phase","sync"),[19,26,26,126,126])
        self.assertEqual(times("interval","sync"),[26,37,37,126])
        self.assertEqual(times("release_lease","sync"),[126])
        self.assertEqual(times("publish","sync"),[126,126])
        self.assertEqual(times("start","Loss"),[126,126])
        locked = result.plans[result.best_key]
        self.assertEqual(self.model.replay(updated.prepared,locked.base,loads(dumps(locked.schedule))),ev)

    def test_collective_islands_and_distinct_rounds(self):
        bundle, train, env, policy = self.regions(3, True)
        transfers = env["catalogs"]["rules"]["kernels"][0]["region"]["transfers"]
        transfers[0].update(collective="all_to_all",bytes=3072)
        transfers.extend([dict(transfers[0],collective="all_gather")]*2)
        result = self.model.predict(bundle,train,env,dict(policy,budget=dict(candidates=1)))
        run, = result.evaluation.records
        rounds = {}
        for row in run.select("service"):
            key = row.instance.instruction
            if key.operation == "sync":
                rank = key.rank
                totals = row.detail["profile"].basis.totals
                rounds.setdefault(rank,[]).append((totals.get(f"g{rank}.nvlink.tx",0),totals[f"g{rank}.nic.tx"]))
        for rank in range(3):
            first = (1024,1024) if rank<2 else (0,2048)
            self.assertEqual(rounds[rank],[first,(0,2048),(0,2048)])
        self.assertEqual([e.time_ns for e in run.select("release_lease")],[458,914,1370])

    def test_mapped_halo_uses_only_the_rows_inside_each_document(self):
        from costmodel.planning.compiler import PlanCompiler

        bundle, train, env, policy = self.regions(4, True)
        prepared = self.model.predict(bundle,train,env,dict(policy,budget=dict(candidates=1))).prepared
        # Two rows per rank. A three-row window can reach across two shard
        # boundaries. The second case cuts the document at the middle boundary.
        train.update(mapping=(0,2,1,3),micro_batch_size=1,cp=4,dp=1)
        nodes = {node.op:node.id for node in prepared.graph.calls}
        moves = {nodes[name]:(dict(name=name+".halo",bytes=3072,domain="cp",collective="p2p",
                                  cp_size=4,group_size=2,stride=1,timing=timing),)
                 for name,timing in (("Loss","before"),("LossGrad","after"))}
        local = {(0,2):2048,(1,3):2048}
        def compile_halo(docs,engine,missing=None):
            task = dict(prepared.task,placement=train)
            machine = prepared.machine
            if engine != "transfer":
                dma = {engine:1}
                task["hardware"] = dict(task["hardware"],dma=dma,implementations={
                    "p2p":dict(transport="dma",engines=engine)})
                devices = {uid:dict(d,dma=dma if uid!=missing else {"other":1})
                           for uid,d in machine.devices.items()}
                machine = replace(machine,devices=devices)
            compiler = PlanCompiler(replace(prepared,machine=machine,snapshot=replace(prepared.snapshot,task=task)))
            meta = dict(prepared.graph.metadata,tokens=2,cp=4,documents=docs,halo=3,transfers=moves)
            return compiler.lower(replace(prepared.graph,metadata=meta),train)

        for docs, pairs, engine in [((8,),{**local,(0,1):1024,(2,1):2048,(2,3):1024},"transfer"),
                                    ((4,4),local,"halo")]:
            base = compile_halo(docs,engine)
            expected = {**pairs,**{(dst,src):n for (src,dst),n in pairs.items()}}
            self.assertEqual(len(base.messages),len(expected))
            for key,msg in base.messages.items():
                a,b = key.source,key.destination
                n = expected.pop((a,b))
                self.assertEqual(msg.payload,n)
                stage, = base.instructions[base.endpoints["send"][key]].stages
                link = "nvlink" if a//2==b//2 else "nic"
                self.assertEqual(stage["discrete"]["engines"],{(a,engine):1,(b,engine):1})
                self.assertEqual(stage["totals"],{f"g{a}.{link}.tx":n,f"g{b}.{link}.rx":n,
                                                 f"g{a}.hbm":n,f"g{b}.hbm":n})
        for missing in ("g0","g2"):
            self.assertFields(compile_halo((4,4),"halo",missing),status="PENDING",reason="missing_service")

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
        self.assertRaisesRegex(Incompatible, "missing_service", stages, 0, [host], train, hw)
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
                              Q={f"Q{i}": "NOT_RUN" for i in range(1, 6)}, service_shapes=7, formal=False)
            (key, row), = report["evaluations"].items()
            self.assertFields(row, step_ns=7, plan=key)
            self.assertEqual(row["records"][0]["endpoints_ns"], [7, 14, 21, 28, 35, 42])
            self.assertFields(row["metrics"], duration_ns=21, tgs="2000000000/7", mfu="9/350")
            device = next(c for c in row["capacity"] if c["resource"] == [0, "device"])
            self.assertEqual(device["peak_B"], 352)

            data = loads((directory / "snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(data.evaluation.summary, row["summary"])
            replay = CostModel().replay(data.prepared, data.plan.base, data.plan.schedule)
            self.assertEqual(data.evaluation, replay)
            schedule = directory / "schedule.json"
            saved_schedule = data.plan.schedule
            # Original schedule encoding is readable. Its pre-bundle plan key is obsolete.
            old_base = "2ea690a86f8256515f48ea704a3385463cfa445be3919ae2f2f9683fa4125e77"
            encoded = json.loads(dumps(replace(saved_schedule, base=old_base, schema="D06.v1")))
            fields = encoded[1][2]
            fields[:] = [pair for pair in fields if pair[0] not in {"order", "lanes", "gates"}]
            legacy = loads(json.dumps(encoded))
            self.assertEqual(legacy.base, old_base)
            mismatch = CostModel().replay(data.prepared, data.plan.base, legacy)
            self.assertEqual(mismatch.reasons[0].reason, "recompile")
            schedule.write_text(dumps(saved_schedule), encoding="utf-8")
            locked = self.cli("--input", F5_INPUT.relative_to(ROOT), "--schedule", schedule)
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
        self.assertFields(replay, summary=result.evaluations[key].summary, step_ns=7)

        for training in ({"inflight": 0}, {"pools": {(0, "device"): {"capacity": 1}}}):
            with self.subTest(training=training):
                failure = model.optimize(task, {"training": training}, budget)
                self.assertEqual(failure.status, "INVALID_INPUT")
                base = model.compile(task, training)
                schedule = replace(plan.schedule, base=base.fingerprint)
                for api in (model, ReplayModel()):
                    rejected = api.replay(task, base, schedule)
                    self.assertFields(rejected, status=failure.status, work=base.work)
                    self.assertEqual(rejected.reasons[0].reason, failure.reason)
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
    def test_tied_pending_results_survive_reopen(self):
        def session():
            return SearchSession(self.prepared, {"training": {}}, {"candidates": 2})

        with TemporaryDirectory() as folder:
            db = Path(folder) / "ties.db"
            with ResultStore(db, session(), clock=lambda: 0) as store:
                first = store.run()
                store.checkpoint()
            with ResultStore(db, session(), clock=lambda: 0) as store:
                restored = store.run()
        self.assertEqual(first, restored)
        self.assertEqual(len(first.evaluations), 2)
        self.assertEqual({ev.step_ns for ev in first.evaluations.values()}, {7})
        peaks = {key: max(c.peak for c in ev.capacity.values() if c.key[1:] == ("device",))
                 for key, ev in first.evaluations.items()}
        self.assertEqual(sorted(peaks.values()), [352, 368])
        self.assertEqual(peaks[first.best_key], 352)
        pending = [r.entry for r in first.assessment.unresolved if r.status == "PENDING"]
        self.assertEqual(pending, sorted(first.evaluations))

    @unittest.skipUnless(find_spec("fcntl"), "Journal recovery requires POSIX fcntl")
    def test_conflicting_candidate(self):
        from costmodel.validation.evidence import prediction
        from unittest.mock import patch

        with TemporaryDirectory() as folder:
            db = Path(folder) / "search.db"
            def session():
                return SearchSession(self.prepared, {"training": {}}, {"candidates": 2})

            with ResultStore(db, session()) as store:
                lease, = store.claim_batch()
                key = lease.key
                ev = store.session.evaluate(store.session.active[key])
                self.assertEqual(store.commit(lease, ev), "COMMITTED")
                self.assertEqual(store.commit(lease, ev), "DUPLICATE")
                store.revoke((key,))
                self.assertEqual(store.result().best_key, key)
                changed = replace(ev, metrics=replace(ev.metrics, step_ns=ev.step_ns+1))
                self.assertEqual(store.commit(lease, changed), "CONFLICT")
                self.assertIsNone(store.result().best_schedule)
            with ResultStore(db, session()) as store:
                current = store.result()
                self.assertIsNone(current.best_key)
                self.assertFields(current.outcomes[key], status="INCOMPLETE", step_ns=None)
                self.assertEqual(current.outcomes[key].evidence.causes, store.conflicts[key])
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    prediction(self.prepared, current, key)
                with patch("costmodel.search.search.feedback") as feedback:
                    previous = store.run()
                    feedback.assert_not_called()
                self.assertIn(previous.best_key, previous.evaluations)
                self.assertNotEqual(previous.best_key, key)
            with ResultStore(Path(folder)/"new.db", session(), previous=previous) as store:
                fresh = store.run()
                self.assertEqual(fresh.evaluations[key], ev)
                self.assertNotIn(key, store.reused)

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
            with ResultStore(Path(folder) / "workers.db", self.session(), memory=1) as store:
                self.assertEqual(store.run(workers=2).evaluations, recovered.evaluations)
            plan = recovered.plans[lease.key]
            base = self.model.compile(self.prepared, plan.base.training)
            replay = self.model.replay(self.prepared, base, plan.schedule)
            self.assertFields(replay, step_ns=7, summary=recovered.evaluations[lease.key].summary)
