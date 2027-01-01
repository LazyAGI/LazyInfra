"""Exercise both real planner entry points on full-step workloads."""

import gc
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
from unittest.mock import patch

from costmodel import native as n
from costmodel.dsl import expand
from costmodel.ir import GradientTargets, Mesh
from tests.modules.scenarios import GEMM, devices, tp_inputs


def project(hardware, lengths, *, cache=True, op="Linear"):
    flow = f"flow Net [x] -> [y] {{ [x] -> {op}<out:8> -> [y] }}"
    batches = [
        n.Microbatch([k], k, {"x": {"shape": [k, 8], "batch": False}}) for k in lengths
    ]
    workload = n.Workload("local", batches)
    request = n.PredictRequest(
        expand(flow, {}),
        {},
        GradientTargets(targets=[]),
        [],
        workload,
        hardware,
        [],
        [],
        cache=cache,
    )
    return n.build_many(request), workload


class SearchPlanner(unittest.TestCase):
    def setUp(self):
        self.planner = n._search()

    def test_screen_order_exact_budget_and_local_domains(self):
        h = devices(("a", "b", "a", "b"))
        models, w = tp_inputs(h, (4,) * 4, replica_local=True)
        for state, lower in ((0, 384), (Fraction(7, 2), 608), (Fraction(1, 128), 385)):
            c = n.SearchConstraints(
                {"tp": [3, 2, 2, 1], "dp": [2]}, ["tp", "tp"], state, 64
            )
            fast, slow, rejected = self.planner.screen(models.models[0], w, h, c)
            self.assertEqual(fast.candidate_id, "mesh/2/2/0/1/1/1/1/1/2/0/0")
            self.assertEqual(fast.estimated_step_ns, 320)
            self.assertEqual(list(fast.estimated_bytes_by_rank), [lower] * 4)
            self.assertEqual(list(fast.replica_by_microbatch), [0, 1, 0, 1])
            self.assertEqual(
                list(fast.device_by_rank), ["gpu0", "gpu2", "gpu1", "gpu3"]
            )
            self.assertEqual(slow.mesh.tp, 1)
            self.assertEqual(slow.estimated_step_ns, 352)
            self.assertEqual(rejected.mesh.tp, 3)
            self.assertTrue(rejected.rejection)
            self.assertFalse(rejected.device_by_rank)

    def test_equal_capacity_breaks_ties_by_device_id_before_pricing(self):
        cards = [
            n.Device("gpu2", "a", 512, 1, {GEMM: 4}, 4),
            n.Device("gpu10", "a", 512, 1, {GEMM: 16}, 4),
        ]
        for order in (cards, cards[::-1]):
            h = n.HardwareModel(order, [])
            models, w = project(h, [2])
            (row,) = self.planner.screen(
                models.models[0], w, h, n.SearchConstraints({}, [], 0, 0)
            )
            self.assertEqual(list(row.device_by_rank), ["gpu10"])
            self.assertEqual(row.estimated_step_ns, 64)

    def test_empty_label_and_missing_domain_are_distinct(self):
        c = n.SearchConstraints({"tp": [2]}, ["tp"], 0, 0)
        for domain, valid in (("", True), (None, False)):
            h = devices((domain, domain))
            models, w = tp_inputs(h)
            (row,) = self.planner.screen(models.models[0], w, h, c)
            self.assertEqual(not row.rejection, valid)

    def test_exact_capacity_and_spec_order(self):
        for cache in (False, True):
            for lengths in ((2, 4), (4, 2)):
                for small in (191, 192):
                    h = devices(capacities=[256, small])
                    models, w = project(h, lengths, cache=cache)
                    c = n.ParallelCandidate("dp", Mesh(dp=2))
                    (row,) = self.planner.search(models, w, h, [c])
                    if small == 191:
                        self.assertTrue(row.rejection)
                        self.assertFalse(row.replica_by_microbatch)
                        continue
                    self.assertFalse(row.rejection)
                    self.assertEqual(
                        list(row.device_by_rank),
                        ["gpu1" if length == 2 else "gpu0" for length in lengths],
                    )
                    self.assertEqual(list(row.replica_by_microbatch), [0, 1])
                    with self.assertRaisesRegex(ValueError, "microbatch 1"):
                        self.planner.screen(
                            models.models[0], w, h, n.SearchConstraints({}, [], 0, 0)
                        )

    def test_free_placement_backtracks_fixed_placement_keeps_user_values(self):
        full = devices(("a",) * 3, (1024, 512, 320))
        h = n.HardwareModel(
            full.devices,
            [e for e in full.links if "gpu0" not in (e.source, e.destination)],
        )
        models, w = tp_inputs(h)
        mesh = Mesh(tp=2)
        good = ["gpu1", "gpu2"]
        rows = [
            n.ParallelCandidate("free", mesh),
            n.ParallelCandidate("unreachable", mesh, ["gpu0", "gpu1"]),
            n.ParallelCandidate("fixed", mesh, good),
            n.ParallelCandidate("duplicate", mesh, ["gpu2", "gpu2"]),
            n.ParallelCandidate("invalid", mesh, good, replica_by_microbatch=[1]),
            n.ParallelCandidate("missing", mesh, ["gpu0", "unknown"]),
            n.ParallelCandidate("short", mesh, ["gpu2"]),
            n.ParallelCandidate(
                "disabled", mesh, rejection="preserve original rejection"
            ),
            n.ParallelCandidate("stages", mesh, stage_by_layer={"absent": 1}),
            n.ParallelCandidate("reverse", mesh, good[::-1]),
        ]
        decisions = self.planner.search(models, w, h, rows)
        self.assertEqual(
            [c.candidate_id for c in rows], [c.candidate_id for c in decisions]
        )
        self.assertIn("0->1", decisions[1].rejection)
        self.assertIn("group", decisions[1].rejection)
        self.assertEqual(decisions[7], rows[7])
        for seed, result in zip(rows, decisions):
            if seed.candidate_id in ("free", "fixed", "reverse"):
                expected = good[::-1] if seed.candidate_id == "reverse" else good
                self.assertEqual(list(result.device_by_rank), expected)
                self.assertFalse(result.rejection)
            else:
                self.assertTrue(result.rejection)
                self.assertEqual(list(result.device_by_rank), list(seed.device_by_rank))
                self.assertEqual(
                    list(result.replica_by_microbatch), list(seed.replica_by_microbatch)
                )
                self.assertEqual(result.stage_by_layer, seed.stage_by_layer)
        low = n.HardwareModel(devices(("a",) * 3, (1024, 512, 319)).devices, h.links)
        (failed,) = self.planner.search(models, w, low, [rows[2]])
        self.assertEqual(list(failed.device_by_rank), good)
        self.assertIn("capacity", failed.rejection)

    def test_explicit_replica_assignment_overrides_load_balancing(self):
        h = devices()
        models, w = project(h, [2, 3, 2])
        mesh = Mesh(dp=2)
        rows = [
            n.ParallelCandidate("free", mesh),
            n.ParallelCandidate("fixed", mesh, replica_by_microbatch=[1, 0, 1]),
        ]
        free, fixed = self.planner.search(models, w, h, rows)
        self.assertFalse(free.rejection or fixed.rejection)
        self.assertEqual(list(free.replica_by_microbatch), [0, 1, 0])
        self.assertEqual(list(fixed.replica_by_microbatch), [1, 0, 1])

    def test_four_card_directed_ring_requires_the_closing_edge(self):
        h = devices(("a",) * 4)
        models, w = tp_inputs(h, (2,), width=4)
        ids = [d.device_id for d in h.devices]
        links = [n.Link(ids[r], ids[(r + 1) % 4], str(r), 4, 0) for r in range(4)]
        space = [n.ParallelCandidate("ring", Mesh(tp=4), ids)]
        for edges in (links, links[:-1]):
            hw = n.HardwareModel(h.devices, edges)
            (row,) = self.planner.search(models, w, hw, space)
            self.assertEqual(list(row.device_by_rank), ids)
            if len(edges) == 4:
                self.assertFalse(row.rejection)
            else:
                self.assertIn("3->0", row.rejection)

    def test_fixed_placement_checks_both_directions_of_the_outer_gradient_group(self):
        source = """comm weight:AllGather on fsdp
        comm grad:ReduceScatter on fsdp
        comm grad:AllReduce on replica
        flow Net [x] -> [y] { [x] -> Linear<out:4> -> [y] }"""
        h = devices(("a",) * 4)
        batch = n.Microbatch([1], 1, {"x": {"shape": [1, 2], "batch": False}})
        w = n.Workload("training", [batch])
        req = n.PredictRequest(
            expand(source, {}), {}, GradientTargets(inputs=["x"]), [], w, h, [], []
        )
        models = n.build_many(req)
        ids = [d.device_id for d in h.devices]
        c = n.ParallelCandidate(
            "training", Mesh(dp=4, fsdp=2), ids, replica_by_microbatch=[0]
        )
        self.assertFalse(self.planner.search(models, w, h, [c])[0].rejection)
        for a, b in ((1, 3), (3, 1)):
            links = [
                e for e in h.links if (e.source, e.destination) != (ids[a], ids[b])
            ]
            (row,) = self.planner.search(
                models, w, n.HardwareModel(h.devices, links), [c]
            )
            self.assertIn(f"{a}->{b}", row.rejection)
            self.assertIn("replica", row.rejection)
            self.assertEqual(list(row.device_by_rank), ids)

    def test_feature_width_cannot_supply_four_tokens_per_sample(self):
        h = devices()
        spec = {"x": {"shape": ["B", 4], "batch": True}}
        valid = n.Workload("two", [n.Microbatch([1, 1], 2, spec, {"B": 2})])
        invalid = n.Workload("eight", [n.Microbatch([4, 4], 8, spec, {"B": 2})])
        source = "flow Net [x] -> [y] { [x] -> Linear<out:4> -> [y] }"
        request = n.PredictRequest(
            expand(source, {}), {}, GradientTargets(targets=[]), [], valid, h, [], []
        )
        models = n.build_many(request)
        space = [n.ParallelCandidate("local", Mesh())]
        constraints = n.SearchConstraints({}, [], 0, 0)
        (row,) = self.planner.search(models, valid, h, space)
        self.assertFalse(row.rejection)
        with self.assertRaisesRegex(ValueError, "microbatch 0"):
            self.planner.search(models, invalid, h, space)
        with self.assertRaisesRegex(ValueError, "microbatch 0"):
            self.planner.screen(models.models[0], invalid, h, constraints)
        if hasattr(n, "_rank"):
            compiler = n._rank()
            graph = compiler.compile(models, valid, h, row)
            self.assertIs(graph.workload, valid)
            self.assertEqual(graph.workload.tokens_per_step, 2)
            self.assertEqual(graph.rank_count, 1)
            with self.assertRaisesRegex(ValueError, "microbatch 0"):
                compiler.compile(models, invalid, h, row)
            retry = compiler.compile(models, valid, h, row)
            self.assertEqual(retry.phase_count, graph.phase_count)
            self.assertIs(retry.workload, valid)

    def test_bad_inputs_and_empty_legal_set(self):
        h = devices()
        models, w = tp_inputs(h)
        c = n.ParallelCandidate("repeated", Mesh())
        for space in ([c, c], [n.ParallelCandidate("", Mesh())]):
            with self.assertRaises(ValueError):
                self.planner.search(models, w, h, space)
        for degrees, axes, rate in (
            ({"unknown": [1]}, [], 0),
            ({"tp": []}, [], 0),
            ({"tp": [1 << 63]}, [], 0),
            ({"tp": [1 << 32], "dp": [1 << 31]}, [], 0),
            ({}, ["unknown"], 0),
            ({}, [], Fraction(-1, 3)),
        ):
            with self.assertRaises(ValueError):
                constraints = n.SearchConstraints(degrees, axes, rate, 0)
                self.planner.screen(models.models[0], w, h, constraints)
        for degrees in ({"fsdp": [2], "dp": [3]}, {"tp": [2], "etp": [3]}):
            constraints = n.SearchConstraints(degrees, [], 0, 0)
            self.assertEqual(
                self.planner.screen(models.models[0], w, h, constraints), []
            )

    def test_partial_capability_and_idle_residents(self):
        for count in (31, 32):
            h = n.HardwareModel(
                [
                    n.Device(str(i), str(i), 256, 1, {GEMM: 16} if i < count else {}, 4)
                    for i in range(64)
                ],
                [],
            )
            models, w = project(h, [4] * 32)
            c = n.SearchConstraints({"dp": [64]}, [], 0, 0)
            (row,) = self.planner.screen(models.models[0], w, h, c)
            if count < 32:
                self.assertTrue(row.rejection)
            else:
                self.assertEqual(
                    list(row.estimated_bytes_by_rank), [256] * 32 + [128] * 32
                )
                self.assertEqual(
                    set(row.device_by_rank[:32]), {str(i) for i in range(32)}
                )
                self.assertEqual(len(set(row.device_by_rank)), 64)

    @staticmethod
    @lru_cache(maxsize=1)
    def _measured_op():
        class Measured(n.Op):
            def __init__(self):
                super().__init__("Linear")
                self.calls = []
                self.change = False

            def workload(self, ctx):
                phase = super().workload(ctx)
                self.calls.append((threading.get_ident(), phase.compute[GEMM]))
                if self.change and len(self.calls) == 2:
                    phase.workspace += 64
                return phase

        measured = Measured()
        n.register_op("SearchMeasured", measured)
        return measured

    def test_callbacks_keep_original_order_and_detect_changed_semantics(self):
        measured = self._measured_op()
        self.addCleanup(setattr, measured, "change", False)
        caller = threading.get_ident()
        h = devices()
        space = [n.ParallelCandidate(name, Mesh()) for name in ("first", "second")]
        for cache in (False, True):
            models, w = project(h, [2], cache=cache, op="SearchMeasured")
            for change in (False, True):
                measured.calls.clear()
                measured.change = change
                if change:
                    with self.assertRaisesRegex(ValueError, "callback changed"):
                        self.planner.search(models, w, h, space)
                else:
                    self.assertTrue(
                        all(
                            not c.rejection
                            for c in self.planner.search(models, w, h, space)
                        )
                    )
                self.assertEqual(measured.calls, [(caller, 256)] * 2)

            measured.calls.clear()
            measured.change = False
            models, w = project(h, [2, 4], cache=cache, op="SearchMeasured")
            rows = self.planner.search(models, w, h, space)
            self.assertEqual([row.candidate_id for row in rows], ["first", "second"])
            self.assertFalse(any(row.rejection for row in rows))
            self.assertEqual(measured.calls, [(caller, 256), (caller, 512)] * 2)

    @patch.dict(os.environ, COSTMODEL_WORKERS="1")
    def test_memory_fallback_publishes_one_candidate_at_a_time(self):
        h = devices()
        models, w = tp_inputs(h)
        seeds = [
            n.ParallelCandidate("r" * 2048 + str(i), Mesh(tp=2)) for i in range(8)
        ]
        constraints = n.SearchConstraints({"tp": list(range(1, 9))}, [], 0, 0)

        def check(run):
            expected = run()
            self.assertEqual(len(expected), 8)
            self.assertTrue(any(not row.rejection for row in expected))
            gc.collect()
            limit, live, pending, _ = n._host_usage()

            def limited(remaining):
                held = n._hold(limit - live - pending - remaining)
                try:
                    self.assertEqual(run(), expected)
                finally:
                    del held

            # Locate a tight serial budget on the current allocator and ABI.
            low, high = 0, 1 << 20
            while high - low > 1024:
                middle = (low + high) // 2
                try:
                    limited(middle)
                except MemoryError:
                    low = middle
                else:
                    high = middle
            for workers in (1, 4, 8, 1):
                os.environ["COSTMODEL_WORKERS"] = str(workers)
                limited(high)
                self.assertEqual(n._host_usage()[1:3], (live, pending))

        check(lambda: self.planner.search(models, w, h, seeds))
        check(lambda: self.planner.screen(models.models[0], w, h, constraints))

    def test_concurrent_requests_keep_distinct_hardware_and_reclaim_memory(self):
        h = devices()
        models, w = tp_inputs(h)
        offline = n.HardwareModel(h.devices, [])
        space = [
            n.ParallelCandidate(
                f"long-candidate-id-for-budget-recovery-{i}", Mesh(tp=2)
            )
            for i in range(8)
        ]

        def run(machine):
            rows = self.planner.search(models, w, machine, space)
            self.assertEqual(len(rows), len(space))
            for row in rows:
                self.assertEqual(bool(row.rejection), machine is offline)

        previous = os.environ.get("COSTMODEL_WORKERS")
        wide = n.SearchConstraints({"tp": [10**k for k in range(1, 18)]}, [], 0, 0)
        try:
            run(h)
            run(offline)
            self.planner.screen(models.models[0], w, h, wide)
            gc.collect()
            baseline = n._host_usage()[1:3]
            for workers in (1, 4, 4, 1):
                os.environ["COSTMODEL_WORKERS"] = str(workers)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(run, [h, offline, offline, h]))
                self.assertEqual(
                    len(self.planner.screen(models.models[0], w, h, wide)), 17
                )
                gc.collect()
                self.assertEqual(n._host_usage()[1:3], baseline)
        finally:
            if previous is None:
                os.environ.pop("COSTMODEL_WORKERS", None)
            else:
                os.environ["COSTMODEL_WORKERS"] = previous
