"""Exercise the packaged compiler with the real prediction driver."""

import unittest
from fractions import Fraction

from costmodel import api, native as n
from tests.modules.scenarios import devices


@unittest.skipUnless(all(hasattr(n, name) for name in ("_predict_real", "_rank", "_search", "_sched", "_sim", "_eval")),
                     "requires the real prediction backends")
class CompilerInjection(unittest.TestCase):
    def test_planner_and_compiler_share_the_first_workload_observation(self):
        from tests.test_search_planner import SearchPlanner

        class Delegate(n.ParallelPlanner):
            def search(self, *args):
                return super().search(*args)

        measured = SearchPlanner._measured_op()
        self.addCleanup(setattr, measured, "change", False)
        source = "flow Net [x] -> [y] { [x] -> SearchMeasured<out:8> -> [y] }"
        config = {"training": {"targets": []}}
        workload = n.Workload("local", [n.Microbatch([2], 2, {"x": {"shape": [2, 8], "batch": False}})])
        hardware = devices(("a",))
        candidates = [n.ParallelCandidate("one", n.Mesh())]
        planner, compiler = n._search(), n._rank()

        def predict(backends, cache):
            return api._predict_real(source, config, workload=workload, hardware=hardware,
                                     candidates=candidates, strategies=[n._sched()],
                                     backends=backends, cache=cache)

        for backends in ({}, {"planner": Delegate()}, {"compiler": compiler},
                         {"planner": planner}, {"planner": planner, "compiler": compiler}):
            for cache in (False, True):
                for change in (False, True):
                    with self.subTest(backends=backends, cache=cache, change=change):
                        measured.calls.clear()
                        measured.change = change
                        if change:
                            with self.assertRaisesRegex(ValueError, "callback changed.*workspace"):
                                predict(backends, cache)
                        else:
                            result = predict(backends, cache)
                            self.assertEqual(result.calls["op_callbacks"], 2)
                            self.assertEqual(result.calls["search_partition"], 1)
                            self.check_reads(result.calls, 1)
                            outcome, = result.outcomes
                            self.assertEqual(outcome.result.step_ns, 48)
                            self.assertEqual(list(outcome.result.peak_bytes), [192])
                        self.assertEqual(len(measured.calls), 2)

    def test_planner_counts_partition_attempts_even_for_missing_links(self):
        source = "flow Net [x] -> [y] { [x] -> Linear<out:16,tp:column> -> AllGather<axis:feature> -> [y] }"
        config = {"inputs": {"x": {"shape": [1, 4, 8]}}, "training": {"targets": []}}
        connected = devices()
        for hardware in (connected, n.HardwareModel(connected.devices, [])):
            for cache in (False, True):
                for backends in ({}, {"planner": n._search()}, {"planner": n._search(), "compiler": n._rank()}):
                    result = api._predict_real(source, config, hardware=hardware, backends=backends,
                                               candidates=[n.ParallelCandidate("tp", n.Mesh(tp=2))],
                                               strategies=[n._sched()], cache=cache)
                    self.assertEqual(result.calls["search_partition"], 1)
                    self.assertEqual(len(result.graphs), int(hardware is connected))
                    self.assertEqual(bool(result.outcomes[0].reason), hardware is not connected)

    def test_variant_projection_prices(self):
        from tests.test_rank_rules import Workload

        if "PriceDelegate" not in n.operators():
            n.register_op("PriceDelegate", Workload("Linear"))
        config = {"inputs": {"x": {"shape": [1, 2, 8]}}, "training": {"targets": []}}
        for op in ("Linear", "PriceDelegate"):
            source = f"flow Net [x] -> [y] {{ [x] -> {op}<out:4> -> {op}<out:8> -> [y] }}"
            for cache in (False, True):
                result = api._predict_real(source, config, hardware=devices(("a",), capacities=[4096]),
                                           candidates=[n.ParallelCandidate("a", n.Mesh())],
                                           strategies=[n._sched()], cache=cache)
                self.assertEqual(result.calls["pattern." + op], 2 if cache else 4)
                self.assertEqual(result.calls["price." + op], 2)
                self.assertEqual(result.cache_hits.get("price." + op, 0), 0)
                graph, = result.graphs
                first, second = [p for p in graph.phases if p.reads and p.writes]
                self.assertEqual(first.profile, second.profile)

    def test_long_policy_interned_once(self):
        from tests.test_rank import snapshot

        source = "flow Net [x] -> [y] { [x]" + " -> SiLU" * 256 + " -> [y] }"
        hw = n.HardwareModel([n.Device("gpu0", "a", 1 << 20, 1, {"CUDA.fp32": 4, "Special.Exp.fp32": 4}, 4)], [])
        variants = []
        for selectors in (["*"], [f"n{i}" for i in range(256)]):
            config = {"inputs": {"x": {"shape": [1, 2, 8]}},
                      "training": {"inputs": ["x"], "recompute": selectors}}
            result = api._predict_real(source, config, hardware=hw,
                                       candidates=[n.ParallelCandidate("a", n.Mesh())],
                                       strategies=[n._sched()], cache=True)
            graph, = result.graphs
            self.assertGreater(graph.phase_count, 700)
            self.assertEqual(result.calls["pattern_policy"], 1)
            variants.append(snapshot(graph)[1:])
        self.assertEqual(variants[0], variants[1])

    def test_length_reads_do_not_scale_with_candidates(self):
        source = "flow Net [x] -> [y] { [x] -> Linear<out:1> -> [y] }"
        config = {"training": {"targets": []}}
        hardware = devices(("a",), capacities=[1 << 32])
        count = 1 << 20
        workload = n.Workload("batch", [n.Microbatch([1] * count, count, {"x": {"shape": [count, 1, 1]}})])
        candidates = [n.ParallelCandidate(str(i), n.Mesh()) for i in range(10000)]
        for cache in (False, True):
            for size in (1, 10000):
                result = api._predict_real(source, config, hardware=hardware, strategies=[n._sched()],
                                           workload=workload, cache=cache, candidates=candidates[:size],
                                           backends={"compiler": n._rank()})
                self.assertEqual(len(result.graphs), size)
                self.assertGreater(result.calls["price"], 0)
                self.check_reads(result.calls, count)
                del result

    def check_reads(self, calls, count, walks=0, copies=0):
        expected = {"build.walk": count, "assemble.walk": walks, "assemble.copy": copies}
        for stage in ("assemble", "build", "search", "compile", "verify", "evaluate"):
            for op in ("walk", "copy", "encode", "hash", "compare"):
                key = f"{stage}.{op}"
                self.assertEqual(calls["length_reads." + key], expected.get(key, 0), key)

    def test_assembled_length_reads(self):
        source = "flow Net [x] -> [y] { [x] -> Linear<out:1> -> [y] }"
        config = {"inputs": {"x": {"shape": [2, 3, 1]}}, "training": {"targets": []}}
        for batch, walks, copies in (({}, 0, 4), ({"sequence_lengths": [2, 3]}, 6, 6)):
            config["microbatches"] = [batch]
            result = api._predict_real(source, config, hardware=devices(("a",), capacities=[4096]),
                                       candidates=[n.ParallelCandidate("a", n.Mesh())], strategies=[n._sched()])
            self.check_reads(result.calls, 2, walks, copies)

    def test_reserve_and_price_counters(self):
        source = "flow Net [x] -> [y] { [x] -> Linear<out:16,tp:column> -> AllGather<axis:feature> -> [y] }"
        config = {"inputs": {"x": {"shape": [1, 4, 8]}}, "training": {"targets": []}}
        compiler = n._rank()
        hardware = devices(capacities=[4096, 4096])
        for cache in (False, True):
            for reserve, rate, capacity in ((64, 0, 4032), (0, Fraction(7, 2), 3872), (0, 0, 4096)):
                with self.subTest(cache=cache, reserve=reserve, rate=rate):
                    if reserve or rate:
                        options = {"constraints": n.SearchConstraints({"tp": [2]}, [], rate, reserve)}
                    else:
                        options = {"candidates": [n.ParallelCandidate(k, n.Mesh(tp=2)) for k in ("a", "b")]}
                    rows = []
                    for backends in ({}, {"compiler": compiler}):
                        result = api._predict_real(source, config, hardware=hardware, backends=backends,
                                                   strategies=[n._sched()], cache=cache, **options)
                        self.assertEqual(len(result.graphs), 1 if reserve or rate else 2)
                        for graph in result.graphs:
                            self.assertEqual([r.capacity_bytes for r in graph.ranks], [capacity, capacity])
                        rows.append((result.calls["price"], result.cache_hits["price"],
                                     result.cache_misses["price"], [o.result.step_ns for o in result.outcomes]))
                    self.assertEqual(rows[0], rows[1])
