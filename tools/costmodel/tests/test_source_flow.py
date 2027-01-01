"""Source interpretation, Flow preflight, and ownership across reuse and failure."""

import gc
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

from costmodel import api, dsl, native
from costmodel._capacity import SLOT
from costmodel._preflight import Budget, preflight, workspace
from costmodel.common.snapshot import inspect_values, snapshot_arguments, typed
from costmodel.compiler import partition
from costmodel.extraction import ModelExtractor
from costmodel.ir import Mesh, trace
from tests.modules.backends.test_extraction import PROJECTION, RESIDUAL
from tests.modules.test_model import STACK

LOOP = PROJECTION.replace(
    "return self.proj(self.proj(x))",
    "for _ in range(3):\n            x = self.proj(x)\n        return x",
)
INDEPENDENT = RESIDUAL.replace(
    "self.right = self.left", "self.right = nn.Linear(width, width, bias=False)"
)


def logical(text):
    return native.load(trace(text, {"x": {"shape": [2, 4]}}).portable())


def phases(graph):
    return [
        (phase.id, phase.dependencies, [w.ref for w in phase.writes])
        for phase in partition(graph, Mesh()).phases
    ]


class Source(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model.py"
        self.extractor = ModelExtractor()

    def source(self, text, *, width=4, cache=True, budget=None):
        self.path.write_text(text, encoding="utf-8")
        return self.extractor._extract(self.path, {"width": width}, budget or Budget(), cache)

    def test_registering_an_operator_invalidates_both_keys(self):
        name = f"ExtractRule{len(native.operators())}"
        source = LOOP.replace("Net", name)
        old = self.source(source)
        self.assertEqual(self.source(source).cache_state, "hit")
        native.register_op(name, native.Op("SiLU"))
        with self.assertRaisesRegex(ValueError, "name collision"):
            preflight(old.text, {}, Budget(), old.counts)
        for cache in (True, False):
            with self.assertRaisesRegex(ValueError, f"line=3.*invalid Flow name {name}"):
                self.source(source, cache=cache)

    def test_reject_before_execution_and_binding(self):
        marker = self.path.with_suffix(".written")
        for source in (
            PROJECTION + f"\nopen({str(marker)!r}, 'w')\n",
            PROJECTION.replace("class Net", "@decorate\nclass Net"),
            PROJECTION.replace("width, bias=False", "width"),
            PROJECTION.replace("bias=False", "bias=True"),
            PROJECTION.replace("self.proj", "self.training"),
            PROJECTION.replace("proj", "__proj"),
            PROJECTION.replace("self, width", "self, __a, _Net__a"),
            PROJECTION.replace("self, x", "self, __x"),
            PROJECTION.replace("return self.", "range = x\n        return self."),
            PROJECTION.replace("return self.", "__a = x\n        return self."),
            LOOP.replace("self.proj(x)", "self.proj(_)"),
            LOOP.replace("x = self.proj(x)", "break"),
        ):
            with self.subTest(source=source), self.assertRaises(NotImplementedError):
                self.source(source)
        self.assertFalse(marker.exists())
        self.assertEqual(len(self.extractor._cache), 0)
        for width in (True, 1.0, "4"):
            with self.assertRaises(TypeError):
                self.source(PROJECTION, width=width)
        for width in (0, -1, 2**63):
            with self.assertRaises(ValueError):
                self.source(PROJECTION, width=width)
        self.path.write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            self.extractor.extract(self.path, {})

    def test_mock_cache_switch_preserves_samples_and_external_callbacks(self):
        self.path.write_text(LOOP, encoding="utf-8")
        structure = {"width": 4}
        config = {"inputs": {"x": {"shape": [1, 2, 4]}}}

        def load(extractor, cache=False):
            request = api.load_request(
                self.path, config, mock=True, extractor=extractor, structure=structure, cache=cache
            )
            self.assertEqual(request.cache, cache)

        load(self.extractor)
        load(self.extractor)
        self.assertEqual(len(self.extractor._cache), 0)
        load(self.extractor, cache=True)
        self.assertEqual(len(self.extractor._cache), 1)
        sample = "flow Net [x] -> [y] { [x] -> SiLU -> [y] }"
        load(ModelExtractor(sample))
        calls = []

        class External(ModelExtractor):
            def extract(self, source, arguments):
                calls.append((source, arguments))
                return sample

        load(External())
        self.assertEqual(calls, [(self.path, structure)])

    def test_illegal_debug_bindings_keep_the_python_source_location(self):
        for old, new, line in (
            ("class Net", "class __debug__", 3),
            ("self, width", "self, __debug__", 4),
            ("self, x", "self, __debug__", 8),
            ("return x", "__debug__ = self.proj(x)\n        return __debug__", 11),
            ("self.proj =", "self.__debug__ =", 6),
        ):
            with self.subTest(target=new), self.assertRaises(SyntaxError) as failure:
                self.source(LOOP.replace(old, new))
            self.assertIn("__debug__", str(failure.exception))
            self.assertEqual((failure.exception.filename, failure.exception.lineno), (str(self.path), line))
        self.assertEqual(len(self.extractor._cache), 0)
        self.assertEqual(self.source(LOOP).cache_state, "miss")

    def test_hot_counts_recheck_intermediate_values_and_report_the_failing_loop(self):
        stack = preflight(STACK, {}, Budget())
        self.source(LOOP)
        for limits in ({"depth": 1}, {"key_bytes": 9}, {"copy_bytes": 1024}):
            for prior in (None, stack):
                with self.assertRaisesRegex(ValueError, "value (depth|expansion)"):
                    preflight(STACK, {}, Budget(**limits), prior)
            for cache in (False, True):
                with self.assertRaisesRegex(ValueError, "value (depth|expansion)"):
                    self.source(LOOP, cache=cache, budget=Budget(**limits))
        for name in ("operators", "flows", "comparisons"):
            with self.assertRaisesRegex(ValueError, r"model.py.*line=9, column=8.*repeat 3.*available 2"):
                self.source(LOOP, budget=Budget(**{name: 2}))
        self.assertEqual(self.source(LOOP).cache_state, "hit")

    def test_first_body_and_later_loop_limit_failures_keep_the_right_site(self):
        text = LOOP.replace(
            "return x", "for _ in range(7):\n            x = self.proj(x)\n        return x"
        )
        self.source(text)
        for cache in (False, True):
            for limit, line, times in ((0, 9, 3), (4, 11, 7)):
                message = f"model.py.*line={line}, column=8.*repeat {times}.*available"
                with self.assertRaisesRegex(ValueError, message):
                    self.source(text, cache=cache, budget=Budget(operators=limit))

    def test_long_entry_and_path_are_both_charged_until_last_use(self):
        gc.collect()
        baseline = native._host_usage()[1]
        evidence = self.source(LOOP.replace("Net", "N" * 16384))
        counts = evidence.counts
        held = (counts.site, counts.stack[-1][-1], evidence.text)
        self.assertEqual(len({id(item) for item in held}), 3)
        minimum = sum(map(sys.getsizeof, held))
        self.assertGreaterEqual(native._host_usage()[1] - baseline, minimum + self.path.stat().st_size)
        self.assertTrue(self.extractor._cache.evict())
        del held, evidence
        self.assertGreaterEqual(native._host_usage()[1] - baseline, minimum)
        del counts
        gc.collect()
        self.assertEqual(native._host_usage()[1], baseline)

    def test_aliases_constraint_provenance_and_unreferenced_weights(self):
        with self.assertRaisesRegex(ValueError, "uncalled.*right"):
            self.source(INDEPENDENT.replace(" + self.right(x)", ""))
        unused = self.source(RESIDUAL.replace(" + self.right(x)", ""))
        self.assertEqual(len(logical(unused.text).parameters), 1)
        with self.assertRaisesRegex(ValueError, "already constrained"):
            self.source(INDEPENDENT.replace("right = nn.Linear(width", "right = nn.Linear(8"))
        changed = LOOP.replace("width, width", "width, 8")
        with self.assertRaisesRegex(ValueError, "incompatible widths"):
            self.source(changed)
        self.source(changed.replace("range(3)", "range(1)"))
        once = PROJECTION.replace("self.proj(self.proj(x))", "self.proj(x)")
        old = self.source(once.replace("width, width", "8, width"))
        new = self.source(once.replace("width, width", "4, width"))
        self.assertEqual(old.text, new.text)
        self.assertEqual((old.ports["x"].width, new.ports["x"].width), (8, 4))
        port = new.ports["x"]
        self.assertEqual((port.declaration.line, port.use.line, port.constructor.line), (8, 9, 6))
        with self.assertRaises(TypeError):
            new.ports["x"] = None

    @unittest.skipUnless(
        hasattr(api, "_assemble") and hasattr(native, "_build_many_real"),
        "requires real request assembly and graph construction",
    )
    def test_replaced_source_checks_every_width_before_reusing_old_graph(self):
        from tests.modules.scenarios import devices

        defaults = dict(api._DEFAULTS, hardware=devices(), candidates=[], strategies=[])

        def assemble(source, config, **options):
            return api._assemble(source, config, {**defaults, **options}, None)

        def config(width):
            return {"inputs": {"x": {"shape": [1, 2, width]}}}

        def build(context):
            return native._build_many_real(context.request).models[0]

        once = PROJECTION.replace("self.proj(self.proj(x))", "self.proj(x)")
        # Give this run distinct source bytes, including when the suite repeats.
        once += f"\n# {self.path.parent.name}\n"
        structure = {"width": 4}
        self.path.write_text(once.replace("width, width", "8, width"), encoding="utf-8")
        first = assemble(self.path, config(8), structure=structure)
        self.assertEqual(first.evidence.cache_state, "miss")
        old = build(first)
        self.assertEqual(tuple(old.parameters[0].spec.shape), (8, 4))
        self.path.write_text(once.replace("width, width", "4, width"), encoding="utf-8")
        self.assertIs(build(assemble(first.evidence.text, config(8), models=[old])), old)

        for cache in (True, True, False):
            for widths in ((4, 8), (8,)):
                rows = [native.Microbatch([2], 2, **config(w)) for w in widths]
                explicit = native.Workload("step", rows)
                cfg = config(widths[0])
                cfg["microbatches"] = [{}] + [config(w) for w in widths[1:]]
                index = len(widths) - 1
                message = f"microbatch {index} @x expected width 4.*line=8.*line=9.*line=6"
                for inputs, workload in ((cfg, None), (config(4), explicit)):
                    with (
                        self.subTest(cache=cache, widths=widths, explicit=workload is not None),
                        self.assertRaisesRegex(ValueError, message),
                    ):
                        assemble(
                            self.path,
                            inputs,
                            structure=structure,
                            models=[old],
                            workload=workload,
                            cache=cache,
                        )
            fixed = assemble(self.path, config(4), structure=structure, cache=cache)
            self.assertEqual(fixed.evidence.cache_state, "hit" if cache else "disabled")
            self.assertEqual(fixed.evidence.text, first.evidence.text)
            self.assertEqual(tuple(build(fixed).parameters[0].spec.shape), (4, 4))

    def test_rebinding_does_not_redirect_previous_uses(self):
        body = "a = self.left(x)\n        a = self.right(x)\n        return a + a"
        graph = logical(
            self.source(INDEPENDENT.replace("return self.left(x) + self.right(x)", body)).text
        )
        left, right, add = graph.nodes
        self.assertNotEqual(left.params, right.params)
        self.assertEqual(list(add.inputs.values()), [right.outputs["Y"]] * 2)
        self.assertEqual(
            [name for name, *_ in phases(graph) if name.endswith("Wgrad")], ["n1/Wgrad"]
        )

    def test_weight_identity_survives_hot_cache_and_roundtrip(self):
        for target, owner, writers in (("left", 0, [0, 2]), ("right", 1, [1, 2])):
            source = INDEPENDENT.replace(
                "return self.left(x) + self.right(x)", "return self.last(self.right(self.left(x)))"
            ).replace(
                "\n\n    def forward", f"\n        self.last = self.{target}\n\n    def forward"
            )
            for state in ("miss", "hit"):
                result = self.source(source)
                self.assertEqual(result.cache_state, state)
                graph = logical(result.text)
                self.assertEqual([n.params["W"] for n in graph.nodes], ["p0", "p1", f"p{owner}"])
                self.assertTrue(all(n.args["tp"] == "replicate" for n in graph.nodes))
                ir = partition(graph, Mesh())
                total = ir.phases[f"p{owner}/GradSum"]
                self.assertCountEqual(
                    total.dependencies, [ir.phases[f"n{i}/Wgrad"].writes[0].ref for i in writers]
                )
                gradient = ir.values[total.writes[0].ref]
                self.assertEqual(ir.values[gradient.gradient_of].name, f"p{owner}")

    def test_repeated_layer_and_independent_unrolling(self):
        source = LOOP.replace("return x", "return self.proj(x)")
        result = self.source(source)
        hot = self.source(source)
        self.assertIs(result.text, hot.text)
        (row,) = [origin for origin in result.origins.values() if origin.loop]
        self.assertEqual((row.count, row.point, row.owner), (3, 0, 0))
        repeated = logical(result.text)
        direct = logical("""layer A, B, C
            flow Net [x] -> [y] { [x] -> A -> B -> C -> Linear<out:4,share:w0> -> [y] }
            flow A [x] -> [y] { [x] -> Linear<out:4,share:w0> -> [y] }
            flow B [x] -> [y] { [x] -> Linear<out:4,share:w0> -> [y] }
            flow C [x] -> [y] { [x] -> Linear<out:4,share:w0> -> [y] }""")
        for graph, last in ((repeated, 1), (direct, 3)):
            self.assertEqual(len({n.path for n in graph.nodes}), 4)
            self.assertEqual(len({n.layer for n in graph.nodes}), 4)
            self.assertEqual(graph.nodes[3].path, f"Net/Linear#{last}")
        for i, (a, b) in enumerate(zip(repeated.nodes, direct.nodes)):
            if i < 3:
                self.assertEqual(a.layer, f"Net/Block#0[{i}]")
                self.assertEqual(b.layer, f"Net/{'ABC'[i]}#{i}")
            self.assertEqual(
                (a.op, a.params, a.inputs, a.outputs), (b.op, b.params, b.inputs, b.outputs)
            )
        self.assertEqual(phases(repeated), phases(direct))
        colliding = self.source(LOOP.replace("Net", "Block").replace("x", "v0"))
        self.assertIn("repeat 3 Block1", colliding.text)
        self.assertEqual(len(dsl.expand(colliding.text, {})["operators"]), 3)

    def test_coincident_locations_and_nested_frames(self):
        source = LOOP.replace("range(3)", "range(2)").replace(
            "x = self.proj(x)",
            "x = x + x + x\n            for _ in range(2):\n                x = self.proj(x)",
        )
        result = self.source(source)
        origins = [site for site in result.origins.values() if site.frame is not None]
        self.assertEqual(
            [(o.point, o.frame.index) for o in origins],
            [(p, i) for i in range(2) for p in range(3)],
        )
        self.assertEqual(origins[0].site, origins[1].site)
        program = dsl.expand(result.text, {})
        self.assertEqual(len(program["operators"]), 8)
        previous = "@x"
        for i in (0, 4):
            first, second, _, last = program["operators"][i : i + 4]
            self.assertEqual(first["inputs"], [previous] * 2)
            self.assertEqual(second["inputs"], [first["path"] + ":0", previous])
            previous = last["path"] + ":0"
        self.assertEqual(result.counts.C, 4)

    def test_reject_large_work_before_interpreting(self):
        for source in (
            LOOP.replace("range(3)", "range(1000000000)"),
            LOOP.replace("range(3)", "range(1000000000)").replace("x = self.proj(x)", "x = x"),
            LOOP.replace("range(3)", "range(50000)").replace(
                "x = self.proj(x)", "for _ in range(50000):\n                x = self.proj(x)"
            ),
            LOOP.replace("return x", "return " + "+".join(["x"] * 10000)),
        ):
            with self.assertRaisesRegex(ValueError, "available"):
                self.source(source)
        self.assertEqual(len(self.extractor._cache), 0)
        good = self.source(LOOP, budget=Budget(operators=3, flows=3, comparisons=3))
        self.assertEqual((good.counts.N, good.counts.F, good.counts.C), (3, 3, 3))
        with self.assertRaisesRegex(ValueError, "operators"):
            self.source(LOOP, budget=Budget(operators=2))

    def test_simultaneous_misses_and_independent_status(self):
        self.path.write_text(LOOP, encoding="utf-8")
        barrier = Barrier(2)
        cache = self.extractor._cache
        lookup = cache.lookup

        def synchronized(key):
            saved = lookup(key)
            barrier.wait(timeout=10)
            return saved

        cache.lookup = synchronized
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                calls = [
                    pool.submit(self.extractor._extract, self.path, {"width": 4}, Budget(), True)
                    for _ in range(2)
                ]
                results = [call.result() for call in calls]
            finally:
                del cache.lookup
            self.assertEqual([r.cache_state for r in results], ["miss", "miss"])
            self.assertEqual(len(cache), 1)
            calls = [
                pool.submit(self.extractor._extract, self.path, {"width": w}, Budget(), True)
                for w in (4, 8)
            ]
            self.assertEqual([call.result().ports["x"].width for call in calls], [4, 8])
        self.assertEqual(self.source(LOOP).cache_state, "hit")
        self.assertEqual(self.source(LOOP, cache=False).cache_state, "disabled")

    def test_parse_once_per_cold_preflight_and_again_for_expansion(self):
        calls = []
        parser_code = dsl.PARSER.parse.__code__

        def count(frame, event, _arg):
            if event == "call" and frame.f_code is parser_code:
                calls.append(1)

        previous = sys.getprofile()
        sys.setprofile(count)
        try:
            for rates, parses in (("a", 2), ("a", 3), ("b", 5)):
                budget = Budget(rates=rates)
                result = self.source(LOOP, budget=budget)
                counts = preflight(result.text, {}, budget, result.counts)
                self.assertIs(counts, result.counts)
                with workspace(budget.reserve(counts.bytes)):
                    dsl.expand(result.text, {})
                self.assertEqual(len(calls), parses)
        finally:
            sys.setprofile(previous)

    def test_text_charge_follows_the_last_reference(self):
        gc.collect()
        start = native._host_usage()[1]
        first = self.source(PROJECTION).text
        hot = self.source(PROJECTION).text
        second = self.source(RESIDUAL).text
        self.assertIs(first, hot)
        with self.assertRaises(AttributeError):
            first._hold = None
        with self.assertRaises(AttributeError):
            del first._hold
        while self.extractor._cache.evict():
            pass
        del self.extractor
        expected = start + first._hold.bytes + second._hold.bytes
        self.assertEqual(native._host_usage()[1], expected)
        del first
        self.assertEqual(native._host_usage()[1], expected)
        logical(hot)
        logical(second)
        del hot
        self.assertEqual(native._host_usage()[1], start + second._hold.bytes)
        del second
        self.assertEqual(native._host_usage()[1], start)

    def test_eviction_rechecks_the_actual_amount_returned(self):
        gc.collect()
        budget = Budget()
        before = native._host_usage()[1]
        captured = self.source(PROJECTION, budget=budget).text
        limit, used, pending, _ = native._host_usage()
        self.assertGreater(used - before, captured._hold.bytes)
        target = limit - before - pending
        with self.assertRaises(MemoryError):
            budget.reserve(target)
        self.assertEqual(len(self.extractor._cache), 0)
        self.assertEqual(native._host_usage()[1], before + captured._hold.bytes)
        self.assertEqual(
            budget.reserve(target - captured._hold.bytes).bytes, target - captured._hold.bytes
        )
        del captured
        self.source(RESIDUAL, budget=budget)
        self.assertEqual(budget.reserve(target).bytes, target)
        self.assertEqual(len(self.extractor._cache), 0)
        self.assertEqual(native._host_usage()[1], before)

    def test_extraction_distinguishes_host_limit_from_allocation_failure(self):
        self.path.write_text(LOOP, encoding="utf-8")
        gc.collect()
        limit, live, pending, _ = native._host_usage()
        held = native._hold(limit - live - pending - 500000)
        with self.assertRaisesRegex(ValueError, r"model.py.*line=9.*repeat 3.*requested=.*available="):
            self.extractor.extract(self.path, {"width": 4})
        self.assertEqual(len(self.extractor._cache), 0)
        with self.assertRaises(MemoryError) as failure:
            native._hold(500001, self.extractor._cache)
        self.assertIs(type(failure.exception), MemoryError)
        del held
        gc.collect()
        self.assertEqual(native._host_usage()[1:3], (live, pending))

        class FailedRead(dict):
            def items(self):
                raise MemoryError("allocation failed")

        with self.assertRaisesRegex(MemoryError, "allocation failed"):
            self.extractor.extract(self.path, FailedRead(width=4))
        self.assertEqual(self.source(LOOP).cache_state, "miss")

    def test_optional_cache_publication_can_lose_its_headroom(self):
        class Crowded(Budget):
            def check_expand(self, counts):
                super().check_expand(counts)
                limit, live, pending, _ = native._host_usage()
                self.held = native._hold(limit - live - pending - 128)

        for limit in (0, self.extractor._cache.limit):
            self.extractor._cache.limit = limit
            budget = Crowded()
            evidence = self.source(LOOP, budget=budget)
            self.assertEqual((evidence.cache_state, evidence.counts.N), ("miss", 3))
            self.assertEqual(len(self.extractor._cache), 0)
            del budget.held
        self.assertEqual(self.source(LOOP).cache_state, "miss")
        self.assertEqual(self.source(LOOP).cache_state, "hit")


class Preflight(unittest.TestCase):
    def compare(self, text, args=None):
        args = args or {}
        budget = Budget()
        c = preflight(text, args, budget)
        with workspace(budget.reserve(c.bytes)):
            program = dsl.expand(text, args)
        calls = [op["path"] for op in program["operators"]]
        layers = list(program["flows"])
        paths = calls + layers
        self.assertEqual((c.N, c.F), (len(calls), len(layers) - 1))
        self.assertEqual((c.P, c.M), (sum(map(len, paths)), max(map(len, paths))))
        return c

    def test_nested_repeats_lanes_aliases_and_records(self):
        counts = self.compare("""layer B
            flow Net [x] -> [y] { [x] -> repeat 11 B -> [a] [a] -> Unlisted -> [y] }
            flow B [x] -> [y] { [x] -> repeat 12 SiLU -> [y] }
            flow Unlisted [x] -> [y] { y = x }""")
        self.assertEqual((counts.N, counts.F, counts.C), (132, 12, 12))
        self.compare("""record R { v? }
            flow Net [x] -> [y] {
                a = R{}
                (x,x) -> lanes:SiLU -> (b,c)
                [b,c] -> Add -> [y]
            }""")
        self.compare("""flow Net<mode=true, flag=true> [x] -> [y] {
            match $mode -> [z] {
                true {
                    [x] -> a:Linear<out:4> -> [u]
                    match $flag -> [z] {
                        true { [u] -> Linear<out:4,share:@a.W> -> [z] }
                        false { z = u }
                    }
                }
                false { [x] -> repeat 1000000000 SiLU -> [z] }
            }
            [z] -> GELU -> [y]
        }""")

    def test_nested_branch_owner_is_local_to_each_repeated_call(self):
        text = """flow Net [x] -> [y] { [x] -> repeat 3 Local -> [y] }
            flow Local<mode=true, flag=true> [x] -> [y] {
                match $mode -> [y] {
                    true {
                        [x] -> a:Linear<out:4> -> [u]
                        match $flag -> [y] {
                            true { [u] -> Linear<out:4,share:@a.W> -> [y] }
                            false { y = u }
                        }
                    }
                    false { y = x }
                }
            }"""
        shared = text.replace("a:Linear<out:4>", "a:Linear<out:4,share:common>")
        for flow, owners in ((text, [0, 0, 1, 1, 2, 2]), (shared, [0] * 6)):
            counts = self.compare(flow)
            self.assertEqual((counts.N, counts.F), (6, 3))
            graph = logical(flow)
            self.assertEqual([n.params["W"] for n in graph.nodes], [f"p{i}" for i in owners])
            self.assertEqual(len(graph.parameters), len(set(owners)))
            ir = partition(graph, Mesh())
            for owner in set(owners):
                writers = [i for i, p in enumerate(owners) if p == owner]
                total = ir.phases[f"p{owner}/GradSum"]
                self.assertCountEqual(
                    total.dependencies, [ir.phases[f"n{i}/Wgrad"].writes[0].ref for i in writers]
                )
                gradient = ir.values[total.writes[0].ref]
                self.assertEqual(ir.values[gradient.gradient_of].name, f"p{owner}")

        escaped = """flow Net<mode=true> [x] -> [y] {
            match $mode -> [z] {
                true { [x] -> a:Linear<out:4> -> [z] }
                false { z = x }
            }
            [z] -> Linear<out:4,share:@a.W> -> [y]
        }"""
        with self.assertRaisesRegex(ValueError, "invalid parameter owner"):
            preflight(escaped, {}, Budget())
        with self.assertRaisesRegex(ValueError, "invalid parameter owner"):
            dsl.expand(escaped, {})

    def test_branch_scope_charges_only_the_aliases_declared_before_it(self):
        def difference(alias):
            line = f"[x] -> {alias}SiLU -> [w]"
            branch = "match $f -> [z] { true { z=x } false { z=x } }"
            flow = "flow Net<f=true> [x] -> [w] { "
            before = preflight(flow + line + branch + " }", {}, Budget())
            after = preflight(flow + branch + line + " }", {}, Budget())
            return before.bytes - after.bytes

        # Two validation arms and one selected expansion copy the earlier alias.
        self.assertEqual(difference("a:") - difference(""), 3 * SLOT)

    def test_all_arms_checked_only_selected_counts_instantiated(self):
        self.compare(STACK.replace("GELU", "repeat 1000000000 GELU"))
        for text in (
            STACK.replace("GELU", "Missing"),
            STACK.replace("proj:Linear<out:8>", "Stack"),
            STACK.replace("repeat $depth", "repeat 1000000000"),
            STACK.replace("proj:Linear<out:8>", "repeat 1000000 SiLU").replace(
                "depth=2", "depth=1000000"
            ),
        ):
            with self.assertRaises(ValueError):
                preflight(text, {}, Budget())
        with self.assertRaisesRegex(ValueError, "require failed.*mode"):
            preflight(
                STACK.replace("match $mode", "require $mode == full\n    match $mode"), {}, Budget()
            )

    def test_binding_error_matches_first_real_call_path(self):
        text = """flow Net [x] -> [y] {
            [x] -> a:B<n:1> -> b:B<n:0> -> [y]
        }
        flow B<n> [x] -> [y] { [x] -> repeat $n SiLU -> [y] }"""
        for bad, path in (
            (text, "Net/b line 4"),
            (text.replace("b:B", "repeat 4 b:B"), "Net/b[0] line 4"),
            (text.replace("repeat $n SiLU", "Linear<out:$n>"), "Net/b/Linear#0 line 4"),
        ):
            with self.assertRaises(ValueError) as actual:
                preflight(bad, {}, Budget())
            with self.assertRaises(ValueError) as reference:
                dsl.expand(bad, {})
            self.assertIn(path, str(actual.exception))
            self.assertEqual(str(actual.exception), str(reference.exception))
            self.assertEqual(type(actual.exception.__cause__), type(reference.exception.__cause__))

    def test_domain_scans_include_static_dynamic_and_rebinding(self):
        text = """flow Net [x] -> [y] { [x] -> repeat 4 B -> [y] }
            flow B<t:{1,2,3}=3> [x] -> [y] {
                match $t -> [y] { 1,2 { y=x } 3 { y=x } }
            }"""
        budget = Budget(scans=54)
        counts = preflight(text, {}, budget)
        self.assertEqual((counts.defaults, counts.static, counts.dynamic), (3, 9, 24))
        self.assertEqual((budget.scanned, counts.scans), (18, 36))
        with self.assertRaisesRegex(ValueError, "domain scans"):
            preflight(text, {}, Budget(scans=53))
        self.assertIs(counts, preflight(text, {}, Budget(scans=36), counts))
        with self.assertRaisesRegex(ValueError, "domain scans"):
            preflight(text, {}, Budget(scans=35), counts)
        with self.assertRaisesRegex(ValueError, "domain scans"):
            preflight(text.replace("repeat 4", "repeat 1000000"), {}, Budget(scans=10_000))

    def test_value_edges_aliases_depth_cycle_and_typed_keys(self):
        budget = Budget(depth=8)
        shared = [0]
        args = {"m": [shared, shared]}
        copy = snapshot_arguments(args, budget)
        self.assertIs(copy["m"][0], copy["m"][1])
        self.assertIsNot(copy["m"][0], shared)
        self.assertEqual(inspect_values(copy["m"], budget).total.visits, 5)
        key = typed(copy, budget)
        self.assertEqual(key, typed({"m": [[0], [0]]}, budget))
        for other in ([(0,), [0]], [[False], [0]], [[0, 0]], [[0], [0.0]]):
            self.assertNotEqual(key, typed({"m": other}, budget))
        text = "flow Net<m> [x] -> [y] { [x] -> B<v:$m> -> [y] } flow B<v> [x] -> [y] { y=x }"
        counts = preflight(text, copy, budget)
        shared.append(1)
        program = dsl.expand(text, copy)
        self.assertEqual(program["flows"]["Net/B#0"]["args"]["v"], [[0], [0]])
        self.assertIsNot(counts, preflight(text, args, budget, counts))
        tree = [[[0]]]
        with self.assertRaisesRegex(ValueError, "depth"):
            snapshot_arguments({"m": tree, "n": [[[[tree]]]]}, budget)
        cycle = []
        cycle.append(cycle)
        with self.assertRaisesRegex(ValueError, "circular"):
            snapshot_arguments({"m": cycle}, Budget())
        value = 0
        for _ in range(40):
            value = [value, value]
        with self.assertRaisesRegex(ValueError, "limit"):
            snapshot_arguments({"m": value}, Budget())

    def test_unrecognized_string_subclasses_cannot_reuse_a_typed_binding(self):
        class Mode(str, Enum):
            OK = "ok"

        text = """flow Net<m> [x] -> [y] { [x] -> B<p:"ok"> -> B<p:$m> -> [y] }
            flow B<p> [x] -> [y] { [x] -> C<q:$p> -> [y] }
            flow C<q="ok"> [x] -> [y] { y=x }"""
        counts = self.compare(text, {"m": "ok"})
        for prior in (None, counts):
            with self.assertRaisesRegex(TypeError, "template value type Mode"):
                preflight(text, {"m": Mode.OK}, Budget(), prior)
        self.assertNotEqual(typed("ok", Budget()), typed(dsl.EnumValue("ok"), Budget()))

    def test_stack_guard_includes_parent_calls(self):
        definitions = [f"flow F{i} [x] -> [y] {{ [x] -> F{i + 1} -> [y] }}" for i in range(16)]
        text = "\n".join([*definitions, "flow F16 [x] -> [y] { y=x }"])
        self.assertEqual(self.compare(text).F, 16)
        counts = preflight(text, {}, Budget(stack=68))
        self.assertEqual(counts.stack[-1][1], 68)
        with self.assertRaisesRegex(ValueError, "expand stack"):
            preflight(text, {}, Budget(stack=67), counts)

    def test_operator_binding_and_branches_include_their_parent_frames(self):
        chain = "\n".join(
            f"flow F{i}<m> [x] -> [y] {{ [x] -> F{i + 1}<m:$m> -> [y] }}" for i in range(16)
        )
        value = 1
        for _ in range(12):
            value = (value,)
        for body, frames in (
            ("[x] -> SiLU -> [y]", 71),
            ("require $flag == true y=x", 69),
            ("match $flag -> [y] { true { y=x } false { y=x } }", 70),
        ):
            text = chain + f"\nflow F16<m,flag=true> [x] -> [y] {{ {body} }}"
            args = {"m": value}
            counts = preflight(text, args, Budget(stack=frames))
            self.assertEqual(counts.stack[-1][1], frames)
            self.assertEqual(len(dsl.expand(text, args)["flows"]), 17)
            for prior in (None, counts):
                with self.assertRaisesRegex(ValueError, "F16#0.*expand stack"):
                    preflight(text, args, Budget(stack=frames - 1), prior)

    def test_exact_host_capacity_recheck_without_replaying(self):
        gc.collect()
        budget = Budget()
        budget.cache = ModelExtractor()._cache
        counts = preflight(STACK, {}, budget)
        limit, used, pending, _ = native._host_usage()
        extra = budget.reserve(limit - used - pending - counts.bytes)
        one = budget.reserve(1)
        with self.assertRaises(MemoryError):
            preflight(STACK, {}, budget, counts)
        del one
        self.assertIs(preflight(STACK, {}, budget, counts), counts)
        with workspace(budget.reserve(counts.bytes)):
            self.assertEqual(len(dsl.expand(STACK, {})["operators"]), 3)
        del extra
        self.assertEqual(native._host_usage()[1:3], (used, pending))

    def test_program_keeps_the_workspace_until_last_use(self):
        gc.collect()
        budget = Budget()
        counts = preflight(STACK, {}, budget)
        baseline = native._host_usage()[1]
        with workspace(budget.reserve(counts.bytes)):
            program = dsl.expand(STACK, {})
        self.assertEqual(native._host_usage()[1], baseline + counts.bytes)
        self.assertEqual(len(program["operators"]), 3)
        del program
        self.assertEqual(native._host_usage()[1], baseline)

    def test_workspace_follows_nested_exceptions_and_causes(self):
        text = """record R { v? }
            flow Net [x] -> [y] { a = R{} [a.v] -> SiLU -> [y] }"""
        gc.collect()
        baseline = native._host_usage()[1]
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            with workspace(native._hold(1000)):
                with (
                    self.assertRaisesRegex(ValueError, "present tensor") as failure,
                    workspace(native._hold(2000)),
                ):
                    dsl.expand(text, {})
                cause = failure.exception.__cause__
                self.assertEqual(cause._flow_storage[0].bytes, 2000)
                self.assertEqual(native._host_usage()[1], baseline + 3000)
                del failure
                self.compare(STACK)
                self.assertEqual(native._host_usage()[1], baseline + 3000)
            self.assertEqual(native._host_usage()[1], baseline + 2000)
            del cause
            gc.collect()
            self.assertEqual(native._host_usage()[1], baseline)
        finally:
            if was_enabled:
                gc.enable()
