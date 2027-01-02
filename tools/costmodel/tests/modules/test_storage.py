import unittest

from costmodel.compiler import partition
from costmodel.ir import GradientTargets, Mesh, trace


class StorageBehavior(unittest.TestCase):
    def test_nested_views_keep_root_strides_and_charge_only_gradient_copies(self):
        flow = """flow Net [x] -> [a,b,c] {
            [x] -> Split<left:2> -> [a,rest]
            [rest] -> Split<left:3> -> [b,c]
        }"""
        graph = trace(
            flow, {"x": {"shape": [2, 3, 8]}}, goals=GradientTargets(inputs=["x"])
        )
        ir = partition(graph, Mesh())
        root = ir.values["@x"]
        for output, offset, width in (("a", 0, 2), ("b", 2, 3), ("c", 5, 3)):
            view = ir.values[graph.outputs[output]]
            self.assertEqual((view.storage, view.offset), (root.storage, offset))
            self.assertEqual(tuple(view.strides), (24, 8, 1))
            self.assertEqual(view.bytes, 2 * 3 * width * 2)
        self.assertEqual(ir.storage[root.storage].capacity, 96)
        for field in ("read_bytes", "write_bytes"):
            self.assertEqual(ir.summary["forward"][field], 0)
            self.assertEqual(ir.summary["backward"][field], 2 * 3 * (6 + 8) * 2)

    def test_zero_stages_shard_weights_gradients_and_optimizer_independently(self):
        flow = """comm grad:AllReduce on dp
        comm grad:ReduceScatter on dp
        comm weight:AllGather on dp
        flow Net [x] -> [y] { [x] -> Linear<out:5> -> [y] }"""
        graph = trace(
            flow, {"x": {"shape": [4, 3]}}, goals=GradientTargets(inputs=["x"])
        )
        # 15 BF16 parameters, FP32 gradients and two FP32 moments. Four shards need 16 slots.
        for zero, weights, gradients, moments, gathers in (
            (0, 30, 60, 120, 0),
            (1, 30, 60, 32, 0),
            (2, 30, 16, 32, 0),
            (3, 8, 16, 32, 2),
        ):
            with self.subTest(zero=zero):
                ir = partition(graph, Mesh(dp=4, zero=zero))
                summary = ir.summary
                self.assertEqual(summary["resident_weight_bytes"], weights)
                self.assertEqual(summary["resident_gradient_bytes"], gradients)
                self.assertEqual(summary["optimizer_bytes"], moments)
                self.assertEqual(summary["weight_gathers"], gathers)
                sync = ir.phases["p0/Sync.dp"]
                if zero < 2:
                    self.assertEqual(
                        (sync.communication.kind, sync.send_bytes), ("AllReduce", 90)
                    )
                else:
                    self.assertEqual(
                        (sync.communication.kind, sync.send_bytes),
                        ("ReduceScatter", 48),
                    )
                    self.assertEqual((sync.read_bytes, sync.write_bytes), (64, 16))
                    self.assertEqual(sync.reads[0].padding_bytes, 4)
                    self.assertEqual(sync.comm_scratch_bytes, 4)

    def test_gtp_alignment_pads_transport_but_preserves_compute(self):
        flow = """comm weight:AllGather on gtp_remat
        comm grad:ReduceScatter on gtp_remat
        flow Net [x] -> [y] { [x] -> Linear<out:6> -> [y] }"""
        graph = trace(
            flow, {"x": {"shape": [4, 3]}}, goals=GradientTargets(inputs=["x"])
        )
        with self.assertRaisesRegex(ValueError, "gtp_alignment"):
            partition(graph, Mesh(gtp=4))
        ir = partition(graph, Mesh(gtp=4, gtp_alignment=2))
        self.assertEqual(tuple(ir.values["p0"].local), (3, 2))
        gathers = [p for p in ir.phases if p.communication.kind == "AllGather"]
        self.assertEqual([p.send_bytes for p in gathers], [36, 36])
        self.assertEqual([p.writes[0].padding_bytes for p in gathers], [12, 12])
        self.assertEqual(ir.phases["n0/Forward"].read_bytes, (3 + 3 * 6) * 2)
        self.assertEqual(
            ir.phases["n0/Forward"].compute["TensorCore.bf16xbf16.fp32"], 2 * 3 * 6
        )
        self.assertEqual(ir.phases["p0/Sync.gtp_remat"].comm_scratch_bytes, 3 * 2 * 4)


class RecomputeBehavior(unittest.TestCase):
    def setUp(self):
        source = """comm weight:AllGather on fsdp
        comm grad:ReduceScatter on fsdp
        flow Net [x] -> [y] {
            [x] -> Linear<out:8> -> SiLU -> Linear<out:8> -> [y]
        }"""
        self.model = trace(
            source, {"x": {"shape": [4, 2, 8]}}, goals=GradientTargets(inputs=["x"])
        )
        self.mesh = Mesh(fsdp=2)

    def test_replay_only_required_activations_and_rewire_consumers(self):
        original = partition(self.model, self.mesh)
        replay = partition(self.model, self.mesh, {"recompute": ["*"]})
        self.assertEqual(
            [p.owner for p in replay.phases if p.name == "Recompute"], ["n0", "n1"]
        )
        self.assertEqual(original.summary["saved_candidate_bytes"], 3 * 64)
        self.assertEqual(replay.summary["saved_candidate_bytes"], 64)
        for ref, consumer in (("v1", "n1/Recompute"), ("v2", "n2/Wgrad")):
            saved = replay.values[ref]
            self.assertIn(saved.replay, replay.phases[consumer].dependencies)
            self.assertNotEqual(replay.values[saved.replay].storage, saved.storage)

    def test_weight_lifetime_controls_reuse_across_three_reads(self):
        for policy, expected in (
            ({"retain_forward": ["p0"]}, (0, 0, 0)),
            ({}, (0, 1, 1)),
            ({"release_after_recompute": ["p0"]}, (0, 1, 2)),
        ):
            with self.subTest(policy=policy):
                ir = partition(self.model, self.mesh, {"recompute": ["*"], **policy})
                restored = ir["parameters"]["p0"]["restorations"]
                self.assertEqual(len(restored), len(set(expected)))
                for name, slot in zip(("Forward", "Recompute", "Dgrad"), expected):
                    phase = ir.phases["n0/" + name]
                    (weight,) = [ir.values[a.ref] for a in phase.reads if a.port == "W"]
                    self.assertEqual(weight.name, restored[slot])

    def test_conflicting_lifetimes_are_rejected(self):
        policy = {"retain_forward": ["p0"], "release_after_recompute": ["p0"]}
        with self.assertRaisesRegex(ValueError, "conflicting recovery lifetimes"):
            partition(self.model, self.mesh, policy)

    def test_sample_recompute_is_independent_of_legacy_rng_hint(self):
        flow = """flow Net [scores] -> [y] {
            [scores] -> Sample -> Embedding<vocab:16,dim:4> -> [y]
        }"""
        model = trace(flow, {"scores": {"shape": [1, 4, 16]}})
        policy = {"recompute": ["*"]}
        plain = partition(model, Mesh(), policy)
        hinted = partition(model, Mesh(), {**policy, "replay_rng": ["n0"]})
        for ir in (plain, hinted):
            replay = ir.phases["n0/Recompute"]
            self.assertEqual(replay.compute, {"CUDA.fp32": 4 * 16})
            gradient = ir.phases["n1/Wgrad"]
            self.assertIn(replay.writes[0].ref, gradient.dependencies)
            self.assertNotIn(ir.phases["n0/Forward"].writes[0].ref, gradient.dependencies)
        self.assertEqual(plain, hinted)


class PipelineIntegration(unittest.TestCase):
    def test_shared_weight_and_gradient_return_to_the_correct_stage(self):
        source = """comm weight:SendRecv on pp
        comm grad:SendRecv on pp
        flow Net [x] -> [y] {
            [x] -> Linear<out:8,share:w> -> SendRecv<stage:1> -> Linear<out:8,share:w> -> [y]
        }"""
        inputs = {"x": {"shape": [1, 4, 8]}}
        model = trace(source, inputs, goals=GradientTargets(inputs=["x"]))
        ir = partition(model, Mesh(pp=2))
        self.assertEqual(len(ir.parameters), 1)
        transfers = [p for p in ir.phases if p.communication.kind == "SendRecv"]
        self.assertCountEqual(
            [(p.stage, p.send_bytes) for p in transfers],
            [(0, 64), (1, 64), (0, 128), (1, 256)],
        )
        (weight,) = [p for p in transfers if p.send_bytes == 128]
        (returned,) = [p for p in transfers if p.send_bytes == 256]
        self.assertIn(weight.writes[0].ref, ir.phases["n2/Forward"].dependencies)
        self.assertIn(weight.writes[0].ref, ir.phases["n2/Dgrad"].dependencies)
        self.assertEqual(returned.reads[0].ref, ir.phases["n2/Wgrad"].writes[0].ref)
        merge = ir.phases["p0/GradSum"]
        self.assertEqual(merge.stage, 0)
        self.assertCountEqual(
            merge.dependencies,
            [returned.writes[0].ref, ir.phases["n0/Wgrad"].writes[0].ref],
        )
