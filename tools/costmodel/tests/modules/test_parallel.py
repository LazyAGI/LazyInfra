import unittest
from itertools import product

from costmodel.compiler import partition, partition_batch
from costmodel.ir import GradientTargets, Mesh, trace
from costmodel.ops import LocalTensorSpec, TensorSpec


class MeshInterface(unittest.TestCase):
    def test_invalid_degrees_and_overlapping_sharding(self):
        for options in (
            {"tp": True},
            {"tp": 0},
            {"tp": 3, "etp": 2},
            {"tp": 2, "gtp": 3},
            {"dp": 3, "fsdp": 2},
            {"dp": 4, "fsdp": 2, "zero": 2},
            {"dp": 4, "zero": 4},
            {"sp": 1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Mesh(**options)

    def test_layout_cannot_slice_the_same_physical_axis_twice(self):
        mesh = Mesh(tp=4, etp=2, dp=4, fsdp=2)
        spec = TensorSpec([16, 16])
        for overlap in ({"tp": "S1", "etp": "S0"}, {"dp": "S0", "fsdp": "S1"}):
            with (
                self.subTest(overlap=overlap),
                self.assertRaisesRegex(ValueError, "overlapping"),
            ):
                LocalTensorSpec(spec, overlap).local(mesh)
        independent = LocalTensorSpec(spec, {"etp": "S1", "expert_replica": "S0"})
        self.assertEqual(independent.local(mesh), [8, 8])

    def test_divisibility_is_checked_per_fused_segment(self):
        mesh = Mesh(tp=4)
        for widths in ([6, 6], [2, 4, 6]):
            spec = TensorSpec([1, 12], segments=widths)
            with (
                self.subTest(widths=widths),
                self.assertRaisesRegex(ValueError, "evenly partition"),
            ):
                LocalTensorSpec(spec, {"tp": "S-1"}).local(mesh)
        spec = TensorSpec([1, 12], segments=[4, 8])
        self.assertEqual(LocalTensorSpec(spec, {"tp": "S-1"}).local(mesh), [1, 3])


class MeshBehavior(unittest.TestCase):
    def test_coordinates_cover_devices_once_with_nested_groups(self):
        mesh = Mesh(tp=4, dp=4, cp=2, ep=2, pp=2, fsdp=2, etp=2)
        groups = mesh.groups()
        self.assertEqual(groups["world_size"], 128)
        self.assertEqual(groups["data_degree"], 8)
        axes = list(groups["coordinates"].values())
        ranks = [
            sum(i * axis["stride"] for i, axis in zip(coords, axes))
            for coords in product(*(range(a["degree"]) for a in axes))
        ]
        self.assertEqual(sorted(ranks), list(range(128)))
        for rank in ranks:
            base = rank // 4 * 4
            lane = rank % 4
            self.assertEqual(
                mesh.etp_members(rank), [base + lane // 2 * 2 + i for i in range(2)]
            )
            self.assertEqual(
                mesh.expert_replicas(rank), [base + lane % 2, base + lane % 2 + 2]
            )


class TensorParallelBehavior(unittest.TestCase):
    def setUp(self):
        self.source = """flow MLP [x] -> [y] {
            [x] -> g -> Linear<out:16,tp:column> -> Linear<out:8,tp:row> -> f -> [y]
        }"""
        self.inputs = {"x": {"shape": [1, 4, 8], "sequence_parallel": True}}
        self.model = trace(
            self.source, self.inputs, goals=GradientTargets(inputs=["x"])
        )

    def test_tp_conserves_each_product_and_keeps_linear_identity(self):
        before = self.model.portable()
        for tp in (1, 2, 4):
            with self.subTest(tp=tp):
                ir = partition(self.model, Mesh(tp=tp))
                self.assertIs(ir.model, self.model)
                self.assertEqual(tuple(ir.values["p0"].local), (8, 16 // tp))
                self.assertEqual(tuple(ir.values["p1"].local), (16 // tp, 8))
                for node in ("n1", "n2"):
                    self.assertEqual(ir["nodes"][node]["op"], "Linear")
                    for phase in ("Forward", "Dgrad", "Wgrad"):
                        work = ir.phases[f"{node}/{phase}"].compute
                        self.assertEqual(
                            work["TensorCore.bf16xbf16.fp32"] * tp, 2 * 4 * 8 * 16
                        )
        self.assertEqual(self.model.portable(), before)

    def test_sequence_parallelism_changes_collective_placement(self):
        # 64 B activation over four ranks. One gather or scatter moves 3 x 16 B.
        for sp, expected in (
            (
                False,
                [("n3/Forward", "AllReduce", 96), ("n0/Backward", "AllReduce", 96)],
            ),
            (
                True,
                [
                    ("n0/Forward", "AllGather", 48),
                    ("n3/Forward", "ReduceScatter", 48),
                    ("n3/Backward", "AllGather", 48),
                    ("n0/Backward", "ReduceScatter", 48),
                ],
            ),
        ):
            with self.subTest(sp=sp):
                ir = partition(self.model, Mesh(tp=4, sp=sp))
                self.assertEqual(
                    [
                        (p.id, p.communication.kind, p.send_bytes)
                        for p in ir.phases
                        if p.barrier
                    ],
                    expected,
                )
                self.assertEqual(ir.summary["send_bytes"], 192)
                self.assertEqual(ir.summary["compute"]["CUDA.fp32"], 2 * 24)

    def test_unreduced_partial_cannot_escape_the_model(self):
        model = trace(self.source.replace(" -> f ->", " ->"), self.inputs)
        with self.assertRaisesRegex(ValueError, "exported Partial"):
            partition(model, Mesh(tp=2))

    def test_parallel_batch_matches_independent_compiles_after_rejection(self):
        meshes = [Mesh(tp=4, sp=True), Mesh(), Mesh(tp=2), Mesh(tp=4, sp=True)]
        with self.assertRaisesRegex(ValueError, r"mesh\[1\]"):
            partition_batch(self.model, [meshes[0], Mesh(tp=3), meshes[2]])
        results = partition_batch(self.model, meshes)
        self.assertEqual(len(results), len(meshes))
        for mesh, result in zip(meshes, results):
            self.assertEqual(
                result.portable(), partition(self.model, mesh, cache=False).portable()
            )
            self.assertEqual(
                result.stats["infer"]["calls"] + result.stats["backward"]["calls"], 0
            )


class ExpertParallelBehavior(unittest.TestCase):
    def test_gather_token_shards_before_splitting_expert_features(self):
        flow = """comm grad:AllReduce on tp
        comm grad:AllReduce on ep
        comm grad:AllReduce on replica for Wgrad
        flow MoE [x] -> [y] {
            [x] -> Router<experts:4,top:2> -> [weights,ids]
            [x,weights,ids] -> Dispatch<experts:4> -> [t,p,route]
            [t] -> CopyETP -> [et]
            [et,route] -> GroupedLinear<experts:4,out:12> -> [v]
            [v,route] -> GroupedLinear<experts:4,out:8,tp:row> -> ExpertReduce -> [u]
            [u,p] -> Mul -> [z]
            [z,route] -> Combine<top:2> -> [y]
        }"""
        inputs = {"x": {"shape": [2, 8, 8], "sequence_parallel": True}}
        model = trace(flow, inputs, goals=GradientTargets(inputs=["x"]))
        # 2 batches x 8 tokens x top-2, balanced over 2 EP x 4 TP lanes.
        # Each lane routes 4 rows of 16 B tokens, 4 B score and 8 B indices.
        for etp in (1, 2, 4):
            with self.subTest(etp=etp):
                ir = partition(model, Mesh(tp=4, sp=True, ep=2, etp=etp))
                projection = ir.nodes[3].ports
                self.assertEqual(
                    tuple(ir.values[projection["X"]].local), (1, 4 * etp, 8)
                )
                self.assertEqual(
                    tuple(ir.values[projection["W"]].local), (2, 8, 12 // etp)
                )
                for node in ("n3", "n4"):
                    for phase in ("Forward", "Dgrad", "Wgrad"):
                        compute = ir.phases[f"{node}/{phase}"].compute
                        self.assertEqual(
                            compute["TensorCore.bf16xbf16.fp32"], 2 * 4 * 8 * 12
                        )
                exchanges = [p for p in ir.phases if p.communication.kind == "AllToAll"]
                self.assertEqual([p.send_bytes for p in exchanges], [56, 32, 32, 40])
                gathers = [p for p in ir.phases if p.communication.kind == "AllGather"]
                expected = [112 * (etp - 1), 64 * (etp - 1)] if etp > 1 else []
                self.assertEqual([p.send_bytes for p in gathers], expected)
                if etp == 2:
                    for weight in ("p1", "p2"):
                        sync = ir.phases[f"{weight}/Sync.expert_replica"]
                        self.assertEqual(sync.send_bytes, 2 * 8 * 6 * 4)
