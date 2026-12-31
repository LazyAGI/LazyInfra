import unittest
from collections import Counter
from pathlib import Path

from costmodel.common.io import read
from costmodel.compiler import partition
from costmodel.ir import GradientTargets, Mesh, trace

MODELS = Path(__file__).resolve().parents[2] / "models"


class NetworkIntegration(unittest.TestCase):
    def check_model(self, name, mesh, required_ops):
        config = read(MODELS / f"{name}.json")
        model = trace(
            (MODELS / f"{name}.flow").read_text(encoding="utf-8"),
            config["inputs"],
            symbols=config["symbols"],
            arguments=config.get("arguments"),
            goals=GradientTargets.from_training(config["training"]),
        )
        self.assertEqual(
            model.seeds, [model.outputs[key] for key in config["training"]["targets"]]
        )
        kinds = Counter(node.op for node in model.nodes)
        self.assertTrue(required_ops <= kinds.keys(), required_ops - kinds.keys())
        ir = partition(model, mesh)
        self.assertEqual(ir, partition(model, mesh, cache=False))
        self.assertGreater(ir.stats["workload"]["hits"], 0)

        # Reconstruct the hard edges from each reader and view, independent of the dependency table.
        traffic = Counter()
        for index, phase in enumerate(ir.phases):
            sources = {access.ref for access in phase.reads}
            for dest, src in phase.aliases:
                sources.add(src)
                self.assertEqual(
                    ir.values[dest].storage, ir.values[src].storage, phase.id
                )
            self.assertCountEqual(sources, phase.dependencies, phase.id)
            for ref in sources:
                value = ir.values[ref]
                if value.origin == "phase":
                    self.assertLess(value.producer, index, phase.id)
                else:
                    self.assertIn(
                        value.origin, ("input", "parameter", "seed"), phase.id
                    )
            for access in phase.writes:
                self.assertEqual(ir.values[access.ref].producer, index, phase.id)
            self.assertEqual(
                phase.read_bytes, sum(a.bytes for a in phase.reads), phase.id
            )
            self.assertEqual(
                phase.write_bytes, sum(a.bytes for a in phase.writes), phase.id
            )
            if phase.send_bytes:
                traffic[phase.communication.group] += phase.send_bytes
        self.assertEqual(dict(traffic), ir.summary["send_bytes_by_group"])
        self.assertEqual(sum(traffic.values()), ir.summary["send_bytes"])
        if mesh.ep > 1:
            # Each dispatch and combine exchanges data in both directions.
            self.assertEqual(
                ir.summary["collectives"]["AllToAll"],
                2 * (kinds["Dispatch"] + kinds["Combine"]),
            )
            self.assertGreater(traffic["ep"], 0)
            self.assertGreater(traffic["etp"], 0)
        else:
            self.assertGreater(traffic["fsdp"], 0)

    def test_deepseek_sparse_image_and_expert_paths(self):
        mesh = Mesh(tp=4, sp=True, dp=2, ep=2, etp=2, zero=3)
        self.check_model(
            "deepseek", mesh, {"ImageRouter", "SparseAttention", "GroupedLinear"}
        )

    def test_qwen_recurrent_and_expert_paths(self):
        mesh = Mesh(tp=4, sp=True, dp=2, ep=2, etp=2, zero=3)
        self.check_model(
            "qwen", mesh, {"GatedDeltaRule", "IndexedAttention", "GroupedLinear"}
        )

    def test_sensenova_packed_multimodal_paths(self):
        self.check_model(
            "sensenova",
            Mesh(tp=2, sp=True, fsdp=2),
            {"PackedAttention", "PatchConv", "Velocity"},
        )
