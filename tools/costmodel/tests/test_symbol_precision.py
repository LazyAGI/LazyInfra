"""Synthetic, post-sharding precision checks through the native offline API and CLI."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from costmodel.common.contracts import Failure, dumps, loads
from costmodel.model.architectures.flash import Attention, H, source_map
from costmodel.model.builder import GradBuilder, GraphBuilder
from costmodel.model.graph import TensorSpec
from costmodel.offline import CostModel, analyze
from costmodel.planning.symbol_precision import LocalPolicy


ROOT = Path(__file__).resolve().parents[1]
FP4 = {"format": "fp4", "group": 2, "scale_bytes": 1, "alignment": 8}


def example(**directions):
    raw = json.loads((ROOT / "examples/f5.json").read_text(encoding="utf-8"))
    policy = {"operators": {"projection.0.Linear": directions}}
    raw["task"]["model"] = {"kind": "F5", "precision_policy": policy}
    return raw


def compile_plan(raw, **training):
    model = CostModel()
    prep = model.prepare(raw["task"], raw["hardware"], raw["catalogs"])
    plan = model.compile(prep, training)
    if isinstance(plan, Failure):
        raise AssertionError(plan)
    return plan


def find(plan, operation):
    return [plan.instructions[k] for k in plan.order if k.operation == operation]


class NativePrecisionTests(unittest.TestCase):
    def test_standalone_qdq_reuses_symbolic_operand_ledger(self):
        rule = dict(inputs=dict(x=dict(FP4, materialize_qdq=True, transpose_copy=True)))
        plan = compile_plan(example(forward=rule))
        op, = find(plan, "Linear")
        self.assertEqual([s["key"]["kernel"] for s in op.stages], ["QDQ", "TransposeCopy", "Linear"])
        self.assertEqual(op.stages[0]["key"]["quantization"]["group"], 2)
        self.assertEqual(op.cost.requested, 62 + 2*6*4)
        self.assertEqual(op.attrs["precision"]["workspace_bytes"], 2*6*2)
        self.assertEqual(loads(dumps(plan)), plan)

    def test_alignment_reserves_space_without_writing_slack(self):
        for inputs, internal in (({}, 0), ({"x": "fp8"}, 52)):
            output = dict(format="bf16", alignment=128)
            plan = compile_plan(example(forward=dict(inputs=inputs, output=output)))
            op, = find(plan, "Linear")
            loss, = find(plan, "Loss")
            self.assertEqual(next(iter(op.cost.outputs.values())).size, 128)
            self.assertEqual(op.attrs["precision"]["internal_bytes"], internal)
            self.assertEqual(op.cost.requested, 62 + internal)
            self.assertEqual(sum(s["essential"][0]["HBM"] for s in op.stages), op.cost.requested)
            self.assertEqual(loss.cost.requested, 20 + 8 + 8 + 4)

    def test_flash_role_selects_only_the_intended_projection_and_its_vjp(self):
        path = "layer.0.attention"
        rules = {path + ".Linear": dict(forward=dict(compute="bf16")),
                 path + ".q1": dict(forward=dict(compute="fp8"), dx=dict(compute="tf32"),
                                    dw=dict(compute="fp32"))}
        b = GraphBuilder()
        b.metadata.update(dtype="BF16", version=0, sources=tuple(source_map()),
                          attention={0: dict(window=3, selected=0, groups=0)},
                          precision_policy=dict(operators=rules))
        x = b.source("x", TensorSpec((2, H)))
        mask = b.source("mask", TensorSpec((2,), "bool", False))
        y = Attention(path).build(b, dict(x=x, mask=mask, layer=0, shared={}))["y"]
        GradBuilder().build(b, y)
        policy = LocalPolicy(SimpleNamespace(sharded=SimpleNamespace(graph=b.freeze()),
                                             calls=[], transfers=[]))
        calls = [policy.resolve(n, "original") for n in b.calls if n.op.startswith("Linear")]
        self.assertEqual({phase: rule["compute"] for name, phase, rule in calls if name == path + ".q1"},
                         dict(forward="fp8", dx="tf32", dw="fp32"))
        self.assertEqual([rule["compute"] for name, phase, rule in calls
                          if phase == "forward" and name != path + ".q1"], ["bf16"] * 3)

    def test_invalid_input_names_are_checked_by_direction(self):
        for rule in (dict(forward=dict(inputs={"typo": "fp8"})), dict(dx=dict(inputs={"x": "fp8"}))):
            result = analyze(example(**rule))
            self.assertEqual((result.status, result.reason), ("INVALID_INPUT", "unknown_precision_port"))
        raw = example()
        raw["task"]["model"]["precision_policy"]["operators"] = {"*": dict(forward=dict(inputs={"w": "fp8"}))}
        compile_plan(raw)

    def test_split_fp32_matrix_service(self):
        plan = compile_plan(example(forward=dict(compute="bf16x9", output="fp32"),
                                    dx=dict(compute="tf32"), dw=dict(compute="bf16x3")))
        linear, = find(plan, "Linear")
        product = linear.stages[-1]
        self.assertEqual(product["key"]["precision"], "BF16")
        self.assertEqual(product["key"]["accumulate"], "FP32")
        self.assertEqual(product["key"]["products"], 9)
        self.assertEqual(product["essential"][0], {"BF16": 540, "HBM": 166})
        self.assertEqual([s["key"]["kernel"] for s in linear.stages[:-1]],
                         ["Cast", "SplitBF16", "Cast", "SplitBF16"])
        dx, = find(plan, "LinearDX")
        dw, = find(plan, "LinearDW")
        self.assertEqual(dx.stages[-1]["key"]["precision"], "TF32")
        self.assertEqual(dw.stages[-1]["essential"][0]["BF16"], 180)

    def test_qdq_fusion_and_memory(self):
        raw = example(forward=dict(inputs={"x": FP4}, compute="bf16"))
        plan = compile_plan(raw)
        linear, = find(plan, "Linear")
        audit = linear.attrs["precision"]
        self.assertEqual([s["key"]["kernel"] for s in linear.stages],
                         ["Quantize", "Pack", "Unpack", "Dequantize", "Linear"])
        # Six BF16 elements, four scales, four payload bytes after packing.
        self.assertEqual(audit["conversion_bytes"], 22 + 18 + 18 + 22)
        self.assertEqual(audit["conversion_instructions"], 24 + 6 + 6 + 12)
        self.assertEqual(audit["conversions"][1]["scale_bytes"], 4)
        self.assertEqual(linear.cost.requested, 80 + 12 + 30 + 20)
        self.assertEqual(linear.cost.executedWork.counts["extract"], 6)
        self.assertEqual(linear.stages[0]["essential"][0], {"FP32": 24, "HBM": 22})
        workspace, = [o for o in plan.storage.objects.values() if o.category == "precision_workspace"]
        self.assertEqual((workspace.size, workspace.acquire, workspace.release),
                         (22, linear.id, (linear.id,)))
        self.assertEqual(loads(dumps(plan)), plan)
        fused = compile_plan(example(forward=dict(inputs={"x": FP4}, fuse=True)))
        op, = find(fused, "Linear")
        self.assertEqual(len(op.stages), 1)
        self.assertEqual(op.attrs["precision"]["conversion_instructions"], 48)
        self.assertEqual(op.attrs["precision"]["conversion_bytes"], 0)
        self.assertEqual(op.cost.requested, 62)
        self.assertTrue(op.stages[0]["key"]["fusion"])
        self.assertFalse(any(obj.category == "precision_workspace" for obj in fused.storage.objects.values()))

    def test_physical_output_and_independent_directions(self):
        raw = example(forward=dict(output=dict(format="e4m3", group=2, scale_bytes=1)),
                      dx=dict(compute="tf32"), dw=dict(accumulate="fp16"))
        plan = compile_plan(raw)
        fwd, = find(plan, "Linear")
        loss, = find(plan, "Loss")
        dx, = find(plan, "LinearDX")
        dw, = find(plan, "LinearDW")
        out, = fwd.cost.outputs.values()
        self.assertEqual((out.dtype, out.size), ("FP8", 16))
        self.assertEqual(loss.stages[0]["key"]["kernel"], "Dequantize")
        self.assertEqual(loss.stages[0]["key"]["src_encoding"]["group"], 2)
        self.assertEqual(dx.attrs["precision"]["phase"], "dx")
        self.assertEqual(dx.stages[-1]["key"]["precision"], "TF32")
        self.assertEqual(dx.stages[-1]["key"]["inputs"], ("FP32", "FP32"))
        self.assertEqual(dw.attrs["precision"]["phase"], "dw")
        self.assertEqual(dw.stages[0]["key"]["accumulate"], "FP16")
        self.assertEqual(dw.stages[0]["essential"][0]["BF16+FP16"], 60)

    def test_activation_and_weight_cache_lifetimes(self):
        rule = dict(compute="fp8", reuse_inputs=True, cache_weights=True)
        raw = example(forward=rule, dx=rule, dw=rule)
        task = raw["task"]
        task["global_batch"] = 2
        updates = task["load"]["sequences"][0]["updates"]
        packs = updates[0]["packs"]
        packs.append(dict(packs[0], sample="other"))
        updates.append(deepcopy(updates[0]))
        for attempt in (0, 1):
            plan = compile_plan(raw, M=2, attempt=attempt)
            first, second = find(plan, "Linear")
            self.assertFalse(first.attrs["precision"]["inputs"]["w"]["reused"])
            self.assertTrue(second.attrs["precision"]["inputs"]["w"]["reused"])
            self.assertFalse(second.attrs["precision"]["inputs"]["x"]["reused"])
            self.assertIn(first.id, second.predecessors)
            self.assertEqual(first.attrs["precision"]["weight_cache_bytes"], 35)
            for op in find(plan, "LinearDW"):
                self.assertTrue(op.attrs["precision"]["inputs"]["x"]["reused"])
                self.assertEqual(op.attrs["precision"]["bytes"] +
                                 op.attrs["precision"]["conversion_bytes"], op.cost.requested)
            weight, = [obj for obj in plan.storage.objects.values()
                       if obj.category == "precision_weight_cache"]
            self.assertEqual(weight.size, 35)
            self.assertEqual(set(weight.release), {first.id, second.id, *(o.id for o in find(plan, "LinearDX"))})
            self.assertEqual(next(iter(first.reads.values())).shard.version.parameter_version, attempt)

    def test_instance_override_and_replay(self):
        raw = example(forward={"compute": "bf16"}, recompute={"output": "fp16"})
        overrides = {"forward": {"compute": "fp8"}, "recompute": {"compute": "fp32"}}
        raw["task"]["model"].update(kind="projection", layers=[
            {"width": 3, "precision": overrides}, {"width": 3}])
        plan = compile_plan(raw, policy={"mode": "group", "size": 2})
        ops = find(plan, "Linear")
        original, = [o for o in ops if o.id.layer == 0 and o.id.purpose == "original"]
        replay, = [o for o in ops if o.id.purpose == "replay"]
        self.assertEqual(original.attrs["precision"]["compute"], "fp8")
        audit = replay.attrs["precision"]
        self.assertEqual((audit["phase"], audit["compute"], audit["output"]),
                         ("recompute", "fp32", "fp16"))
        reader, = [o for o in find(plan, "LinearDW") if o.id.layer == 1]
        self.assertEqual(reader.attrs["precision"]["inputs"]["x"]["source"], "fp16")
        self.assertEqual(reader.stages[0]["key"]["kernel"], "Cast")

    def test_column_shards_and_endpoint_services(self):
        codec = dict(format="fp8", group=2, scale_bytes=1)
        raw = example(forward=dict(inputs={"w": "fp8"}, compute="bf16", communication=codec),
                      dx={"communication": "fp16"})
        devices = raw["hardware"]["devices"]
        devices.append(dict(devices[0], id="g1", bus=2))
        raw["hardware"]["links"] = [dict(src="g0", dst="g1", kind="link", width=1, bandwidth=32,
                                         latency=3, duplex="full", port="a", peer="b")]
        for entry in raw["catalogs"]["layouts"]:
            if entry["op"].startswith("Linear"):
                entry.update(kind="column", tail="uneven")
        for kernel in raw["catalogs"]["kernels"]:
            del kernel["match"]
        raw["catalogs"]["exchanges"] = [dict(id="ring", version=1)]
        plan = compile_plan(raw, T=2, domains=[[0, 1]])
        self.assertEqual([op.attrs["precision"]["inputs"]["w"]["shape"] for op in find(plan, "Linear")],
                         [(3, 3), (2, 3)])
        gather, = [x for x in plan.exchanges.calls if x.request.kind == "AllGather"]
        self.assertEqual(gather.request.parts, (10, 6))
        self.assertEqual([msg.wire for msg in gather.messages], [10, 6])
        send, = [s for s in find(plan, "Send") if s.attrs["message"] == gather.messages[0].key]
        self.assertEqual(send.stages[0]["key"]["precision"], "FP8")
        submit, = [op for op in find(plan, "Submit") if op.id.rank == 0 and op.attrs["protocol"] == "AllGather"]
        self.assertEqual(submit.stages[0]["key"]["kernel"], "Quantize")
        self.assertIn(submit.id, send.predecessors)
        for endpoint in find(plan, "AllGather"):
            self.assertEqual([s["key"]["kernel"] for s in endpoint.stages], ["Dequantize"] * 2)
        for loss in find(plan, "Loss"):
            self.assertIn("AllGather", [k.operation for k in loss.predecessors])

    def test_cli_missing_and_independent_synthetic_services(self):
        raw = example(forward=dict(inputs={"x": FP4}, compute="bf16"))
        with TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / "input.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            command = [sys.executable, "-B", "-m", "costmodel.offline", "--input", str(path)]
            response = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
            result = json.loads(response.stdout)
        row, = result["evaluations"].values()
        self.assertEqual(row["status"], "PENDING")
        self.assertIsNone(row["step_ns"])
        self.assertIn("uncovered", [reason["reason"] for reason in row["reasons"]])
        self.assertEqual(row["precision_audit"][0]["conversion_bytes"], 80)
        # Each of five independent launch services has a synthetic 20 ns cost.
        linear, = find(compile_plan(raw), "Linear")
        points = raw["catalogs"]["performance"]["points"]
        for i, service in enumerate(linear.stages):
            dtype = service["key"]["precision"]
            point = dict(points[0], key=service["key"], id=f"isolated-{i}", groups=[[20]*30]*3,
                         totals={dtype: service["essential"][0][dtype]})
            points.append(point)
        analysis = analyze(raw)
        evaluation, = analysis.search.evaluations.values()
        self.assertEqual(evaluation.step_ns, 5*20 + 6)
        self.assertEqual(len(evaluation.records[0].select("service")), 11*6)
        self.assertEqual(set(analysis.replays.values()), {evaluation.summary})

    def test_unknown_selector(self):
        raw = example(forward=dict(compute="fp8"))
        raw["task"]["model"]["precision_policy"]["operators"]["projection.typo"] = {}
        result = analyze(raw)
        self.assertEqual((result.status, result.reason), ("INVALID_INPUT", "unknown_selector"))
