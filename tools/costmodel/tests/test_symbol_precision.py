"""Synthetic, post-sharding precision checks through the native offline API and CLI."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from costmodel.common.contracts import Failure, dumps, loads
from costmodel.model.architectures.flash import Attention, H, source_map
from costmodel.model.builder import GradBuilder, GraphBuilder
from costmodel.model.graph import Module, ParameterRef, TensorSpec
from costmodel.model.operators import OpRegistry, default_registry
from costmodel.model.operators.linear import LinearOp
from costmodel.prediction import CostModel, predict
from costmodel.planning.symbol_precision import LocalPolicy
from tests.test_offline import SyntheticCase
from tests.test_traffic import f5, two_devices


FP4 = {"format": "fp4", "group": 2, "scale_bytes": 1, "alignment": 8}


def example(selector="projection.0.Linear", **directions):
    raw = f5()
    policy = {"operators": {selector: directions}}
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


class NativePrecisionTests(SyntheticCase):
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
            result = predict(example(**rule), allow_static=True)
            self.assertEqual((result.status, result.reason), ("INVALID_INPUT", "unknown_precision_port"))
        compile_plan(example("*", forward=dict(inputs={"w": "fp8"})))

    def test_split_fp32_matrix_service(self):
        plan = compile_plan(example(forward=dict(compute="bf16x9", output="fp32"),
                                    dx=dict(compute="tf32"), dw=dict(compute="bf16x3")))
        linear, = find(plan, "Linear")
        product = linear.stages[-1]
        self.assertFields(product["key"], precision="BF16", accumulate="FP32", products=9)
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
        self.assertFields(audit, conversion_bytes=22 + 18 + 18 + 22, conversion_instructions=24 + 6 + 6 + 12)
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
        self.assertFields(op.attrs["precision"], conversion_instructions=48, conversion_bytes=0)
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
        self.assertFields(dx.stages[-1]["key"], precision="TF32", inputs=("FP32", "FP32"))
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

    def test_operator_capabilities_are_frozen_and_versioned(self):
        model = CostModel()
        raw = f5()
        bundle = model.extract(raw["task"].pop("model"), loss="sum")
        prepared = model.prepare(dict(raw["task"], model=bundle), raw["hardware"], raw["catalogs"])
        with self.assertRaises(TypeError):
            LinearOp.traits["partition"]["axis"] = "k"
        with patch.object(LinearOp, "traits", {}):
            self.assertEqual(model.predict(bundle, {}, raw, dict(allow_static=True)).reason, "version")
            self.assertEqual(model.compile(prepared, {}).reason, "version")

    def test_projection_alias_preserves_local_costs_and_dependencies(self):
        class Alternate(Module):
            def build(self, builder, inputs):
                dtype = builder.metadata["dtype"]
                x = builder.source("X", TensorSpec((inputs["update"].tokens, 3), dtype, True))
                with builder.module("projection.0"):
                    ref = builder.store.declare(ParameterRef("W", (5, 3), dtype))
                    w = builder.store.read(ref, builder.metadata["version"])
                    return builder.apply(self.path, {"x": x, "w": w}, {"transpose_w": True})

        registry = default_registry()
        model = CostModel(OpRegistry({**registry.definitions, "Alternate": registry.resolve("Linear"),
                                      "Fresh": LinearOp()}))
        raw = f5()
        raw["task"].pop("model")
        fresh = model.extract(Alternate("Fresh"), loss="sum")
        self.assertEqual(model.predict(fresh, {}, raw, {"allow_static": True}).evaluation.step_ns, 7)
        layouts = raw["catalogs"]["layouts"]
        original = next(rule for rule in layouts if rule["op"] == "Linear")
        layouts.append(dict(original, op="Fresh", id="specific"))
        self.assertEqual(model.predict(fresh, {}, raw, {"allow_static": True}).evaluation.step_ns, 7)
        wrong = dict(layouts={"Fresh": (original["id"], 1)})
        self.assertEqual(model.predict(fresh, wrong, raw, {"allow_static": True}).reason, "incompatible")
        ambiguous = model.extract(Alternate("Alternate"), loss="sum")
        self.assertEqual(model.predict(ambiguous, {}, raw, {"allow_static": True}).reason, "conflict")
        layouts.pop()
        two_devices(raw)
        for kernel in raw["catalogs"]["kernels"]:
            if kernel["op"] == "LinearDW":
                kernel["row_block"] = 1
        for entry in list(layouts):
            if entry["op"].startswith("Linear"):
                for kind in ("column", "row"):
                    layouts.append(dict(entry, kind=kind, tail="uneven", id=entry["id"] + kind))

        def compile_as(name, rule):
            policy = dict(forward=dict(compute="bf16x9"), dx=dict(compute="tf32"), dw=dict(compute="bf16x3"))
            bundle = model.extract(Alternate(name), loss="sum")
            task = dict(raw["task"], model=bundle, precision_policy={"operators": {"projection.0." + name: policy}})
            prepared = model.prepare(task, raw["hardware"], raw["catalogs"])
            plan = model.compile(prepared, dict(T=2, domains=[[0, 1]], layouts={name: (rule["id"], 1)}))
            self.assertNotIsInstance(plan, Failure)
            self.assertEqual(len(find(plan, name)), 2)
            self.assertEqual(sum(t.cost.executedWork.flops for t in find(plan, "LinearDW")),
                             360 if rule.get("kind", "replicated") == "replicated" else 180)
            return dumps(plan.ranks).replace(name, "Linear")

        for rule in layouts:
            if rule["op"] == "Linear":
                with self.subTest(layout=rule["id"]):
                    canonical = compile_as("Linear", rule)
                    for alias in ("Fresh", "Alternate"):
                        self.assertEqual(canonical, compile_as(alias, rule))

    def test_column_shards_and_endpoint_services(self):
        codec = dict(format="fp8", group=2, scale_bytes=1)
        raw = example(forward=dict(inputs={"w": "fp8"}, compute="bf16", communication=codec),
                      dx={"communication": "fp16"})
        two_devices(raw)
        for entry in raw["catalogs"]["layouts"]:
            if entry["op"].startswith("Linear"):
                entry.update(kind="column", tail="uneven")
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
        row = self.assertUncovered(self.cli("--input", self.input_file(raw)))
        self.assertEqual(row["precision_audit"][0]["conversion_bytes"], 80)
        # Each of five independent launch services has a synthetic 20 ns cost.
        linear, = find(compile_plan(raw), "Linear")
        points = raw["catalogs"]["performance"]["points"]
        for i, service in enumerate(linear.stages):
            dtype = service["key"]["precision"]
            point = dict(points[0], key=service["key"], id=f"isolated-{i}", groups=[[20]*30]*3,
                         totals={dtype: service["essential"][0][dtype]})
            points.append(point)
        analysis = predict(raw, allow_static=True)
        evaluation = analysis.evaluation
        self.assertEqual(evaluation.step_ns, 5*20 + 6)
        self.assertEqual(len(evaluation.records[0].select("service")), 11*6)
        replay = CostModel().replay(analysis.prepared, analysis.plan.base, analysis.plan.schedule)
        self.assertEqual(replay.summary, evaluation.summary)

    def test_unknown_selector(self):
        raw = example(forward=dict(compute="fp8"))
        raw["task"]["model"]["precision_policy"]["operators"]["projection.typo"] = {}
        result = predict(raw, allow_static=True)
        self.assertEqual((result.status, result.reason), ("INVALID_INPUT", "unknown_selector"))
