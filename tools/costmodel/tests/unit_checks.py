"""Small checks use the same text entry, model binding and lowering as the full networks."""

import ast
from copy import deepcopy
from math import prod
from pathlib import Path

from costmodel.common.io import read
from costmodel.compiler import distribute
from costmodel.compiler.analysis import check_recovery
from costmodel.ir import GradientTargets, trace
from costmodel.ir.contracts import Mesh
from costmodel.ir.model import build
from costmodel.ir.ops import OPS
from costmodel.ir.parse import parse
from tests.audit import audit, audit_model, check, eq
from tests.checks_front import grammar_cases

ROOT = Path(__file__).resolve().parents[1]
MIB = 1 << 20
KIB = 1 << 10
DECL = """comm grad:AllReduce on tp
comm grad:AllReduce on dp
comm grad:ReduceScatter on dp for Wgrad
comm weight:AllGather on dp for Forward,Recompute,Backward
comm weight:AllGather on fsdp for Forward,Recompute,Backward
comm grad:ReduceScatter on fsdp for Wgrad
comm grad:AllReduce on fsdp for Wgrad
comm weight:AllGather on gtp_remat for Forward,Recompute,Backward
comm grad:ReduceScatter on gtp_remat for Wgrad
comm grad:AllReduce on gtp_remat for Wgrad
comm grad:AllReduce on replica for Wgrad
"""


def reject(label, func, part="", error=ValueError):
    try:
        func()
    except error as e:
        if part and part not in str(e):
            raise AssertionError(f"{label} failed for the wrong reason {e}") from e
        return
    raise AssertionError("accepted " + label)


def static_checks():
    ir = ROOT / "costmodel/ir"
    compiler = ROOT / "costmodel/compiler"
    for name in ("ops", "transfer"):
        tree = ast.parse((ir / (name + ".py")).read_text())
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                check(call.func.id not in OPS, ("Op instantiates Op", call.lineno))
    for path in (*ir.glob("*.py"), *compiler.glob("*.py")):
        source = path.read_text()
        for word in (
            "PooledKV",
            "SeedIndex",
            "RefreshIndex",
            "AppendCache",
            "CacheIndexer",
            "DeepSeek",
            "Qwen",
            "SenseNova",
            "ExpertBank",
        ):
            check(word not in source, ("model-specific selection", path.name, word))
    check(not ({"ExpertBank", "MainWindowKV", "Binding"} & OPS.keys()), "opaque model composition")


def tiny(body, shape=(2, 3, 4), mesh=None, train=None, decl=DECL, sp=False):
    program = decl + "flow Test [x] -> [y] { [x] -> " + body + " -> [y] }"
    m = build(program, {"x": {"shape": shape, "sequence_parallel": sp}})
    audit_model(m)
    d = distribute(m, mesh or Mesh(), {"inputs": ["x"]} if train is None else train)
    audit(m, d)
    return d


def joint_graph():
    source = "flow Layer [h] -> [y] { [h] -> g -> Linear<out:8192,tp:column> -> [y] }"
    inputs = {"h": {"shape": [1, 4096, 4096], "sequence_parallel": True}}
    graph = trace(source, inputs, goals=GradientTargets(inputs=("h",)))
    phases = graph.backward["n1"]["phases"]
    eq(phases["Dgrad"]["forward_reads"], ("p0",), "Dgrad needs W")
    eq(phases["Wgrad"]["forward_reads"], ("v1",), "Wgrad needs X")
    eq(phases["Wgrad"]["reads"], ("X", "dY"), "independent Wgrad")
    reject("mutating Model IR", lambda: graph.forward["nodes"].clear(), error=AttributeError)
    reject("changed goals", lambda: distribute(graph, Mesh(), {"freeze": ["p0"]}), "targets")
    single = distribute(graph, Mesh())
    split = distribute(graph, Mesh(tp=2, sp=True))
    eq(single["phases"]["n0/Forward"]["communication"]["kind"], "NoOp", "identity")
    eq(split["nodes"]["n1"]["op"], "Linear", "TP preserves Linear")
    eq(split["phases"]["n1/Wgrad"]["write_bytes"], 64 * MIB, "FP32 dW")
    for direction, kind in (("Forward", "AllGather"), ("Backward", "ReduceScatter")):
        comm = split["phases"]["n0/" + direction]["communication"]
        eq((comm["kind"], comm["send_bytes"]), (kind, 16 * MIB), direction)
    for phase in ("Forward", "Dgrad", "Wgrad"):
        work = split["phases"]["n1/" + phase]["compute"]
        eq(sum(work.values()), 2 * 4096**3, phase)
    eq(distribute(graph.portable(), Mesh()), single, "rebind serialized goals")


def linear():
    for dx, dw in ((False, False), (True, False), (False, True), (True, True)):
        d = tiny("Linear<out:5>", train={"inputs": ["x"] if dx else [], "freeze": [] if dw else ["p0"]})
        phases = d["phases"]
        eq(
            set(phases),
            {"n0/Forward"} | ({"n0/Dgrad"} if dx else set()) | ({"n0/Wgrad"} if dw else set()),
            "gradient guards",
        )
        eq(d["summary"]["read_bytes"], 88 + 100 * dx + 108 * dw, "Linear reads")
        eq(d["summary"]["write_bytes"], 60 + 48 * dx + 80 * dw, "Linear writes")
        eq(sum(d["summary"]["compute"].values()), 240 * (1 + dx + dw), "Linear work")
        eq("@x" in d["backward_reads"], dw, "Wgrad retains X")
    d = tiny("CopyTP -> Linear<out:32768,tp:column>", (2, 4096, 8192), Mesh(tp=4))
    eq(d["values"]["p0"]["local"], (8192, 8192), "column shard")
    for k, write in (("Forward", 128), ("Dgrad", 128), ("Wgrad", 256)):
        p = d["phases"]["n1/" + k]
        eq(
            (sum(p["compute"].values()), p["read_bytes"], p["write_bytes"]),
            (2**40, 256 * MIB, write * MIB),
            k,
        )
    d = tiny("Linear<out:4096>", (4096, 4096))
    p = d["phases"]
    dy = [a for k in ("n0/Dgrad", "n0/Wgrad") for a in p[k]["reads"] if a["port"] == "dY"]
    eq((len({a["ref"] for a in dy}), sum(a["bytes"] for a in dy)), (1, 64 * MIB), "one dY, two reads")
    shape = (8, 16, 32)
    for mesh, resident, compute in [
        (Mesh(), 2048, 2048),
        (Mesh(dp=4), 2048, 2048),
        (Mesh(tp=4), 512, 512),
        (Mesh(fsdp=4), 512, 2048),
        (Mesh(tp=2, fsdp=4), 256, 1024),
    ]:
        d = tiny("CopyTP -> Linear<out:64,tp:column>", shape, mesh)
        eq(d["values"]["p0"]["bytes"], 2 * resident, "weight partition")
        w = d["parameters"]["p0"]["compute"]
        eq(prod(d["values"][w]["local"]), compute, "compute weight")
    d = tiny("UpProj<out:64> -> DownProj<out:32> -> f", shape, Mesh(tp=4), {"inputs": []})
    eq(d["values"]["p1"]["local"], (16, 32), "row shard")
    eq(d["phases"]["n1/Forward"]["compute"], {"TensorCore.bf16xbf16.fp32": 131072}, "row cost")
    for level in (0, 1, 2, 3):
        d = tiny("Linear<out:64>", shape, Mesh(dp=4, zero=level))
        eq(d["values"]["p0"]["bytes"], 1024 if level == 3 else 4096, "ZeRO weights")
        eq(d["values"][d["gradients"]["p0"]]["bytes"], 2048 if level >= 2 else 8192, "ZeRO gradient")
        eq(d["parameters"]["p0"]["optimizer_partition_elements"], 512 if level else 2048, "ZeRO state")
    return {
        "guards": 4,
        "zero_levels": 4,
        "weight_layouts": 6,
        "linear_tp4_flops": 2**40,
        "dY_reads": 64 * MIB,
    }


def activations():
    d = tiny("RMSNorm -> Linear<out:5> -> Softmax")
    f = d["phases"]
    for pid, compute, r, w in [
        ("n0/Forward", {"CUDA.fp32": 102, "Special.Rsqrt.fp32": 6}, 56, 72),
        ("n0/Backward", {"CUDA.fp32": 212}, 128, 64),
        ("n2/Forward", {"CUDA.fp32": 84, "Special.Exp.fp32": 30, "Special.Compare.fp32": 24}, 60, 60),
        ("n2/Backward", {"CUDA.fp32": 114}, 120, 60),
    ]:
        p = f[pid]
        eq((p["compute"], p["read_bytes"], p["write_bytes"]), (compute, r, w), pid)
    norm = d["nodes"]["n0"]["ports"]
    y = d["outputs"]["y"]
    refs = {"@x", norm["rstd"], norm["Y"], y}
    eq(d["backward_reads"].keys(), refs, "save candidates")
    eq(check_recovery(d, refs, {"@x", y, norm["W"]}, {"n0/Forward"}), ["n0/Forward"], "RMS replay")
    reject(
        "missing replay input",
        lambda: check_recovery(d, refs, {y, norm["W"]}, {"n0/Forward"}),
        "no recovery source",
    )
    reject(
        "stale weight",
        lambda: check_recovery(d, refs, {"@x", y, norm["W"]}, {"n0/Forward"}, versions={norm["W"]: 1}),
        "stale",
    )
    d = tiny("SiLU")
    eq(d["phases"]["n0/Forward"]["compute"], {"CUDA.fp32": 72, "Special.Exp.fp32": 24}, "SiLU fwd")
    eq(d["phases"]["n0/Backward"]["compute"], {"CUDA.fp32": 192, "Special.Exp.fp32": 24}, "SiLU bwd")
    d = tiny("RMSNorm", train={"inputs": []})
    eq([a["port"] for a in d["phases"]["n0/Backward"]["reads"]], ["X", "rstd", "dY"], "norm Wgrad")
    d = tiny("RMSNorm", train={"targets": []})
    eq(len(d["phases"]), 1, "forward only")
    check("rstd" not in d["nodes"]["n0"]["ports"], "unused statistics")
    return {"rmsnorm_softmax_saved": sorted(refs), "silu_elements": 24, "recovery_failures": 2}


def mlp(ir):
    phases = ir["phases"]
    f = [p for p in phases.values() if p["name"] == "Forward"]
    b = [p for p in phases.values() if p["name"] != "Forward"]
    totals = []
    for rows, expected in (
        (f, (296 * MIB + 8 * KIB, 184 * MIB + 4 * KIB, 309237645312)),
        (b, (576 * MIB + 28 * KIB, 392 * MIB + 32 * KIB, 618475290624)),
    ):
        values = (
            sum(p["read_bytes"] for p in rows),
            sum(p["write_bytes"] for p in rows),
            sum(p["compute"].get("TensorCore.bf16xbf16.fp32", 0) for p in rows),
        )
        eq(values, expected, "MLP hand calculation")
        totals.append(values)
    eq(ir["summary"]["send_bytes"], 96 * MIB + 24 * KIB, "MLP send")
    eq(ir["summary"]["saved_candidate_bytes"], 136 * MIB + 4 * KIB, "MLP saved activations")
    x = ir["nodes"]["n1"]["ports"]["Y"]
    eq(ir["nodes"]["n2"]["ports"]["X"], x, "Gate")
    eq(ir["nodes"]["n4"]["ports"]["X"], x, "Up")
    eq(set(ir["backward_reads"][x]), {"n2/Wgrad", "n4/Wgrad"}, "shared x")
    eq(len(ir["values"][x]["uses"]), 4, "four reads of x")
    eq(
        phases["n1/Backward"]["reads"][0]["ref"],
        phases[x + "/GradSum"]["writes"][0]["ref"],
        "sum before RS",
    )
    eq(phases["n7/Forward"]["communication"]["kind"], "ReduceScatter", "row reduction")
    eq(phases["n7/Backward"]["communication"]["kind"], "AllGather", "row reverse")
    return {
        "forward": totals[0],
        "backward": totals[1],
        "shared_x": x,
        "send_bytes": ir["summary"]["send_bytes"],
    }


def negative():
    count = grammar_cases()
    cases = []

    def invalid(label, fn, reason):
        reject(label, fn, reason)
        cases.append(label)

    source = (ROOT / "models/deepseek.flow").read_text()
    for before, after, reason in [
        ("mode:source,seed:true", "mode:source", "old_candidates: expected a bound value"),
        ("mode:reindex", "mode:reuse,seed:true", "require failed"),
        ("mode:window", "mode:reuse", "kv: expected a bound value"),
        ("mode:window", "mode:window,ratio:2", "require failed"),
        ("cache.candidates]", "cache.unknown]", "unknown field"),
        ("reuse { next = cache }", "reuse { other = cache }", "missing branch output"),
        ("reuse { next = cache }", "reuse { next = x }", "branch outputs"),
        ("source,reindex,reuse {", "source,reindex {", "incomplete match"),
        ("source,reindex,reuse {", "source,reindex,reuse,reuse {", "duplicate or invalid"),
        ("flow EncodeKV [latent]", "flow EncodeKV [other]", "unbound"),
        ("flow EncodeKV [latent] -> [kv]", "flow EncodeKV [latent] -> [kv,missing]", "invalid output"),
        ("share:@kv.W", "share:@ghost.W", "invalid parameter owner"),
        ("Block<mode:window>", "Block<mode:window,seed:1>", "template type"),
    ]:
        check(before in source, before)
        invalid(after, lambda old=before, new=after: parse(source.replace(old, new, 1)), reason)
    for body, mesh, reason in [
        ("Linear<out:7,tp:column>", Mesh(tp=2), "partition"),
        ("Linear<out:8,tp:row>", Mesh(tp=2), "row needs"),
        ("Linear<out:8,tp:column>", Mesh(tp=2), "unresolved input gradient"),
        ("UpProj<out:8> -> DownProj<out:4>", Mesh(tp=2), "exported Partial"),
        ("UpProj<out:8> -> DownProj<out:4,bias:true> -> f", Mesh(tp=2), "row bias"),
        ("Linear<out:8,share:a> -> Linear<out:8,share:a>", Mesh(), "shared parameter conflict"),
        (
            "Linear<out:4,share:a> -> Linear<out:4,share:a,weight_dtype:fp8>",
            Mesh(),
            "shared parameter conflict",
        ),
        ("q:Linear<out:4> -> Linear<out:4,share:@q.Bad>", Mesh(), "unknown parameter slot"),
        ("AllReduce", Mesh(tp=2), "expected Partial"),
        ("UpProj<out:8> -> DownProj<out:4> -> SiLU", Mesh(tp=2), "requires reduced input"),
        ("UpProj<out:8> -> DownProj<out:4> -> RoPE", Mesh(tp=2), "requires reduced input"),
        ("Softmax", Mesh(cp=2), "no explicit boundary"),
    ]:
        invalid(body, lambda op=body, config=mesh: tiny(op, mesh=config), reason)
    invalid(
        "missing g", lambda: tiny("UpProj<out:8>", (2, 4, 4), Mesh(tp=2, sp=True), sp=True), "declare g"
    )
    invalid(
        "missing DP sync", lambda: tiny("Linear<out:4>", mesh=Mesh(dp=2), decl=""), "missing explicit"
    )
    invalid(
        "missing FSDP gather",
        lambda: tiny("Linear<out:4>", mesh=Mesh(fsdp=2), decl=""),
        "missing explicit",
    )
    invalid("unbound symbolic dimension", lambda: tiny("SiLU", ("B", 8, 32)), "unresolved dimension")
    qwen = (ROOT / "models/qwen.flow").read_text()
    cfg = read(ROOT / "inputs/qwen.json")

    def broken_qsa():
        m = build(qwen.replace("GatherHeads<head:256> -> ", ""), cfg["inputs"], symbols=cfg["symbols"])
        distribute(m, Mesh(tp=4), cfg["training"])

    invalid("missing complete KV heads", broken_qsa, "partition")
    pp = (ROOT / "examples/parallel.flow").read_text()
    config = read(ROOT / "examples/parallel.json")
    for role in ("weight", "grad"):
        stripped = pp.replace("comm " + role + ":SendRecv on pp", "")
        m = build(stripped, config["inputs"])
        invalid(
            "missing PP " + role,
            lambda graph=m: distribute(graph, Mesh(pp=2), config["training"]),
            "missing explicit",
        )
    for options, reason in [
        ({"tp": 3, "gtp": 8}, "multiple of TP"),
        ({"tp": 2, "gtp": 8, "dp": 6}, "whole restore groups"),
        ({"fsdp": 4, "dp": 2}, "whole restore groups"),
        ({"gtp": 2, "fsdp": 2}, "overlapping"),
        ({"zero": 2, "gtp": 2}, "overlapping"),
        ({"gtp_alignment": -1}, "alignment"),
    ]:
        invalid(str(options), lambda args=options: Mesh(**args), reason)
    invalid(
        "missing RNG state",
        lambda: tiny("Sample -> Embedding<vocab:8,dim:4>", train={"recompute": ["*"]}),
        "RNG state required",
    )
    invalid("GTP axis", lambda: tiny("Linear<out:5>", mesh=Mesh(gtp=2)), "not divisible")
    invalid("unknown layer", lambda: tiny("SiLU", decl="layer Missing "), "unknown layer")
    invalid(
        "invalid phase",
        lambda: tiny("SiLU", decl="comm grad:AllReduce on tp for Recompute "),
        "invalid grad",
    )
    for policy, reason in [
        ({"recompute": ["n9"]}, "unknown recompute selector"),
        ({"unsharded": ["p8"]}, "unknown owner"),
        ({"release_after_recompute": ["p0"], "retain_forward": ["*"]}, "conflicting recovery"),
    ]:
        invalid(str(policy), lambda t=policy: tiny("Linear<out:4>", train=t), reason)
    for period in ("Forward", "Recompute", "Backward"):
        stages = ",".join(k for k in ("Forward", "Recompute", "Backward") if k != period)
        decl = DECL.replace("on gtp_remat for Forward,Recompute,Backward", "on gtp_remat for " + stages)
        selected = ["n0"] if period == "Recompute" else []
        invalid(
            "undeclared " + period,
            lambda text=decl, ids=selected: tiny(
                "Linear<out:4> -> SiLU",
                mesh=Mesh(gtp=2),
                train={"inputs": ["x"], "recompute": ids},
                decl=text,
            ),
            "on gtp_remat for " + period,
        )
    for stmt in ("ReduceScatter on fsdp", "AllReduce on replica"):
        decl = DECL.replace("comm grad:" + stmt + " for Wgrad", "")
        invalid(
            "undeclared " + stmt,
            lambda text=decl: tiny("Linear<out:4>", (4, 2, 4), Mesh(dp=4, fsdp=2), decl=text),
            stmt + " for Wgrad",
        )
    return {"legacy_grammar": count, "new": cases, "total": count + len(cases)}


def mutation_checks():
    source = (ROOT / "examples/mlp.flow").read_text()
    config = read(ROOT / "examples/mlp.json")
    m = build(source, config["inputs"])
    ir = distribute(m, Mesh(tp=4, sp=True), config["training"])
    for path in [
        ("values", "@h", "local"),
        ("phases", "n1/Backward", "send_bytes"),
        ("phases", "n3/Forward", "read_bytes"),
        ("phases", "n2/Wgrad", "compute", "TensorCore.bf16xbf16.fp32"),
        ("phases", "n5/Backward", "dependencies"),
        ("values", "@h", "offset"),
        ("phases", "n4/Dgrad", "writes", 0, "bytes"),
    ]:
        damaged = deepcopy(ir)
        value = damaged
        for k in path[:-1]:
            value = value[k]
        value[path[-1]] = {"local": [1, 4096, 4096], "dependencies": [], "offset": 1}.get(path[-1], 0)
        reject(str(path), lambda case=damaged: audit(m, case), error=AssertionError)
    return 7


def boundaries():
    # Identical inputs can feed either one shared site or two distinct sites.
    branches = """flow Test [x] -> [y] {
        [x] -> g -> [a]
        [x] -> g -> [b]
        [a] -> UpProj<out:16> -> [p]
        [b] -> UpProj<out:16> -> [q]
        [p,q] -> Add -> [y]
    }"""
    mesh = Mesh(tp=2, sp=True)
    transfers = []
    for use_shared in (True, False):
        source = branches.replace("[x] -> g -> [b]", "b = a") if use_shared else branches
        m = build(source, {"x": {"shape": [2, 4, 8], "sequence_parallel": True}})
        ir = distribute(m, mesh, {"inputs": ["x"]})
        audit(m, ir)
        count = 1 if use_shared else 2
        eq(
            ir["summary"]["collectives"],
            {"AllGather": count, "ReduceScatter": count},
            "explicit number of sites",
        )
        transfers.append(ir["summary"]["send_bytes"])
        ref = ir["nodes"]["n0"]["ports"]["Y"]
        eq(check_recovery(ir, [ref], ["@x"], ["n0/Forward"]), ["n0/Forward"], "SP recovery")
        reject(
            "missing gather",
            lambda d=ir, value=ref: check_recovery(d, [value], ["@x"], []),
            "no recovery source",
        )
    eq(transfers, [128, 256], "no implicit deduplication")
    del m["nodes"]["n0"]["communication"]
    reject("implicit redistribution", lambda: distribute(m, mesh, {"inputs": ["x"]}), "no explicit")
    d = tiny("Linear<out:4> -> SiLU -> Softmax -> Linear<out:4>")
    eq(
        check_recovery(d, ["v3"], ["v1"], ["n1/Forward", "n2/Forward"]),
        ["n1/Forward", "n2/Forward"],
        "region boundary",
    )
    reject(
        "missing external activation",
        lambda: check_recovery(d, ["v3"], [], ["n1/Forward", "n2/Forward"]),
        "no recovery source",
    )
    bad = dict(d["values"]["v1"], layout={"tp": "S1"})
    reject(
        "wrong restored placement",
        lambda: check_recovery(d, ["v1"], ["v1"], [], restored_specs={"v1": bad}),
        "layout",
    )
    stopped = tiny("Linear<out:4> -> Linear<out:4>", train={"inputs": ["x"], "stop": ["v1"]})
    eq(set(stopped["gradients"]), {"v2", "p1"}, "stop gradient")
    return {
        "shared_vs_separate_send_bytes": transfers,
        "replayed_region": ["n1/Forward", "n2/Forward"],
        "guarded": [
            "gradient stop",
            "missing gather",
            "missing activation",
            "wrong layout",
            "missing site",
        ],
    }


def cache_recovery(m, ir):
    blocks = [f for f in m["flows"].values() if f["flow"] == "Block"]
    source = blocks[20]["outputs"][1]
    refresh = blocks[24]["outputs"][1]
    w = blocks[25]["wires"]
    required = [w["keys"], w["selected"]]
    sites = [ir["values"][k]["producer"] for k in required]
    available = [w["w"], w["wi"], source["kv"], refresh["index"]]
    eq(check_recovery(ir, required, available, sites), sorted(sites), "layer 25 boundary")
    for missing in (source["kv"], refresh["index"]):
        incomplete = set(available) - {missing}
        incomplete.add(source["index"])
        reject(
            "missing " + missing,
            lambda ready=incomplete: check_recovery(ir, required, ready, sites),
            "no recovery source",
        )
    return {
        "required": required,
        "available": available,
        "phases": sites,
        "kv20": source["kv"],
        "index24": refresh["index"],
    }


def explicit_reduction():
    source = """flow Projection [x,w] -> [y] {
        [x,w] -> MatMul -> Softmax -> NoOp -> CopyTP
              -> UpProj<out:16> -> DownProj<out:4> -> ReduceScatter -> [y]
    }"""
    m = build(source, {"x": {"shape": [2, 4, 8]}, "w": {"shape": [8, 4], "batch": False}})
    audit_model(m)
    ir = distribute(m, Mesh(tp=2), {"inputs": ["x", "w"]})
    audit(m, ir)
    eq(ir["summary"]["collectives"], {"AllGather": 1, "AllReduce": 1, "ReduceScatter": 1}, "explicit RS")
    eq(ir["values"][ir["outputs"]["y"]]["local"], (2, 2, 4), "sequence result")
    eq(ir["values"][ir["gradients"]["@w"]]["local"], (8, 4), "MatMul RHS")
    eq(set(ir["phases"]["n0/GradZ"]["dependencies"]), {"@x", ir["gradients"]["v2"]}, "RHS source")
    return [n["op"] for n in m["nodes"].values()]
