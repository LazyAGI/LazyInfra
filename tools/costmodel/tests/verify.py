"""End-to-end acceptance. Run python -m tests.verify to rebuild and check the Flow IR fixtures."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import lark

from costmodel.cli import frontend
from costmodel.common.io import read, write
from costmodel.compiler import distribute
from costmodel.ir import differentiate
from costmodel.ir.contracts import OPS, Mesh
from tests.audit import audit, audit_model, check, eq
from tests.check_models import compare
from tests.check_shards import gemms, verify_shards
from tests.unit_checks import (
    activations,
    boundaries,
    cache_recovery,
    explicit_reduction,
    joint_graph,
    linear,
    mlp,
    mutation_checks,
    negative,
    static_checks,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "single": Mesh(),
    "sp_without_tp": Mesh(sp=True),
    "tp2": Mesh(tp=2),
    "tp2_sp": Mesh(tp=2, sp=True),
    "tp4_sp": Mesh(tp=4, sp=True),
    "dp4": Mesh(dp=4),
    "zero1": Mesh(dp=4, zero=1),
    "zero2": Mesh(dp=4, zero=2),
    "zero3_tp4_sp": Mesh(dp=2, zero=3, tp=4, sp=True),
    "fsdp4_tp2": Mesh(tp=2, fsdp=4),
    "dp4_tp2_sp": Mesh(dp=4, tp=2, sp=True),
    "gtp8_tp2_sp": Mesh(dp=4, tp=2, sp=True, gtp=8, gtp_alignment=1),
    "fsdp4_tp2_sp": Mesh(dp=4, tp=2, sp=True, fsdp=4),
    "gtp4_tp2_sp_replay": Mesh(dp=4, tp=2, sp=True, gtp=4, gtp_alignment=1),
    "fsdp2_tp2_sp_replay": Mesh(dp=4, tp=2, sp=True, fsdp=2),
}
EXPERT_CASES = {"ep2": Mesh(ep=2), "hybrid": Mesh(dp=2, zero=3, tp=4, sp=True, ep=2, etp=2)}


def delta(m, old):
    counts = Counter()
    edges = Counter()
    for n in m["nodes"].values():
        counts[n["op"]] += 1
        edges[n["op"]] += len(n["inputs"])

    def difference(current, prior):
        return {
            k: current[k] - prior.get(k, 0)
            for k in sorted(current.keys() | prior.keys())
            if current[k] != prior.get(k, 0)
        }

    return {"operators": difference(counts, old["ops"]), "inputs": difference(edges, old["edges"])}


def check_config(name, m, ir):
    mesh = ir["mesh"]
    tp = mesh["tp"]
    sp = tp > 1 and mesh["sp"]
    expected_g = "AllGather" if sp else "NoOp"
    expected_f = "NoOp" if tp == 1 else ("ReduceScatter" if sp else "AllReduce")
    for nid, n in m["nodes"].items():
        op = n["op"]
        if op in ("g", "f", "GatherHeads", "CopyTP", "HeadGrad", "CopyETP", "ExpertReduce"):
            comm = ir["phases"][nid + "/Forward"]["communication"]
            kinds = {
                "g": expected_g,
                "f": expected_f,
                "GatherHeads": "AllGather" if tp > 2 else "NoOp",
                "ExpertReduce": "AllReduce" if mesh["etp"] > 1 else "NoOp",
            }
            eq(comm["kind"], kinds.get(op, "NoOp"), n["path"])
        backward = ir["phases"].get(nid + "/Backward")
        if op == "g" and backward:
            incoming = ir["values"][backward["dependencies"][0]]
            partial = incoming["layout"].get("tp") == "P"
            expected = "NoOp"
            if partial:
                expected = "ReduceScatter" if sp else "AllReduce"
            eq(backward["communication"]["kind"], expected, (n["path"], "reverse"))
            if sp and not partial:
                eq(backward["local_transform"], "Slice", n["path"])
            if sp and name == "deepseek":
                eq(partial, False, (n["path"], "already reduced upstream"))
        if op in ("Dispatch", "Combine") and mesh["ep"] == 1:
            for site in ir["nodes"][nid]["phases"]:
                local = ir["phases"][site]
                eq(local["communication"]["active"], False, site)
                check(local["read_bytes"] and local["write_bytes"], (site, "local routing"))
        if op == "HashEmbedding" and n["args"].get("pad"):
            spec = ir["values"][ir["nodes"][nid]["ports"]["W"]]
            eq(spec["local"][0], (n["args"]["rows"] + tp - 1) // tp, n["path"])
    for key, p in m["parameters"].items():
        if p["share"] in ("lm", "tokens"):
            check(key in ir["gradients"], (key, "missing tied gradient"))
            eq(len(ir["phases"][key + "/GradSum"]["reads"]), len(p["uses"]), key)
    if name == "deepseek":
        for f in m["flows"].values():
            if f["flow"] == "Block" and f["args"]["mode"] == "reuse":
                eq(f["outputs"][1], f["inputs"][1], "reuse identity")
    if mesh["ep"] > 1:
        size = sum(n["op"] == "Dispatch" for n in m["nodes"].values())
        eq(ir["summary"]["collectives"]["AllToAll"], 4 * size, "EP forward and reverse")


def build_cases(name, folder, examples=False):
    out = folder / name
    cfg = read(ROOT / ("examples" if examples else "inputs") / (name + ".json"))
    src = ROOT / ("examples" if examples else "models") / (name + ".flow")
    graph = frontend(src, cfg, out)
    model = read(out / "model.json.gz")
    restored = differentiate(model, graph.goals)
    eq(graph.backward, restored.backward, (name, "round-trip logical dependencies"))
    eq(graph.seeds, restored.seeds, (name, "round-trip gradient seeds"))
    result = {"model": audit_model(model), "runs": {}}
    if examples:
        cases = {
            "mlp": {"tp4_sp": Mesh(tp=4, sp=True), "tp4": Mesh(tp=4), "single": Mesh()},
            "parallel": {"cp2_pp2": Mesh(cp=2, pp=2)},
            "linear": {
                "dp8_tp2": Mesh(dp=8, tp=2),
                "gtp8_tp2": Mesh(dp=8, tp=2, gtp=8),
                "fsdp4_tp2": Mesh(dp=8, tp=2, fsdp=4),
            },
            "overlap": {"gtp4": Mesh(gtp=4), "fsdp4": Mesh(fsdp=4)},
            "stack": {
                "gtp8_tp2_sp": Mesh(tp=2, sp=True, gtp=8),
                "fsdp4_tp2_sp": Mesh(tp=2, sp=True, fsdp=4),
            },
            "ulysses": {"cp4": Mesh(cp=4)},
        }[name]
    else:
        result["reference"] = compare(name, model, read(ROOT / "tests/reference" / (name + ".json")))
        result["delta_1_1"] = delta(model, read(ROOT / "tests/reference/flow-1.1.json")[name])
        cases = CASES | (EXPERT_CASES if name in ("deepseek", "qwen") else {})
    baseline = None
    reference_sites = None
    for label, mesh in cases.items():
        train = cfg["training"].copy()
        if label.endswith("_replay"):
            train["recompute"] = {
                "deepseek": ["Block"],
                "qwen": ["LinearLayer", "FullLayer"],
                "sensenova": ["MoT"],
            }[name]
        ir = distribute(restored, mesh, train)
        path = out / (label + ".distributed.json.gz")
        write(path, ir)
        del ir
        ir = read(path)
        verified = audit(model, ir)
        check_config(name, model, ir)
        if label == "dp4_tp2_sp":
            reference_sites = gemms(ir)
        if reference_sites is not None and mesh.inner > 1 and mesh.sp and mesh.tp == 2:
            sites = gemms(ir)
            eq(sites.keys(), reference_sites.keys(), label)
            for site, contract in sites.items():
                eq(contract, reference_sites[site], (name, label, site))
            verified["unchanged_tensor_core_sites"] = len(sites)
        if train.get("recompute"):
            check(bool(ir["recomputed"]), (label, "missing replay"))
            verified["replayed_nodes"] = sum(p["name"] == "Recompute" for p in ir["phases"].values())
        if label == "single":
            baseline = ir["summary"]
            eq(baseline["send_bytes"], 0, "single rank")
        if label == "sp_without_tp":
            eq(ir["summary"], baseline, "disabled TP")
        if name == "deepseek" and label == "tp4_sp":
            result["recovery"] = cache_recovery(model, ir)
        if name == "mlp" and label == "tp4_sp":
            result["hand_check"] = mlp(ir)
        if name == "ulysses":
            eq(ir["summary"]["collectives"], {"AllToAll": 8, "AllGather": 3}, "Ulysses exchanges")
        if name == "parallel":
            eq(ir["summary"]["collectives"]["SendRecv"], 6, "PP explicit transfers")
        sends = Counter()
        for phase in ir["phases"].values():
            if phase["send_bytes"]:
                owner = phase["owner"]
                if owner in model["parameters"]:
                    owner = model["parameters"][owner]["owner"]
                group = phase["communication"]["group"]
                sends[f"{model['nodes'][owner]['op']}/{phase['name']}@{group}"] += phase["send_bytes"]
        eq(sum(sends.values()), ir["summary"]["send_bytes"], "traffic owners")
        result["runs"][label] = {
            "mesh": ir["mesh"],
            "recompute": train.get("recompute", []),
            "audit": verified,
            "cost": ir["summary"],
            "send_bytes_by_op_phase": dict(sends.most_common()),
        }
        print(
            f"{name:12} {label:16} nodes={verified['nodes']} phases={verified['phases']} send={ir['summary']['send_bytes']}",
            flush=True,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    static_checks()
    joint_graph()
    checks = {
        "python": sys.version.split()[0],
        "lark": lark.__version__,
        "linear": linear(),
        "activations": activations(),
        "boundaries": boundaries(),
        "projection_ops": explicit_reduction(),
        "sharding": verify_shards(),
        "negative": negative(),
        "corruptions_detected": mutation_checks(),
    }
    checks["examples"] = {
        n: build_cases(n, args.o, True)
        for n in ("mlp", "parallel", "ulysses", "linear", "stack", "overlap")
    }
    checks["models"] = {n: build_cases(n, args.o) for n in ("deepseek", "qwen", "sensenova")}
    runs = [r for model in checks["models"].values() for r in model["runs"].values()]
    counts = {k: sum(r["audit"][k] for r in runs) for k in ("nodes", "phases", "values", "storage")}
    exercised = set(checks["projection_ops"])
    for name in (*checks["examples"], *checks["models"]):
        graph = read(args.o / name / "model.json.gz")
        exercised.update(n["op"] for n in graph["nodes"].values())
    eq(exercised, OPS.keys(), "registered Op coverage")
    checks["coverage"] = {
        "configurations": len(runs),
        "example_configurations": sum(len(e["runs"]) for e in checks["examples"].values()),
        "unchanged_tensor_core_sites": sum(
            r["audit"].get("unchanged_tensor_core_sites", 0) for r in runs
        ),
        "replayed_nodes": sum(r["audit"].get("replayed_nodes", 0) for r in runs),
        **counts,
        "registered_ops_exercised": len(exercised),
    }
    write(args.o / "checks.json", checks)
    print("PASS", checks["coverage"], "invalid inputs rejected", checks["negative"]["total"])


if __name__ == "__main__":
    main()
