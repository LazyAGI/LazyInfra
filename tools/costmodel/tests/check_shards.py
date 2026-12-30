"""Independent numerical checks for the same Flow and lowering paths users run."""

from costmodel.common.io import read
from costmodel.compiler import distribute
from costmodel.compiler.analysis import check_recovery
from costmodel.ir.contracts import Mesh
from costmodel.ir.model import build
from tests.audit import audit, check, eq
from tests.unit_checks import DECL, KIB, MIB, ROOT, reject, tiny


def example(name, mesh, **overrides):
    cfg = read(ROOT / "examples" / (name + ".json"))
    src = (ROOT / "examples" / (name + ".flow")).read_text()
    model = build(src, cfg["inputs"])
    ir = distribute(model, mesh, cfg["training"] | overrides)
    audit(model, ir)
    return ir


def gemms(ir):
    """All Tensor Core sites except extra replay. Compare shapes AND actual access costs."""
    return {
        key: (
            p["compute"],
            p["read_bytes"],
            p["write_bytes"],
            [(a["port"], tuple(ir["values"][a["ref"]]["local"])) for a in p["reads"] + p["writes"]],
        )
        for key, p in ir["phases"].items()
        if p["name"] != "Recompute" and any(u.startswith("TensorCore.") for u in p["compute"])
    }


def capacities(ir, weight, grad, moments, buffers, gathers, send):
    keys = (
        "resident_weight_bytes",
        "resident_gradient_bytes",
        "optimizer_bytes",
        "double_buffer_bytes",
        "weight_gathers",
        "send_bytes",
    )
    eq(tuple(ir["summary"][k] for k in keys), (weight, grad, moments, buffers, gathers, send), keys)
    return {k: ir["summary"][k] for k in keys}


def projections():
    baseline = example("linear", Mesh(tp=2, dp=8))
    fixed = gemms(baseline)
    for nid, k, n in (("n1", 8, 16), ("n2", 16, 16)):
        m = 3
        x, w, y = 2 * m * k, 2 * k * n, 2 * m * n
        for name, read_bytes, write_bytes in (
            ("Forward", x + w, y),
            ("Dgrad", y + w, x),
            ("Wgrad", x + y, 2 * w),
        ):
            work, r, written, _ = fixed[nid + "/" + name]
            eq((sum(work.values()), r, written), (2 * m * k * n, read_bytes, write_bytes), name)
    eq(len(fixed), 6, "two contractions, three phases each")
    capacities(baseline, 768, 1536, 3072, 0, 0, 144 + 2 * 1536 * 7 // 8)
    results = {}
    for axis in ("gtp_remat", "fsdp"):
        for degree in (2, 4, 8):
            options = {"gtp": 2 * degree} if axis == "gtp_remat" else {"fsdp": degree}
            ir = example("linear", Mesh(tp=2, dp=8, **options))
            eq(gemms(ir), fixed, "local GEMMs invariant")
            eq(tuple(ir["values"]["@x"]["local"]), (1, 3, 8), "data sliced once")
            groups = ir["groups"]
            eq(groups["world_size"], 16, "world")
            coords = groups["coordinates"]
            replicas = 8 // degree
            eq(coords[axis], {"stride": 2, "degree": degree}, "inner membership")
            eq(coords["replica"], {"stride": 2 * degree, "degree": replicas}, "replica membership")
            for pid, k in (("p0", 8), ("p1", 16)):
                w = ir["parameters"][pid]["shard"]
                eq(tuple(w["operand"]), (k, 16), pid)
                local = (k, 16 // degree) if axis == "gtp_remat" else (k * 16 // degree,)
                eq(tuple(w["local"]), local, pid)
            ag = 768 * (degree - 1) // degree
            rs = 2 * ag
            ar = 2 * (1536 // degree) * (replicas - 1) // replicas
            traffic = {"tp": 144, axis: 2 * ag + rs}
            if replicas > 1:
                traffic["replica"] = ar
            eq(ir["summary"]["send_bytes_by_group"], traffic, axis)
            eq(
                [
                    sum(
                        p["send_bytes"]
                        for p in ir["policies"]
                        if p["period"] == period and p["group"] == axis
                    )
                    for period in ("Forward", "Recompute", "Backward", "Wgrad")
                ],
                [ag, 0, ag, rs],
                axis,
            )
            results[f"{axis}_{degree}"] = capacities(
                ir, 768 // degree, 1536 // degree, 3072 // degree, 1536, 4, 144 + 2 * ag + rs + ar
            )
    return results


def overlap():
    results = {}
    for mesh in (Mesh(gtp=4), Mesh(fsdp=4)):
        default = example("overlap", mesh)
        row = default["weight_usage"]["Overlap"]
        eq(row["recompute_weights"], ["p0", "p1"], "A and B")
        eq(row["backward_weights"], ["p1", "p2"], "B and C")
        eq(row["required_weights"], ["p0", "p1", "p2"], "three owners with equal shapes")
        eq(row["reverse_buffer_bytes"], 384, "one slot")
        b = default["parameters"]["p1"]
        eq(b["read_bytes"], {"Forward": 128, "Recompute": 128, "Backward": 128}, "real reads")

        def read_w(ir, phase):
            return next(r["ref"] for r in ir["phases"]["n1/" + phase]["reads"] if r["port"] == "W")

        eq(
            [read_w(default, k) for k in ("Forward", "Recompute", "Dgrad")],
            ["p1.full0", "p1.full1", "p1.full1"],
            "share across reverse phases",
        )
        variants = [
            ("overlap", default, 6, 768, 0),
            ("no_replay", example("overlap", mesh, recompute=[]), 5, 768, 0),
            ("all_selected", example("overlap", mesh, recompute=["*"]), 6, 768, 0),
            ("only_A", example("overlap", mesh, recompute=["n0"]), 6, 768, 0),
            ("release_B", example("overlap", mesh, release_after_recompute=["p1"]), 7, 768, 0),
            ("retain_B", example("overlap", mesh, retain_forward=["p1"]), 5, 512, 128),
        ]
        for name, ir, count, cap, pinned in variants:
            eq(ir["summary"]["retained_weight_bytes"], pinned, name)
            check("n2/Recompute" not in ir["phases"], "do not replay unused output")
            if name == "release_B":
                check(read_w(ir, "Dgrad") != read_w(ir, "Recompute"), name)
            if name == "retain_B":
                eq(len({read_w(ir, k) for k in ("Forward", "Recompute", "Dgrad")}), 1, name)
            results[mesh.weight_group + "/" + name] = capacities(
                ir, 96, 192, 384, cap, count, count * 96 + 3 * 192
            )
    return results


def gradients():
    for mesh in (Mesh(gtp=4), Mesh(fsdp=4)):
        for dx in (False, True):
            for dw in (False, True):
                ir = tiny(
                    "Linear<out:8>",
                    (4, 2, 8),
                    mesh,
                    {"inputs": ["x"] if dx else [], "freeze": [] if dw else ["p0"]},
                )
                eq("n0/Dgrad" in ir["phases"], dx, "Dgrad guard")
                eq("n0/Wgrad" in ir["phases"], dw, "Wgrad guard")
                eq(ir["weight_usage"]["Test"]["backward_weights"], ["p0"] if dx else [], "W dependency")
                capacities(ir, 32, 64 * dw, 128 * dw, 256, 1 + dx, 96 * (1 + dx) + 192 * dw)
        ir = tiny("Linear<out:8,share:t> -> Linear<out:8,share:t>", (4, 2, 8), mesh)
        eq(ir["parameters"]["p0"]["read_counts"], {"Forward": 2, "Backward": 2}, "shared reads")
        merge = ir["phases"]["p0/GradSum"]
        eq(len(merge["dependencies"]), 2, "local contributions")
        eq(
            ir["phases"]["p0/Sync." + mesh.weight_group]["dependencies"],
            [merge["writes"][0]["ref"]],
            "one RS",
        )
        capacities(ir, 32, 64, 128, 256, 2, 384)
        # Wgrad needs X from the frozen first layer. Neither Linear needs Dgrad.
        frozen = tiny(
            "Linear<out:8> -> Linear<out:8>", (4, 2, 8), mesh, {"freeze": ["p0"], "recompute": ["*"]}
        )
        eq(frozen["weight_usage"]["Test"]["required_weights"], ["p0"], "replay-only weight")
        eq(frozen["weight_usage"]["Test"]["backward_weights"], [], "no weight read by Wgrad")
        eq(
            frozen["values"][frozen["phases"]["n1/Wgrad"]["reads"][0]["ref"]]["producer"],
            "n0/Recompute",
            "recovered X",
        )
        eq(frozen["weight_usage"]["Test"]["reverse_buffer_bytes"], 128, "reverse subset")
        capacities(frozen, 64, 64, 128, 512, 3, 480)
    return {"gradient_masks": 8, "shared_in_layer": 2, "frozen_replay_only": 2}


def stack():
    base = example("stack", Mesh(tp=2, dp=4, sp=True), recompute=[])
    results = {}
    for mesh in (Mesh(tp=2, sp=True, gtp=8), Mesh(tp=2, sp=True, fsdp=4)):
        gt = mesh.gtp_remat > 1
        resident = 3 * (36 * MIB + (8 if gt else 2) * KIB)
        buffers = 288 * MIB + (0 if gt else 16 * KIB)
        for replay in (False, True):
            ir = example("stack", mesh, recompute=["ResidualMLP"] if replay else [])
            eq(gemms(ir), gemms(base), "all three SwiGLU blocks")
            eq(len(ir["weight_usage"]), 3, "layer boundaries")
            # TP g/f move 4*16 MiB per layer. Replay requires g on all layers and f on two.
            send = 3 * (496 * MIB + 40 * KIB) + int(replay) * 80 * MIB
            key = mesh.weight_group + ("/replay" if replay else "/no_replay")
            results[key] = capacities(
                ir, resident, 2 * resident, 4 * resident, buffers, 18 if gt else 24, send
            )
            eq(
                ir["summary"]["send_bytes_by_group"]["tp"],
                3 * (64 * MIB + 16 * KIB) + 80 * MIB * replay,
                key,
            )
            eq(
                len([p for p in ir["phases"].values() if p["name"] == "Recompute"]),
                24 if replay else 0,
                key,
            )
        # Make the last residual a backward input too, so every one of the 27 calls must replay.
        source = (
            (ROOT / "examples/stack.flow")
            .read_text()
            .replace("ResidualMLP -> [y]", "ResidualMLP -> SiLU -> [y]")
        )
        cfg = read(ROOT / "examples/stack.json")
        model = build(source, cfg["inputs"])
        full = distribute(model, mesh, cfg["training"])
        audit(model, full)
        eq(sum(p["name"] == "Recompute" for p in full["phases"].values()), 27, "full replay")
        eq(gemms(full), gemms(base), "full replay GEMMs")
        results[mesh.weight_group + "/full"] = capacities(
            full,
            resident,
            2 * resident,
            4 * resident,
            buffers,
            18 if gt else 24,
            3 * (528 * MIB + 40 * KIB),
        )
    return results


def ownership():
    source = (
        DECL
        + """layer L
    flow Stack [x] -> [y] { [x] -> repeat 3 L -> [y] }
    flow L [x] -> [z] { [x] -> Linear<out:8,share:t> -> [z] }
    """
    )
    model = build(source, {"x": {"shape": [4, 2, 8]}})
    model["parameters"]["p0"]["version"] = 7
    results = {}
    for pin in (False, True):
        ir = distribute(
            model,
            Mesh(gtp=4),
            {"inputs": ["x"], "recompute": ["L"], "retain_forward": ["p0"] if pin else []},
        )
        audit(model, ir)
        eq(len(ir["weight_usage"]), 3, "one owner, three layer scopes")
        eq(len(ir["parameters"]), 1, "one global owner")
        eq(
            ir["parameters"]["p0"]["read_counts"],
            {"Forward": 3, "Recompute": 2, "Backward": 3},
            "all uses",
        )
        eq(len(ir["phases"]["p0/GradSum"]["dependencies"]), 3, "sum before RS")
        full = ir["parameters"]["p0"]["restorations"][0]
        eq(ir["values"][full]["version"], 7, "version propagated")
        reject(
            "stale full operand",
            lambda case=ir, ref=full: check_recovery(case, [ref], [ref], [], versions={"p0": 6}),
            "stale version",
        )
        count = 1 if pin else 6
        results["retained" if pin else "layer_local"] = capacities(
            ir, 32, 64, 128, 0 if pin else 256, count, 96 * count + 192
        )
        eq(ir["summary"]["retained_weight_bytes"], 128 * pin, "retained capacity")
    # Unequal layers. A shared name is not inferred from matching shapes or short paths.
    program = (
        DECL
        + """layer Small,Wide
    flow Two [x] -> [y] { [x] -> Small -> Wide -> [y] }
    flow Small [x] -> [y] { [x] -> Linear<out:8> -> [y] }
    flow Wide [x] -> [y] { [x] -> Linear<out:16> -> [y] }
    """
    )
    model = build(program, {"x": {"shape": [4, 2, 8]}})
    ir = distribute(model, Mesh(fsdp=4), {"inputs": ["x"], "unsharded": ["p0"], "recompute": ["Small"]})
    audit(model, ir)
    eq(
        sorted(v["forward_buffer_bytes"] for v in ir["weight_usage"].values()),
        [0, 256],
        "effective sets",
    )
    results["unsharded_small"] = capacities(ir, 192, 384, 768, 512, 2, 2 * 192 + 384 + 384)
    return results


def padding():
    # 8 x 5 BF16. Pad N to 8. dW before RS holds only the useful 40 FP32 elements.
    d = tiny("Linear<out:5>", (4, 2, 8), Mesh(gtp=4, gtp_alignment=2))
    eq(d["parameters"]["p0"]["shard"]["operand"], (8, 5), "unpadded contraction")
    eq(d["summary"]["max_comm_scratch_bytes"], 96, "RS tail")
    eq(d["phases"]["p0/GatherWeight.Forward.0"]["write_bytes"], 128, "padded gather buffer")
    eq(d["phases"]["p0/Sync.gtp_remat"]["read_bytes"], 256, "padded reduce input")
    eq(d["phases"]["p0/Sync.gtp_remat"]["compute"], {"CUDA.fp32": 48}, "padded reduction")
    eq(sum(d["phases"]["n0/Forward"]["compute"].values()), 160, "logical work")
    eq(d["phases"]["n0/Dgrad"]["read_bytes"], 100, "unpadded operand read")
    return capacities(d, 32, 64, 128, 256, 2, 384)


def verify_shards():
    tiny(
        "Sample -> Embedding<vocab:8,dim:4>",
        mesh=Mesh(gtp=2),
        train={"recompute": ["*"], "replay_rng": ["n0"]},
    )
    # Only Wgrad active. Missing Backward weight declaration must be harmless.
    decl = DECL.replace("on fsdp for Forward,Recompute,Backward", "on fsdp for Forward")
    tiny("Linear<out:4>", mesh=Mesh(fsdp=2), train={}, decl=decl)
    shared = DECL.replace("on fsdp for Forward,Recompute,Backward", "on fsdp for Forward,Recompute")
    tiny(
        "Linear<out:4> -> SiLU",
        mesh=Mesh(fsdp=2),
        train={"inputs": ["x"], "recompute": ["n0"]},
        decl=shared,
    )
    return {
        "projections": projections(),
        "overlap": overlap(),
        "gradients": gradients(),
        "stack": stack(),
        "ownership": ownership(),
        "padding": padding(),
    }
