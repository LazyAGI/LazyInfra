"""Numerical oracles evaluated from emitted shapes, never by calling the Op library."""

from math import prod

from tests.audit import check, eq

GEMM = {"Linear", "UpProj", "DownProj", "OutProj", "LMHead", "PatchConv", "MergeConv", "GroupedLinear"}
MOVES = {
    "TileSplit",
    "TileMerge",
    "PixelShuffle",
    "EmptyPrefix",
    "InitialMix",
    "NoiseTokens",
    "TextMask",
    "PopToken",
    "LastToken",
    "WindowTail",
    "Concat",
    "Concat3",
    "JoinAxes",
    "FlattenHeads",
    "Split",
    "SplitQKV",
    "SplitAxes",
    "Unpack",
}
ATTENTION = {"SparseAttention", "PackedAttention", "FlashAttention", "SelfAttention", "IndexedAttention"}


def check_work(n, node, phases, ir):
    kind = n["op"]
    args = n["args"]
    v = {k: ir["values"][ref] for k, ref in node["ports"].items() if ref is not None}
    need = node["need"]
    first = next(iter(n["inputs"]))
    result = next(iter(n["outputs"]))
    x = v[first]["local"]
    y = v[result]["local"]
    a, b = prod(x), prod(y)
    size = {k: prod(t["local"]) for k, t in v.items()}
    prefix = prod(x[:-1])

    def verify(phase, tensor=0, scalar=0, **special):
        work = phase["compute"]
        key = (n["path"], phase["name"])
        eq(sum(v for k, v in work.items() if k.startswith("TensorCore.")), tensor, key)
        eq(sum(v for k, v in work.items() if k.startswith("CUDA.")), scalar, key)
        eq(
            {k.split(".")[1]: v for k, v in work.items() if k.startswith("Special.") and v},
            {k: v for k, v in special.items() if v},
            key,
        )

    f = phases[0]
    backward = phases[1:]
    if f.get("communication") and kind not in ("Combine", "Dispatch"):
        for phase in phases:
            c = phase["communication"]
            if c["kind"] not in ("AllReduce", "ReduceScatter"):
                verify(phase)
        return
    if kind in GEMM or kind in ("Conv2D", "DepthConv"):
        depth = kind == "DepthConv"
        if depth:
            ops = 2 * a * args["kernel"]
        elif kind == "Conv2D":
            ops = 2 * a * args["kernel"] ** 2 * args["out"]
        else:
            check(tuple(x[:-1]) == tuple(y[:-1]), n["path"])
            eq(tuple(v["W"]["local"][-2:]), (x[-1], y[-1]), n["path"])
            ops = 2 * b * x[-1]
            axis = "etp" if kind == "GroupedLinear" else "tp"
            mode = args["tp"] if ir["mesh"][axis] > 1 else "replicate"
            placement = v["Y"]["layout"].get(axis, "R")
            if mode in ("column", "row"):
                eq(placement, "P" if mode == "row" else "S-1", n["path"])
            if mode == "column":
                eq(v["X"]["layout"].get(axis, "R"), "R", n["path"])
            if mode == "row":
                eq(v["X"]["layout"].get(axis, "R"), "S-1", n["path"])
        if kind in GEMM:
            for phase in phases:
                operands = {"Forward": ("X", "W"), "Dgrad": ("dY", "W"), "Wgrad": ("X", "dY")}.get(
                    phase["name"]
                )
                if operands:
                    dtypes = {
                        item["port"]: ir["values"][item["ref"]]["dtype"] for item in phase["reads"]
                    }
                    precision = "x".join(dtypes[k] for k in operands)
                    eq(phase["compute"].get(f"TensorCore.{precision}.fp32", 0), ops, n["path"])
        verify(f, 0 if depth else ops, ops if depth else b * int("B" in v))
        for phase in backward:
            if phase["name"] == "Bgrad":
                verify(phase, scalar=max(0, b - y[-1]))
            else:
                verify(phase, 0 if depth else ops, ops if depth else 0)
                ports = {i["port"] for i in phase["reads"]}
                expected = {"X", "dY"} if phase["name"] == "Wgrad" else {"W", "dY"}
                eq(ports, expected | ({"Route"} if kind == "GroupedLinear" else set()), n["path"])
        return
    if kind in ATTENTION:
        h = args["head"]
        qlen = x[1]
        span = v["KV" if kind == "SparseAttention" else "K"]["local"][1]
        if "Index" in v:
            span = min(span, v["Index"]["local"][-1])
        span = min(span, args.get("window") or span)
        per_head = qlen * span
        if args.get("causal") and qlen == v["K"]["local"][1]:
            per_head -= span * (span - 1) // 2
        pairs = prod(x[2:]) // h * x[0] * per_head
        verify(f, 4 * h * pairs, 5 * pairs, Exp=pairs)
        for phase in backward:
            verify(phase, 10 * h * pairs, 10 * pairs, Exp=pairs)
            check("LSE" in [r["port"] for r in phase["reads"]], n["path"])
        return
    if kind == "QKV":
        verify(f, 6 * b * x[-1], 3 * b * int(args["bias"]))
        for phase in backward:
            live = len(node["dy"])
            verify(
                phase,
                2 * b * x[-1] * live * len(set(need) & {"X", "W"}),
                live * (b - y[-1]) * int("B" in need),
            )
        return
    if kind in ("RMSNorm", "Softmax", "LayerNorm", "GatedNorm"):
        rows = a // (args.get("group") or x[-1])
        eq(x, y, n["path"])
        if kind == "RMSNorm":
            verify(f, scalar=4 * a + rows, Rsqrt=rows)
            work = 7 * a * int("X" in need)
            if "W" in need:
                work += max(0, (3 - int("X" in need)) * a - size["W"])
        elif kind == "Softmax":
            verify(f, scalar=3 * a - rows, Exp=a, Compare=a - rows)
            work = 4 * a - rows
        elif kind == "LayerNorm":
            verify(f, scalar=7 * a, Rsqrt=rows)
            work = 12 * a
        else:
            verify(f, scalar=8 * a, Rsqrt=rows, Exp=a)
            work = 17 * a
        for phase in backward:
            verify(phase, scalar=work, Exp=a if kind == "GatedNorm" else 0)
        return
    if kind in ("GroupLinear", "BranchLinear"):
        r = args.get("rank", x[-1] // args.get("streams", 1))
        for phase in phases:
            verify(phase, 2 * a * r)
            if kind == "GroupLinear":
                pair = (
                    ("dY", "W")
                    if phase["name"] == "GradX"
                    else ("X", "dY")
                    if phase["name"] == "GradW"
                    else ("X", "W")
                )
                inputs = {item["port"]: ir["values"][item["ref"]]["dtype"] for item in phase["reads"]}
                eq(
                    phase["compute"],
                    {f"TensorCore.{inputs[pair[0]]}x{inputs[pair[1]]}.fp32": 2 * a * r},
                    n["path"],
                )
        return
    if kind == "MatMul":
        for phase in phases:
            verify(phase, 2 * b * x[-1])
        return
    if kind in ("Router", "ImageRouter"):
        scores = prefix * args["experts"]
        verify(f, 2 * scores * x[-1], 4 * scores, Exp=scores, Compare=scores)
        for phase in backward:
            verify(phase, 2 * scores * x[-1] * len(need), 6 * b)
        return
    if kind in ("IndexScores", "WeightedScores"):
        heads = x[-1] // args["head"]
        verify(f, 2 * b * x[-1], b * heads * len(n["inputs"]))
        check(not backward, "index-only score should be detached")
        return
    if kind in MOVES:
        for phase in phases:
            verify(phase)
        return
    fw = bw = 0
    fs = {}
    bs = {}
    if kind in (
        "Add",
        "MaskImageGate",
        "Scale",
        "Clamp",
        "CausalMask",
        "ApplyMask",
        "Coordinates",
        "GELU",
    ):
        fw = b * {"Coordinates": 4, "GELU": 8}.get(kind, 1)
        bw = {"Add": 0, "MaskImageGate": fw, "Scale": fw}.get(kind, 2 * fw)
    elif kind == "Mul":
        fw = a
        bw = a * len(need) + (a - size["Z"] if "Z" in need else 0)
    elif kind in ("SiLU", "Sigmoid", "LogDecay"):
        fw = (4 if kind == "LogDecay" else 3) * a
        fs = {"Exp": a}
        bw = (3 if kind == "Sigmoid" else 8) * a
        bs = {} if kind == "Sigmoid" else fs
    elif kind in ("Inject", "WeightedMean", "HCPre"):
        fw = b if kind == "Inject" else 2 * a
        bw = sum(2 * max(a, b) - size[k] for k in need)
    elif kind == "HCPost":
        h = v["Post"]["local"][-1]
        fw = 2 * b * (h + 1)
        bw = 2 * b * sum(1 if k in ("X", "Post") else h for k in need)
    elif kind == "HCMixes":
        h = args["streams"]
        fw = prefix * (2 * h * (h + 2) * x[-1] + 4 * h * h * args["iterations"])
        bw = 2 * fw
    elif kind == "HCMean":
        fw = bw = a
    elif kind == "ExpandHC":
        bw = b - a
    elif kind == "SignedRootGate":
        fw = (10 if args["norm"] else 2) * a
        fs = {"Exp": b, "Sqrt": b}
        bw = 2 * fw
        bs = {"Exp": 2 * b, "Sqrt": 2 * b}
    elif kind == "GatedDeltaRule":
        fw = b * (8 * args["head"] + 4)
        bw = 2 * fw
    elif kind in ("NGram", "EngramHash"):
        fw = b * len(n["outputs"]) * args["order"]
    elif kind in ("Embedding", "HashEmbedding"):
        p = ir["mesh"]["tp"] if args["tp"] == "vocab" else 1
        bw = (b + p - 1) // p
        eq(f["reads"][-1]["elements"], bw, n["path"])
    elif kind == "PositionAdd":
        fw = 8 * a
        bw = fw if "W" in need else 0
    elif kind == "ReplaceImages":
        bw = size.get("W", 0) if "W" in need else 0
    elif kind in ("RoPE", "ApplyRoPE"):
        logical_heads = args["heads"]
        if logical_heads > 1 and v["X"]["layout"].get("tp") == "S-1":
            logical_heads //= ir["mesh"]["tp"]
        fw = bw = 3 * prefix * (args["dim"] or x[-1]) * logical_heads
    elif kind == "SoftmaxPool":
        fw = 6 * a
        fs = {"Exp": a}
        bw = 12 * a
        bs = {"Exp": 2 * a}
    elif kind in ("Cast", "CastLike"):
        fs = bs = {"Convert": a}
    elif kind == "Pack":
        if v["X"]["dtype"] != v["Z"]["dtype"]:
            fs = {"Convert": size["Z"]}
    elif kind == "Quant":
        fw = 2 * a
    elif kind == "Dispatch":
        fw = prod(y[:-1])
        bw = b - a if "X" in need else 0
    elif kind == "Combine":
        fw = a - b
    elif kind in ("SelectGroups", "TopKIndices"):
        fs = {"Compare": a}
    elif kind == "CandidateMask":
        fw = a + (a + args["size"] - 1) // args["size"]
    elif kind in ("DraftIndices", "WindowIndices"):
        fw = b
    elif kind in ("Sample", "CompressMean"):
        fw = a
    elif kind == "BranchAdd":
        fw = a
        bw = a - size["Delta"] if "Delta" in need else 0
    elif kind == "Sinusoid":
        fw = 2 * b
        fs = {"SinCos": b}
        bw = 4 * b
        bs = {"SinCos": 2 * b}
    elif kind == "Select":
        bw = b
    elif kind == "Velocity":
        fw = 3 * a
        bw = len(need) * a
    else:
        raise AssertionError(f"missing work oracle for {kind}")
    verify(f, scalar=fw, **fs)
    for phase in backward:
        verify(phase, scalar=bw, **bs)
