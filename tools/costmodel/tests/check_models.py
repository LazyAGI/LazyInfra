"""Source-level expectations are deliberately outside the compiler."""

from collections import Counter

from tests.audit import check, eq


class Graph:
    def __init__(self, m):
        self.m = m
        self.f = m["flows"]
        self.n = m["nodes"]
        self.root = self.f[m["entry"]]
        self.id = {v["path"]: k for k, v in self.n.items()}

    def flows(self, kind):
        return [f for f in self.f.values() if f["flow"] == kind]

    def child(self, f, kind, index=0):
        return [self.f[c] for c in f["children"] if c in self.f and self.f[c]["flow"] == kind][index]

    def leaf(self, f, kind, index=0):
        return [
            self.n[self.id[c]]
            for c in f["children"]
            if c in self.id and self.n[self.id[c]]["op"] == kind
        ][index]

    def source(self, value):
        return self.n[self.m["values"][value]["origin"]]

    def edge(self, f, kind, expected, i=0):
        op = self.leaf(f, kind, i)
        eq(list(op["inputs"].values()), expected, op["path"])
        return next(iter(op["outputs"].values()))

    def ownership(self, f):
        for path in f["children"]:
            if path in self.id:
                yield self.id[path]
            else:
                yield from self.ownership(self.f[path])

    def vision(self, count, idx):
        blocks = self.flows("ViTBlock")
        eq(len(blocks), count, "ViT depth")
        eq(idx["vision"], list(range(count)), "vision weights")
        for left, right in zip(blocks, blocks[1:]):
            eq(left["outputs"], right["inputs"], "vision order")

    def shared(self, draft_flow):
        draft_nodes = set(self.ownership(self.child(self.root, draft_flow)))
        for slot in ("tokens", "lm"):
            owners = [p for p in self.m["parameters"].values() if p["share"] == slot]
            eq([len(p["uses"]) for p in owners], [2], slot)
            calls = [nid for nid, key in owners[0]["uses"] if key == "W"]
            expected = "LMHead" if slot == "lm" else "Embedding"
            eq([self.n[nid]["op"] for nid in calls], [expected, expected], slot)
            eq(sum(nid in draft_nodes for nid in calls), 1, (slot, draft_flow))


def experts(g, kind, count):
    grouped = g.flows(kind)
    eq(len(grouped), count, kind)
    for f in grouped:
        w = f["wires"]
        projections = [g.n[k] for k in g.ownership(f) if g.n[k]["op"] == "GroupedLinear"]
        eq([v["args"]["experts"] for v in projections], [f["args"]["experts"]] * len(projections), kind)
        eq(len({v["params"]["W"] for v in projections}), len(projections), "independent expert matrices")
        if kind == "DSRouted":
            eq([p["args"]["out"] for p in projections], [2304, 2304, 5120], "DS projections")
            eq(g.edge(f, "Mul", [w["u"], w["epWeight"]], 1), w["weighted"], "weight before down")
            eq(list(projections[-1]["inputs"].values()), [w["v"], w["route"]], "DS Down")
            eq(g.source(w["v"])["inputs"]["X"], w["weighted"], "DS weighted value")
        else:
            eq([p["args"]["out"] for p in projections], [1280, 2560], "Qwen packed projections")
            eq(g.edge(f, "Mul", [w["u"], w["p"]], 1), w["z"], "weight after down")
            eq(g.source(w["u"])["op"], "ExpertReduce", "ETP")
        eq(g.edge(f, "Combine", [w["z"], w["route"]]), w["routed"], "combine")


def deepseek(g, r):
    c, idx = r["config"], r["index"]
    g.vision(c["vision_n_layers"], idx)
    blocks = g.flows("Block")
    eq(len(blocks), c["n_layers"], "backbone")
    eq(idx["main"], list(range(len(blocks))), "main weights")
    inside = {node: i for i, f in enumerate(blocks) for node in g.ownership(f)}
    trace = []
    events = []
    previous = None
    for i, block in enumerate(blocks):
        w = block["wires"]
        mode = "reuse"
        if c["compress_ratios"][i] == 0:
            mode = "window"
        elif i in c["kv_source_layers"]:
            mode = "source"
        elif i in c["index_source_layers"]:
            mode = "reindex"
        eq(block["args"]["mode"], mode, i)
        if previous:
            state, cache = previous
            eq(w["cache"], cache, i)
            if i in c["engram_layer_ids"]:
                eng = g.flows("Engram")[idx["engram"].index(i)]
                eq(eng["inputs"][0], state["hidden"], i)
                state = {**state, "hidden": eng["outputs"][0]}
            eq(w["s"], state, i)
        previous = block["outputs"]
        prep = g.child(block, "Prepare")
        finish = g.child(block, "Finish")
        eq(prep["inputs"], [w["s"]["hidden"], w["s"]["mix"]], i)
        eq(g.leaf(prep, "HCPre")["inputs"]["Pre"], w["s"]["mix"], i)
        eq(g.leaf(finish, "HCPre")["inputs"]["Pre"], w["ap"], i)
        eq(finish["outputs"], [w["out"]["hidden"], w["out"]["mix"]], i)
        eq(w["out"]["mask"], w["s"]["mask"], i)
        cache = w["next"]
        fields = ["kv", "index_key", "candidates", "index"]
        owners = [inside[g.m["values"][cache[k]]["origin"]] if cache[k] else None for k in fields]
        kv = max((j for j in c["kv_source_layers"] if j <= i), default=None)
        index = max((j for j in c["index_source_layers"] if j <= i), default=None)
        seed = c["candidate_source_layer"]
        eq(owners, [kv, kv, seed if i >= seed else None, index], i)
        trace.append(owners)
        functions = [g.f[k]["flow"] for k in block["children"] if k in g.f]
        expected = ["Prepare"]
        if mode == "source":
            pooled = i in idx["gated_compression"]
            eq(block["args"]["ratio"], c["compress_ratios"][i], i)
            sub = "SeedIndex" if i == seed else "BuildIndex"
            expected += ["PooledKV" if pooled else "DirectKV", sub, "EncodeKV"]
            subgraph = g.child(block, sub)
            eq(subgraph["inputs"][:2], [w["x"], w["qr"]], i)
            latent = g.child(block, "EncodeKV")["inputs"]
            eq(g.child(subgraph, "IndexKey")["inputs"], latent, "pre-RoPE latent")
            score = g.child(subgraph, "Scorer")
            eq(score["inputs"], [w["x"], w["qr"], cache["index_key"]], i)
            eq(g.edge(subgraph, "TopKIndices", score["outputs"]), cache["index"], i)
            if i == seed:
                eq(g.edge(subgraph, "CandidateMask", score["outputs"]), cache["candidates"], i)
                eq(
                    g.leaf(subgraph, "CandidateMask")["args"],
                    {"blocks": c["candidate_topk_blocks"], "size": c["candidate_block_size"]},
                    i,
                )
        elif mode == "reindex":
            expected.append("RefreshIndex")
            sub = g.child(block, "RefreshIndex")
            eq(sub["inputs"], [w["x"], w["qr"], cache["index_key"], cache["candidates"]], i)
            score = g.child(sub, "Scorer")
            eq(score["inputs"], sub["inputs"][:3], i)
            masked = g.edge(sub, "ApplyMask", score["outputs"] + [cache["candidates"]])
            eq(g.edge(sub, "TopKIndices", [masked]), cache["index"], i)
            check(
                all(
                    w["cache"]["index"] not in g.n[node]["inputs"].values()
                    for node in g.ownership(block)
                ),
                i,
            )
        elif mode == "reuse":
            eq(w["next"], w["cache"], i)
        if mode == "window":
            eq([w["keys"], w["selected"]], [w["w"], w["wi"]], i)
        else:
            expected.append("AppendCache")
            append = g.child(block, "AppendCache")
            eq(g.edge(append, "Pack", [w["w"], cache["kv"]]), w["keys"], i)
            eq(g.edge(append, "Concat", [w["wi"], cache["index"]]), w["selected"], i)
        eq(functions, expected + ["Attend", "Finish"], i)
        attn = g.child(block, "Attend")
        eq(attn["inputs"], [w["q"], w["keys"], w["selected"]], i)
        copied = g.edge(attn, "CopyTP", [w["keys"]])
        g.edge(attn, "SparseAttention", [w["q"], copied, w["selected"]])
        events.append([i, mode])
    for op, field in (
        ("TopKIndices", "indexer"),
        ("SoftmaxPool", "gated_compression"),
        ("CandidateMask", None),
    ):
        actual = [inside[k] for k, n in g.n.items() if n["op"] == op]
        eq(actual, idx[field] if field else [c["candidate_source_layer"]], op)
    taps = []
    for i, layer in enumerate(c["dspark_target_layer_ids"]):
        taps.append(g.edge(g.root, "HCMean", [blocks[layer]["inputs"][0]["hidden"]], i))
    g.edge(g.root, "Concat3", taps)
    draft = g.flows("DraftBlock")
    eq(len(draft), c["n_mtp_layers"], "draft depth")
    eq(len(g.flows("MarkovStep")), c["dspark_block_size"], "Markov steps")
    for name in ("DraftBlock", "MarkovStep"):
        series = g.flows(name)
        for left, right in zip(series, series[1:]):
            eq(left["outputs"], right["inputs"], name)
    shared = set()
    for block in draft:
        for op in ("Linear", "RMSNorm"):
            ids = [
                g.n[k]["params"]["W"]
                for k in g.ownership(block)
                if g.n[k]["op"] == op and isinstance(g.n[k]["args"]["share"], dict)
            ]
            eq(len(ids), 1, op)
            eq(len(g.m["parameters"][ids[0]]["uses"]), 2, op)
            shared.add(ids[0])
    eq(len(shared), 2 * len(draft), "layer-local sharing")
    g.shared("DSpark")
    experts(g, "DSRouted", len(blocks) + len(draft))
    for f in blocks + draft:
        prefix = "dspark_" if f["flow"] == "DraftBlock" else ""
        moe = g.child(g.child(f, "Finish"), "MoE")
        eq(
            (moe["args"]["experts"], moe["args"]["top"]),
            (c[prefix + "n_routed_experts"], c[prefix + "n_activated_experts"]),
            "expert routing",
        )
    return {"cache_producers": trace, "order": events, "HCMean": taps, "draft_KV_owners": sorted(shared)}


def qwen(g, r):
    c, idx = r["config"], r["index"]
    g.vision(r["vision"]["depth"], idx)
    layers = [f for f in g.f.values() if f["flow"] in ("FullLayer", "LinearLayer")]
    names = ["linear_attention" if f["flow"] == "LinearLayer" else "full_attention" for f in layers]
    eq(names, c["layer_types"] + c["mtp"]["layer_types"], "attention schedule")
    for k, kind in [("full", "full_attention"), ("linear", "linear_attention")]:
        eq([i for i, s in enumerate(names[: c["num_hidden_layers"]]) if kind == s], idx[k], kind)
    eq(idx["ple"], [i - 1 for i in c["ple_layer_ids"]], "PLE")
    ple = g.child(g.root, "PLE")
    eq(idx["ple"], [1], "PLE layer")
    eq(g.source(ple["inputs"][0])["inputs"]["X"], layers[0]["outputs"][0], "PLE predecessor")
    eq(ple["inputs"][1], "@ids", "PLE token source")
    eq(g.source(layers[1]["inputs"][0])["inputs"]["X"], ple["outputs"][0], "PLE successor")
    for i in range(2, c["num_hidden_layers"]):
        eq(layers[i - 1]["outputs"][0], layers[i]["inputs"][0], i)
    for layer in g.flows("GatedDeltaNet"):
        w = layer["wires"]
        eq(
            g.edge(layer, "GatedDeltaRule", [w[k] for k in ("q", "k", "v", "decay", "beta")]),
            w["o"],
            "delta",
        )
        g.edge(layer, "GatedNorm", [w["o"], w["gate"]])
    for layer in g.flows("QSA"):
        w = layer["wires"]
        index = g.child(layer, "Indexer")
        eq(
            index["args"],
            {"budget": c["indexer_budget"], "ratio": c["indexer_compress_ratio"]},
            "budget",
        )
        eq(index["inputs"], [w["x"], w["pos"]], "index source")
        eq(
            g.edge(layer, "IndexedAttention", [w[k] for k in ("rq", "rk", "v", "indices")]),
            w["ctx"],
            "QSA",
        )
        eq(g.source(w["qHeads"]), g.source(w["gHeads"]), "sibling output")
        eq(g.edge(layer, "Sigmoid", [w["gate"]]), w["sig"], "gate")
        g.edge(layer, "Mul", [w["ctx"], w["sig"]])
    eq(len(g.flows("QSA")), names.count("full_attention"), "full count")
    eq(len(g.flows("GatedDeltaNet")), names.count("linear_attention"), "delta count")
    root = g.root["wires"]
    eq(g.child(g.root, "MTP")["inputs"], [root["multi"], "@draftIds", root["pos"]], "MTP tap")
    g.shared("MTP")
    experts(g, "QwenRouted", len(layers))
    return {
        "order": names,
        "ple_zero_based": idx["ple"],
        "qsa": len(g.flows("QSA")),
        "mtp_source": root["multi"],
    }


def sensenova(g, r):
    layers = g.flows("MoT")
    eq(len(layers), r["config"]["num_hidden_layers"], "MoT")
    for k in ("und_query", "gen_query", "und_mlp", "gen_mlp"):
        eq(r["index"][k], list(range(len(layers))), k)
    owners = []
    for i, f in enumerate(layers):
        w = f["wires"]
        if i:
            eq(layers[i - 1]["outputs"], f["inputs"], i)
        eq(w["geo"], g.root["wires"]["geometry"], i)
        for j, (letter, result) in enumerate(zip("qkv", ("q", "k", "value"))):
            eq(g.edge(f, "Pack", [w["u" + letter], w["g" + letter]], j), w[result], i)
        for j, l in enumerate("qk"):
            eq(g.edge(f, "ApplyRoPE", [w[l], w["geo"]["rope"]], j), w["r" + l], i)
        eq(
            g.edge(
                f, "PackedAttention", [w["rq"], w["rk"], w["value"], "@qRanges", "@kRanges", "@typeMap"]
            ),
            w["ctx"],
            i,
        )
        eq(g.edge(f, "Unpack", [w["ctx"], w["uq"]]), w["uc"], i)
        eq(list(g.leaf(f, "Unpack")["outputs"].values()), [w["uc"], w["gc"]], i)
        for j, stream in enumerate("ug"):
            context = g.m["values"][w[stream + "c"]]
            query = g.m["values"][w[stream + "q"]]
            eq(context["shape"], query["shape"], (i, stream, "Unpack length"))
            g.edge(f, "OutProj", [w[stream + "c"]], j)
            merged = g.edge(f, "Add", [w[("u", "v")[j]], w[stream + "a"]], j)
            eq(g.child(f, "ResidualMLP", j)["inputs"], [merged], i)
            qkv = g.child(f, "StreamQKV", j)
            owners.extend(g.leaf(qkv, "Linear", k)["params"]["W"] for k in range(3))
    eq(len(set(owners)), len(layers) * 6, "independent QKV weights")
    eq(len(g.flows("ResidualMLP")), 2 * len(layers), "dual MLP")
    eq(len(g.flows("PatchEncoder")), 2, "separate visual projections")
    eq(
        [g.n[n]["op"] for n in g.ownership(g.child(g.root, "PixelHead"))],
        ["PixelShuffle", "Conv2D", "GELU", "PixelShuffle", "Conv2D", "PixelShuffle", "TileMerge"],
        "pixel head",
    )
    return {
        "layers": len(layers),
        "qkv_sets": len(owners) // 3,
        "attention": len(layers),
        "mlp": len(g.flows("ResidualMLP")),
    }


def compare(name, model, reference):
    g = Graph(model)
    result = {"deepseek": deepseek, "qwen": qwen, "sensenova": sensenova}[name](g, reference)
    result["ops"] = dict(Counter(n["op"] for n in g.n.values()))
    return result
