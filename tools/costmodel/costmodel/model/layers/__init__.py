"""Symbol bindings and precision/placement roles for sparse attention stacks."""
from ...common.contracts import validate
from ..graph import Extent


def attention_stack(meta, config, model, sources):
    count = config["num_hidden_layers"]
    for start, end, ratio in config["ratios"]:
        validate(all(type(v) is int for v in (start, end, ratio)) and 0 <= start < end <= count
                 and ratio in (0, 1, 2), "shape", "ratios", (start, end, ratio))
    names = ("kv", "index", "candidate")
    validate(set(names) <= set(sources), "sources", "attention")
    rows = []
    for layer in range(count):
        ratio, = (r for start, end, r in config["ratios"] if start <= layer < end)
        latest = [max((i for i in sources[k]["at"] if i <= layer), default=None) for k in names]
        validate(not ratio or None not in latest[:2], "shared_source", str(layer))
        rows.append((ratio, *latest))
    attention = {i: {field: Extent(f"attention.{i}.{field}")
                     for field in ("groups", "window", "selected", "comparisons", "scan")}
                 for i in (0, *sources["index"]["at"])}
    meta.update(structure=config, sources=rows, attention=attention,
                index_projection=model["index_projection"], engram_projection=model["engram_projection"])
    groups, streams = config["o_groups"], config["streams"]
    width = model["q_width"]
    validate(type(groups) is int and groups > 0 and width % groups == 0, "shape", "o_groups")
    return dict(group_width=width // groups, group_offsets=groups + 1, merged_width=groups * config["o_rank"],
                index_size=config["index_heads"] * config["index_width"], stream_width=streams * config["hidden_size"],
                mix_terms=streams * (streams + 2), group_rows=groups * model["tokens"],
                output_rows=(model["tokens"],) * groups, patches=Extent("patches"), merged=Extent("merged"),
                visual_pairs=Extent("vision_pairs") * config["vision_heads"],
                vision_qkv=3 * config["vision_width"], vision_channels=config["vision_width"] * config["downsample"]**2,
                padded_patches=Extent("merged") * config["downsample"]**2)


def layer_symbols(meta, i):
    symbols = {field: Extent(f"{field}.{i}") for field in ("route", "refs", "occupied")}
    if "attention" in meta:
        ratio, kv, index, candidate = meta["sources"][i]
        config = meta["structure"]
        a = meta["attention"][index or 0]
        symbols.update(gated_pool=kv == i and ratio > 1, direct_pool=kv == i and ratio == 1,
                       groups=a["groups"], comparisons=a["comparisons"], compress_refs=a["groups"] * ratio,
                       index_pairs=config["index_heads"] * a["comparisons"], scan=config["index_heads"] * a["scan"],
                       pairs=(a["window"] + a["selected"]) * config["heads"],
                       compressed_pairs=a["selected"] * config["heads"], kv_rows=Extent("tokens") + a["groups"],
                       sliding=not ratio, complete=candidate is None and index == i,
                       table_rows=dict(config["engram"]).get(i))
    return dict(symbols, layer=i)


def regions(builder, aliases):
    """Attach source roles to calls before sealing the template, independent of placement."""
    roles = builder.metadata.get("precision_roles", {})
    depth = builder.metadata["structure"]["num_hidden_layers"]
    result = {}
    for node in builder.calls:
        path = node.module.split(".")
        layer = int(path[1]) if path[0] == "layer" else -1 if path[0] in ("embedding", "vision") else depth
        name = roles.get(node.id, node.module + "." + node.op)
        role = ".".join(name.split(".")[-2:])
        if path[0] == "vision":
            role = name.replace("SparseAttention", "attention")
        role = aliases.get(role, role.replace("moe.", "expert."))
        if role == "attention.sparse" and node.phase == "forward":
            role += ("", ".hybrid", ".csa2")[builder.metadata["sources"][layer][0]]
        grad = {"loss.cross_entropy": "loss.grad", "expert.swiglu": "expert.swiglu.grad",
                "shared.swiglu": "shared.swiglu.grad"}.get(role, role)
        caps = dict(layer=layer, role=role, grad=grad, attention="attention" in path,
                    ratio=builder.metadata["sources"][layer][0] if 0 <= layer < depth else 0,
                    visual=path[0] == "vision", routed=role.startswith("expert."),
                    index=role.startswith("index."), sparse=role.startswith("attention.sparse"),
                    dispatch=role == "expert.permute", combine=role == "expert.combine",
                    scan=role == "index.scan", score=role == "router", head=role == "head.output",
                    ce=role == "loss.cross_entropy", lookup=node.op == "Embedding",
                    view=node.op == "View", pair=role in ("expert.gate", "expert.up"))
        result[node.id] = caps
    builder.metadata["regions"] = result
