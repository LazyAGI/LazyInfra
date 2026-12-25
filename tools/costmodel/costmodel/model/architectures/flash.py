"""Flash symbolic modules. Explicit per-layer declarations gate every synthetic expansion."""

from ...common.contracts import InputError, freeze
from ..graph import Extent, Module, ParameterRef
from ..operators.common import input_tensor
from ..operators.residual import add
from ..operators.tensor import segment

STRUCTURE = freeze({
    "num_hidden_layers": 40, "hidden_size": 5120, "vocab_size": 129280, "tied": False,
    "heads": 64, "kv_heads": 1, "head_width": 512, "rotary": 64, "q_rank": 1280,
    "o_groups": 8, "o_rank": 1024, "window": 128, "ratios": ((0, 2, 0), (2, 20, 2), (20, 40, 1)),
    "kv_sources": (2, 8, 14, 20), "index_sources": (2, 8, 14, 20, 24, 28, 32, 36),
    "candidate_sources": (20,), "index_heads": 32, "index_width": 128, "topk": 512,
    "blocks": 2048, "block_size": 8, "streams": 4, "iterations": 20, "experts": 384,
    "choices": 6, "shared": 1, "intermediate": 2304, "engram": ((1, 384006168), (14, 384016682)),
    "table_width": 256, "gram": 4, "gram_heads": 8, "vision_layers": 32, "vision_width": 1024,
    "vision_heads": 16, "vision_intermediate": 2816, "patch": 14, "downsample": 3,
})
H, I, V = STRUCTURE["hidden_size"], STRUCTURE["intermediate"], STRUCTURE["vocab_size"]


def source_map(structure=STRUCTURE):
    for i in range(structure["num_hidden_layers"]):
        ratio = next(r for start, stop, r in structure["ratios"] if start <= i < stop)
        sources = [max((x for x in structure[name + "_sources"] if x <= i), default=None)
                   for name in ("kv", "index", "candidate")]
        yield (ratio, *sources)


def _declare(b, name, shape, frozen=False, category="ordinary"):
    return b.store.declare(ParameterRef(name, shape, b.metadata["dtype"], frozen, category=category))


def _read(b, name, shape, frozen=False, category="ordinary"):
    return b.store.read(_declare(b, name, shape, frozen, category), b.metadata["version"])


def _linear(b, name, x, n, frozen=False):
    w = _read(b, name, (x.spec.shape[1], n), frozen)
    return b.apply("Linear", {"x": x, "w": w}, role=name.rsplit(".", 1)[-1])["y"]


def _view(b, x, shape, **attrs):
    return b.apply("View", {"x": x}, dict(attrs, shape=shape))["y"]


def _group(b, name, x, n, rows, offsets, category):
    groups = STRUCTURE["experts"] if isinstance(rows, Extent) else len(rows)
    w = _read(b, name, (groups, x.spec.shape[1], n), category=category)
    return b.apply("GroupedMatmul", {"x": x, "weights": [w], "offsets": offsets},
                   {"rows": rows}, role=name.rsplit(".", 1)[-1])["y"]


def _structure(b, model):
    for name in ("vision_enabled", "vision_frozen", "engram_trainable", "prediction", "tie_embeddings"):
        if type(model.get(name, False)) is not bool:
            raise InputError("structure", "model." + name)
    if model.get("index_projection", "hidden") not in ("hidden", "latent") or (
            model.get("engram_projection", "sum") not in ("sum", "concat")):
        raise InputError("structure", "model.projection")
    if set(model.get("shared", {})) - {"output"} or model.get("shared", {}).get("output") not in (None, "input"):
        raise InputError("structure", "model.shared")
    for name, value in model.get("structure", {}).items():
        if (name not in STRUCTURE or freeze(value) != STRUCTURE[name] or
                type(freeze(value)) != type(STRUCTURE[name])):
            raise InputError("structure", "model.structure." + name, value, STRUCTURE.get(name))
    if model.get("tie_embeddings") or model.get("shared", {}).get("output") == "input":
        raise InputError("parameter_conflict", "output", "input", "independent")
    sources = list(source_map())
    layers = model.get("layers")
    if layers is not None and len(layers) > len(sources):
        raise InputError("layer", "model.layers", len(layers), len(sources))
    for i, layer in enumerate(layers or ()):
        loc = f"model.layers[{i}]"
        if set(layer) - {"id", "ratio", "kv", "index", "candidate", "share", "window",
                         "operations", "gradients", "index_gradient"}:
            raise InputError("structure", loc)
        if layer.get("id") != i:
            raise InputError("layer", loc, layer.get("id"), i)
        if layer.get("ratio", sources[i][0]) != sources[i][0]:
            raise InputError("structure", loc + ".ratio", layer["ratio"], sources[i][0])
        # Explicit exceptions may point back within the same visibility regime.
        # A designated producer must still produce its own value.
        row = list(sources[i])
        for j, field in enumerate(("kv", "index", "candidate"), 1):
            expected = row[j]
            value = layer.get(field, expected)
            if value == expected:
                continue
            if (layer.get("share") != "explicit" or expected in (i, None) or
                    type(value) is not int or value not in STRUCTURE[field + "_sources"] or
                    value > i or sources[value][0] != row[0]):
                raise InputError("shared_source", loc + "." + field, value, expected)
            row[j] = value
        sources[i] = tuple(row)
        if layer.get("window", 128) != 128:
            raise InputError("structure", loc + ".window", layer["window"], 128)
    b.metadata.update({"sources": tuple(sources), "structure": STRUCTURE})
    _declare(b, "input", (V, H), category="embedding")
    _declare(b, "output", (H, V), category="output")
    for i, length in STRUCTURE["engram"]:
        _declare(b, f"layer.{i}.engram.table", (length, 256), not model.get("engram_trainable", True), "engram")
    for i in range(len(sources)):
        path = f"layer.{i}"
        if layers is None:
            continue
        required = {"attention", "moe", "mix"}
        if i in dict(STRUCTURE["engram"]):
            required.add("engram")
        if i >= len(layers) or set(layers[i].get("operations", ())) != required:
            b.pending("missing_operations", path, tuple(sorted(required)))
        elif layers[i].get("gradients") != "training" or layers[i].get("index_gradient") != "frozen":
            b.pending("missing_gradient_definition", path, "training and discrete index")
        elif i >= 2 and layers[i].get("share") != "latest" and not all(
                key in layers[i] for key in ("kv", "index", "candidate")):
            b.pending("missing_sharing", path)
    if model.get("prediction"):
        b.pending("missing_operations", "prediction", "declared auxiliary head and objective")
    return sources


class Attention(Module):
    def build(self, b, inputs):
        x, layer, shared = inputs["x"], inputs["layer"], inputs["shared"]
        m = x.spec.shape[0]
        ratio, kv, idx, candidate = b.metadata["sources"][layer]
        a = b.metadata["attention"][idx or 0]
        with b.module(self.path):
            low = _linear(b, self.path + ".q1", x, 1280)
            gamma = _read(b, self.path + ".gamma", (1280,))
            norm = b.apply("RMSNorm", {"x": low, "gamma": gamma}, {"epsilon": 1e-6})
            q = _linear(b, self.path + ".q2", norm["y"], 32768)
            local = _linear(b, self.path + ".kv", x, 512)
            if kv == layer:
                proj = _linear(b, self.path + ".compressed", x, 512)
                shared["kv", layer] = segment(b, proj, "compress", a["groups"], a["groups"]*ratio)
            if candidate == layer:
                shared["candidate", layer] = input_tensor(b, "blocks", (m, 2048))
            latent = b.metadata.get("index_projection") == "latent"
            if latent and kv == layer:
                shared["keys", layer] = _linear(b, self.path + ".index_k", shared["kv", layer], 128, frozen=True)
            if idx == layer:
                qi = _linear(b, self.path + ".index_q", low if latent else x, 4096, frozen=True)
                if latent:
                    keys = shared["keys", kv]
                else:
                    ki = _linear(b, self.path + ".index_k", x, 4096, frozen=True)
                    keys = segment(b, ki, "index_compress", a["groups"], a["groups"]*ratio)
                candidates = shared["candidate", candidate] if candidate is not None else (
                    input_tensor(b, "complete", (a["comparisons"],)))
                weights = _linear(b, self.path + ".index_weights", x, 32, frozen=True) if latent else None
                shared["index", layer] = b.apply(
                    "Index", {"q": qi, "keys": keys, "candidates": candidates, "weights": weights},
                    {"pairs": 32*a["comparisons"], "scan": 32*a["scan"], "heads": 32,
                     "width": 128, "k": 512, "layer": layer})["index"]
            index = shared["index", idx] if ratio else input_tensor(b, "sliding", (m, 0))
            refs = {"q": q, "kv": local, "index": index, "mask": inputs["mask"],
                    "compressed": shared.get(("kv", kv))}
            pairs = (a["window"] + a["selected"])*64
            y = b.apply("SparseAttention", refs, {
                "d": 512, "heads": 64, "window": 128, "rotary": 64, "pairs": pairs,
                "compressed_pairs": a["selected"]*64, "layer": layer, "kv_rows": m+a["groups"],
            })["y"]
            groups = _view(b, y, (8*m, 4096))
            offsets = input_tensor(b, "groups", (9,), "int64")
            grouped = _group(b, self.path + ".o1", groups, 1024, (m,)*8, offsets, "ordinary")
            return {"y": _linear(b, self.path + ".o2", _view(b, grouped, (m, 8192)), H)}


class MoE(Module):
    def build(self, b, inputs):
        x, layer, route = inputs["x"], inputs["layer"], inputs["route"]
        with b.module(self.path):
            experts = STRUCTURE["experts"]
            scores = _linear(b, self.path + ".scores", x, experts)
            router = b.apply("Router", {"scores": scores, "mask": inputs["mask"]},
                             dict(layer=layer, choices=STRUCTURE["choices"], experts=experts, statistics=True))
            rows = route
            packed = b.apply("Dispatch", {"x": x, "ids": router["ids"], "counts": router["counts"]},
                             {"rows": rows, "layer": layer, "order": "expert/position/slot"})

            def project(name, value, n):
                return _group(b, self.path + "." + name, value, n, rows, packed["offsets"], "routed")

            gate, up = (project(name, packed["y"], I) for name in ("gate", "up"))
            hidden = b.apply("SwiGLU", {"gate": gate, "up": up})["y"]
            routed = b.apply("Combine", {"x": project("down", hidden, H), "gates": router["gates"],
                                         "inverse": packed["inverse"]})["y"]
        with b.module(self.path + ".shared"):
            gate, up = (_linear(b, b.path + "." + name, x, I) for name in ("gate", "up"))
            hidden = b.apply("SwiGLU", {"gate": gate, "up": up})["y"]
            shared = _linear(b, b.path + ".down", hidden, H)
        with b.module(self.path):
            return {"y": add(b, routed, shared)}


class ResidualMix(Module):
    def build(self, b, inputs):
        state = inputs["state"]
        with b.module(self.path):
            x = _view(b, state, (state.spec.shape[0], 4*H))
            coeff = _linear(b, self.path + ".projection", x, 24)
            return b.apply("Mix", {"state": state, "coeff": coeff}, {"iterations": 20})


class Engram(Module):
    def build(self, b, inputs):
        layer, x = inputs["layer"], inputs["x"]
        rows, nonempty = Extent(f"refs.{layer}"), Extent(f"occupied.{layer}")
        with b.module(self.path):
            table = b.store.read(b.store.parameters[self.path + ".table"])
            ids = input_tensor(b, "engram_ids", (rows,))
            values = b.apply("Embedding", {"table": table, "ids": ids})["y"]
            if b.metadata["engram_projection"] == "concat":
                summed = _view(b, values, (x.spec.shape[0], 24*256))
                gates = _linear(b, self.path + ".gate", summed, 5*H)
                gates = _view(b, gates, (x.spec.shape[0], H), strides=(5*H, 1))
            else:
                summed = segment(b, values, "ngram", x.spec.shape[0], rows, nonempty)
                gates = _linear(b, self.path + ".gate", summed, H)
            return {"y": add(b, x, gates)}


class FlashBlock(Module):
    def __init__(self, layer):
        super().__init__(f"layer.{layer}")
        self.layer = layer
        self.attention = Attention(self.path + ".attention")
        self.moe = MoE(self.path + ".moe")
        self.mix = ResidualMix(self.path + ".mix")
        self.engram = Engram(self.path + ".engram") if layer in dict(STRUCTURE["engram"]) else None

    def build(self, b, inputs):
        with b.module(self.path):
            mix = self.mix.build(b, inputs)
            x = mix["y"]
            if self.engram:
                x = self.engram.build(b, {"layer": self.layer, "x": x})["y"]
            refs = dict(inputs, layer=self.layer, x=x)
            x = add(b, x, self.attention.build(b, refs)["y"])
            routed = dict(x=x, mask=inputs["mask"], layer=self.layer, route=Extent(f"route.{self.layer}"))
            y = b.compose("moe", self.moe, routed)["y"]
            delta = _view(b, y, (y.spec.shape[0], 4, H), strides=(H, 0, 1))
            return {"state": add(b, mix["next"], delta)}


class Vision(Module):
    def build(self, b, inputs):
        frozen = inputs["frozen"]
        m = Extent("patches")
        with b.module(self.path):
            patches = input_tensor(b, "patches", (m, 14*14*3), b.metadata["dtype"])
            x = _linear(b, "vision.patch", patches, 1024, frozen)
            for i in range(32):
                with b.module(f"{self.path}.{i}"):
                    q = _linear(b, f"vision.{i}.q", x, 1024, frozen)
                    kv = _linear(b, f"vision.{i}.kv", x, 1024, frozen)
                    attn = b.apply("SparseAttention", {
                        "q": q, "kv": kv, "mask": input_tensor(b, "visual_mask", (m,), "bool"),
                        "index": input_tensor(b, "visual_indices", (m, m)),
                    }, {"d": 64, "heads": 16, "pairs": 16*Extent("vision_pairs"), "kv_rows": m})["y"]
                    x = _linear(b, f"vision.{i}.o", attn, 1024, frozen)
                    hidden = _linear(b, f"vision.{i}.up", x, 2816, frozen)
                    x = _linear(b, f"vision.{i}.down", hidden, 1024, frozen)
            merged = segment(b, x, "patch_merge", Extent("merged"), m)
            return {"y": _linear(b, "vision.project", merged, H, frozen)}


class FlashModel(Module):
    def __init__(self, model):
        super().__init__("flash")
        self.model = model
        self.blocks = tuple(FlashBlock(i) for i in range(STRUCTURE["num_hidden_layers"]))

    def build(self, b, inputs):
        update = inputs["update"]
        sources = _structure(b, self.model)
        if b.gaps:
            return {}
        b.metadata["engram_projection"] = self.model.get("engram_projection", "sum")
        b.metadata["index_projection"] = self.model.get("index_projection", "hidden")
        b.metadata["attention"] = {i: {field: Extent(f"attention.{i}.{field}")
                                       for field in ("groups", "window", "selected", "comparisons", "scan")}
                                    for i in (0, *STRUCTURE["index_sources"])}
        m = update.tokens
        with b.module("embedding"):
            ids = input_tensor(b, "tokens", (m,))
            table = b.store.read(b.store.parameters["input"])
            x = b.apply("Embedding", {"table": table, "ids": ids})["y"]
            if self.model.get("vision_enabled"):
                features = Vision("vision").build(b, {"frozen": self.model.get("vision_frozen", True)})["y"]
                rows = Extent("merged")
                x = add(b, x, segment(b, features, "patch_positions", m, rows, rows))
            mask = input_tensor(b, "valid", (m,), "bool")
            state = _view(b, x, (m, 4, H), strides=(H, 0, 1))
        shared = {}
        for block in self.blocks:
            state = block.build(b, {"state": state, "shared": shared, "update": update, "mask": mask})["state"]
        with b.module("head"):
            hidden = b.apply("Reduce", {"x": state}, {"axis": 1})["y"]
            u = b.metadata["supervised"]
            supervised = segment(b, hidden, "supervised", u, u)
            output = b.store.read(b.store.parameters["output"])
            return {"y": b.apply("Linear", {"x": supervised, "w": output}, role="output")["y"]}

    @staticmethod
    def regions(builder):
        """Attach source roles to calls before sealing the template, independent of placement."""
        roles = builder.metadata.get("precision_roles", {})
        aliases = {"moe.scores": "router", "mix.projection": "mhc.projection", "attention.index_q": "index.q",
                   "attention.index_weights": "index.weights", "attention.index_k": "index.k",
                   "attention.RMSNorm": "attention.norm", "attention.Index": "index.scan",
                   "attention.SparseAttention": "attention.sparse", "moe.SwiGLU": "expert.swiglu",
                   "shared.SwiGLU": "shared.swiglu", "moe.Dispatch": "expert.permute", "moe.Combine": "expert.combine",
                   "loss.Loss": "loss.cross_entropy", "engram.Embedding": "engram.lookup"}
        depth = STRUCTURE["num_hidden_layers"]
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
