"""Flash symbolic modules. Explicit per-layer declarations gate every synthetic expansion."""
from bisect import bisect_left
from math import prod

from ...common.contracts import InputError, freeze
from ..graph import Module, ParameterRef, TensorSpec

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


def _input(b, name, shape, dtype="int32"):
    return b.source(name, TensorSpec(shape, dtype, False))


def _linear(b, name, x, n, frozen=False):
    w = _read(b, name, (x.spec.shape[1], n), frozen)
    return b.apply("Linear", {"x": x, "w": w})["y"]


def _segment(b, x, kind, rows, refs, nonempty=None):
    mapping = _input(b, kind, (refs, 2))
    attrs = {"kind": kind, "rows": rows, "references": refs}
    if nonempty is not None:
        attrs["nonempty"] = nonempty
    return b.apply("Segment", {"x": x, "map": mapping}, attrs)["y"]


def _view(b, x, shape, **attrs):
    return b.apply("View", {"x": x}, dict(attrs, shape=shape))["y"]


def _add(b, left, right):
    return b.apply("Add", {"left": left, "right": right})["y"]


def _group(b, name, x, n, rows, offsets, category):
    w = _read(b, name, (len(rows), x.spec.shape[1], n), category=category)
    return b.apply("GroupedMatmul", {"x": x, "weights": [w], "offsets": offsets}, {"rows": rows})["y"]


def _structure(b, model):
    for name, value in model.get("structure", {}).items():
        if (name not in STRUCTURE or freeze(value) != STRUCTURE[name] or
                type(freeze(value)) != type(STRUCTURE[name])):
            raise InputError("structure", "model.structure." + name, value, STRUCTURE.get(name))
    if model.get("tie_embeddings") or model.get("shared", {}).get("output") == "input":
        raise InputError("parameter_conflict", "output", "input", "independent")
    sources = list(source_map())
    layers = model.get("layers", ())
    if len(layers) > len(sources):
        raise InputError("layer", "model.layers", len(layers), len(sources))
    for i, layer in enumerate(layers):
        loc = f"model.layers[{i}]"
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
    _declare(b, "input", (V, H))
    _declare(b, "output", (H, V))
    for i, length in STRUCTURE["engram"]:
        _declare(b, f"layer.{i}.engram.table", (length, 256), category="engram")
    for i in range(40):
        path = f"layer.{i}"
        for name, shape in (("gate", (384, H, I)), ("up", (384, H, I)), ("down", (384, I, H))):
            _declare(b, path + ".moe." + name, shape, category="routed")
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


def _access(b, load, update, sources):
    """Count each document separately. Store only source-level logical domains."""
    entries = load.sparse.get("entries", {})
    attention, tables = {}, {}
    # Reuse document masks, especially when packs span many thousands of rows.
    windows = 0
    valid_groups = {}
    for p, pack in enumerate(update.packs):
        for doc, (start, stop) in enumerate(pack.documents):
            first = bisect_left(pack.valid, start)
            last = bisect_left(pack.valid, stop)
            valid = tuple(x - start for x in pack.valid[first:last])
            windows += sum(j + 1 - bisect_left(valid, x - 127) for j, x in enumerate(valid))
            mask = set(valid)
            for ratio in (1, 2):
                complete = tuple(j for j in range((stop - start)//ratio)
                                 if all(j*ratio + k in mask for k in range(ratio)))
                valid_groups[p, doc, ratio] = complete, set(complete)
    for i, (ratio, kv, index, candidate) in enumerate(sources):
        if i not in update.routes:
            b.pending("missing_routes", f"layer.{i}.moe")
        if i not in (0, index):
            continue
        selected = scans = comparisons = 0
        for pos in update.positions if ratio else ():
            raw = entries.get(pos, {}).get(i, {})
            indices = raw.get("indices")
            if indices is None:
                b.pending("missing_sparse", f"layer.{i}.attention", pos)
                break
            blocks = raw.get("blocks")
            if candidate is not None:
                source = entries.get(pos, {}).get(candidate, {}).get("blocks")
                if source is None:
                    b.pending("missing_candidates", f"layer.{i}.attention", pos)
                    break
                if blocks is not None and blocks != source:
                    raise InputError("shared_blocks", f"layer.{i}.attention", blocks, source)
                blocks = source
            available = (pos[-1] + 1) // ratio
            ordered, valid = valid_groups[pos[2], pos[3], ratio]
            allowed = set(blocks) if blocks is not None else None
            compressed = tuple(j for j in indices if j < available and j in valid and
                               (allowed is None or j // 8 in allowed))
            if len(compressed) > 512 or len(blocks or ()) > 2048:
                raise InputError("index_range", f"layer.{i}.attention", pos)
            selected += len(compressed)
            if blocks is None:
                comparisons += bisect_left(ordered, available)
                scans += available
            else:
                scans += 8*len(blocks)
                comparisons += sum(j in valid for block in allowed for j in range(8*block, min(8*block+8, available)))
        count = sum(len(v[0]) for key, v in valid_groups.items() if key[-1] == ratio)
        attention[i] = {"window": windows, "selected": selected, "groups": count,
                        "comparisons": comparisons, "scan": scans}
    for layer, length in STRUCTURE["engram"]:
        rows = []
        nonempty = 0
        for pos in update.positions:
            indices = entries.get(pos, {}).get(layer, {}).get("rows")
            if indices is None:
                b.pending("missing_engram", f"layer.{layer}.engram", pos)
                break
            if len(indices) > min(pos[-1], 3)*8 or any(row >= length for row in indices):
                raise InputError("engram_range", f"layer.{layer}.engram", pos)
            rows.extend(indices)
            nonempty += bool(indices)
        tables[layer] = tuple(rows), nonempty
    b.metadata.update({"attention": attention, "tables": tables})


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
                shared["kv", layer] = _segment(b, proj, "compress", a["groups"], a["groups"]*ratio)
            if candidate == layer:
                shared["candidate", layer] = _input(b, "blocks", (m, 2048))
            if idx == layer:
                qi = _linear(b, self.path + ".index_q", x, 4096, frozen=True)
                ki = _linear(b, self.path + ".index_k", x, 4096, frozen=True)
                keys = _segment(b, ki, "index_compress", a["groups"], a["groups"]*ratio)
                candidates = shared["candidate", candidate] if candidate is not None else (
                    _input(b, "complete", (a["comparisons"],)))
                shared["index", layer] = b.apply(
                    "Index", {"q": qi, "keys": keys, "candidates": candidates},
                    {"pairs": 32*a["comparisons"], "scan": 32*a["scan"], "heads": 32,
                     "width": 128, "k": 512, "layer": layer})["index"]
            index = shared["index", idx] if ratio else _input(b, "sliding", (m, 0))
            refs = {"q": q, "kv": local, "index": index, "mask": inputs["mask"],
                    "compressed": shared.get(("kv", kv))}
            pairs = (a["window"] + a["selected"])*64
            y = b.apply("SparseAttention", refs, {
                "d": 512, "heads": 64, "window": 128, "rotary": 64, "pairs": pairs,
                "compressed_pairs": a["selected"]*64, "layer": layer, "kv_rows": m+a["groups"],
            })["y"]
            groups = _view(b, y, (8*m, 4096))
            offsets = _input(b, "groups", (9,), "int64")
            grouped = _group(b, self.path + ".o1", groups, 1024, (m,)*8, offsets, "ordinary")
            return {"y": _linear(b, self.path + ".o2", _view(b, grouped, (m, 8192)), H)}


class MoE(Module):
    def build(self, b, inputs):
        x, layer, route = inputs["x"], inputs["layer"], inputs["route"]
        with b.module(self.path):
            scores = _linear(b, self.path + ".scores", x, 384)
            router = b.apply("Router", {"scores": scores, "mask": inputs["mask"]},
                             {"layer": layer, "choices": 6, "experts": 384, "statistics": True})
            rows = route.histogram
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
            return {"y": _add(b, routed, shared)}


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
        rows, nonempty = b.metadata["tables"][layer]
        with b.module(self.path):
            table = _read(b, self.path + ".table", (dict(STRUCTURE["engram"])[layer], 256), category="engram")
            ids = _input(b, "engram_ids", (len(rows),))
            values = b.apply("Embedding", {"table": table, "ids": ids}, {"indices": rows})["y"]
            summed = _segment(b, values, "ngram", x.spec.shape[0], len(rows), nonempty)
            return {"y": _add(b, x, _linear(b, self.path + ".gate", summed, H))}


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
            x = _add(b, x, self.attention.build(b, refs)["y"])
            y = self.moe.build(b, dict(refs, x=x, route=inputs["update"].routes[self.layer]))["y"]
            delta = _view(b, y, (y.spec.shape[0], 4, H), strides=(H, 0, 1))
            return {"state": _add(b, mix["next"], delta)}


class Vision(Module):
    def build(self, b, inputs):
        image, frozen = inputs["image"], inputs["frozen"]
        m = prod(image.grid)
        with b.module(self.path):
            patches = b.source("patches", TensorSpec((m, 14*14*3), b.metadata["dtype"], False))
            x = _linear(b, "vision.patch", patches, 1024, frozen)
            for i in range(32):
                with b.module(f"{self.path}.{i}"):
                    q = _linear(b, f"vision.{i}.q", x, 1024, frozen)
                    kv = _linear(b, f"vision.{i}.kv", x, 1024, frozen)
                    attn = b.apply("SparseAttention", {
                        "q": q, "kv": kv, "mask": _input(b, "visual_mask", (m,), "bool"),
                        "index": _input(b, "visual_indices", (m, m)),
                    }, {"d": 64, "heads": 16, "pairs": 16*m*m, "kv_rows": m})["y"]
                    x = _linear(b, f"vision.{i}.o", attn, 1024, frozen)
                    hidden = _linear(b, f"vision.{i}.up", x, 2816, frozen)
                    x = _linear(b, f"vision.{i}.down", hidden, 1024, frozen)
            merged = _segment(b, x, "patch_merge", len(image.merge), m)
            return {"y": _linear(b, "vision.project", merged, H)}


class FlashModel(Module):
    def __init__(self, model, workload):
        super().__init__("flash")
        self.model = model
        self.load = workload
        self.blocks = tuple(FlashBlock(i) for i in range(40))

    def build(self, b, inputs):
        update = inputs["update"]
        sources = _structure(b, self.model)
        if b.gaps:
            return {}
        _access(b, self.load, update, sources)
        images = [image for pack in update.packs for image in pack.images]
        vision = self.model.get("vision")
        if images and (not vision or "frozen" not in vision or vision.get("attention") != "full"):
            b.pending("missing_operations", "vision")
        if b.gaps:
            return {}
        m = update.tokens
        with b.module("embedding"):
            ids = _input(b, "tokens", (m,))
            table = _read(b, "input", (V, H))
            x = b.apply("Embedding", {"table": table, "ids": ids})["y"]
            for i, image in enumerate(images):
                features = Vision(f"vision.image{i}").build(
                    b, {"image": image, "frozen": vision["frozen"]})["y"]
                scatter = _segment(b, features, "patch_positions", m, len(image.positions), len(image.positions))
                x = _add(b, x, scatter)
            mask = _input(b, "valid", (m,), "bool")
            state = _view(b, x, (m, 4, H), strides=(H, 0, 1))
        shared = {}
        for block in self.blocks:
            state = block.build(b, {"state": state, "shared": shared, "update": update, "mask": mask})["state"]
        with b.module("head"):
            hidden = b.apply("Reduce", {"x": state}, {"axis": 1})["y"]
            u = b.metadata["supervised"]
            supervised = _segment(b, hidden, "supervised", u, u)
            return {"y": _linear(b, "output", supervised, V)}
