"""Structural intake for two-branch diffusion/language decoders.

Only architecture metadata is needed. Branch extents are symbolic until
a packed batch and a parallel layout are bound by the planner.
"""

from ..common.contracts import check
from .builder import GraphBuilder
from .graph import Extent, ParameterRef, TensorSpec, TrainingGraph


def trace_modalities(config):
    text, vision = config["llm_config"], config["vision_config"]
    width, inner = text["hidden_size"], text["intermediate_size"]
    heads, kv, dim = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    patch, channels = vision["patch_size"], vision["num_channels"]
    merge = round(1 / config["downsample_ratio"])
    check(merge * config["downsample_ratio"] == 1 and merge > 0, "invalid patch merge")
    check(width == vision["llm_hidden_size"] and dim % 2 == 0 and heads % kv == 0, "invalid heads")
    check(not text["attention_bias"] and text["hidden_act"] == "silu", "unsupported decoder")
    check(
        config["fm_head_layers"] == 2
        and config["fm_head_mlp_ratio"] == 1
        and not config["use_pixel_head"]
        and not config["use_adaLN"]
        and config["add_noise_scale_embedding"]
        and not config["extra_num_layers_post"]
        and not config["tie_word_embeddings"],
        "unsupported output head",
    )
    graph = GraphBuilder()
    graph.structural = True
    vocab = text["vocab_size"]
    branch_rows = {"text": Extent("understanding"), "image": Extent("generation")}

    def weight(name, shape):
        return graph.parameter(ParameterRef(name, shape))

    def node(op, name, inputs, rows, columns, **attrs):
        return graph.append(op, inputs, attrs, {"y": TensorSpec((rows, columns))}, module=name)["y"]

    def linear(name, value, columns, bias=False):
        rows, size = value.spec.shape
        ports = {"x": value, "weight": weight(name + ".weight", (columns, size))}
        if bias:
            ports["bias"] = weight(name + ".bias", (columns,))
        return node("Linear", name, ports, rows, columns)

    def norm(name, value, size):
        return node(
            "RMSNorm",
            name,
            {"x": value, "weight": weight(name + ".weight", (size,))},
            *value.spec.shape,
            normalized=size,
        )

    def vision_path(name, rows, image):
        size = vision["hidden_size"]
        x = graph.source(name + ".pixels", TensorSpec((rows * merge**2, channels * patch**2)))
        for suffix, out, depth, side in (
            ("patch_embedding", size, channels, patch),
            ("dense_embedding", width, size, merge),
        ):
            module = name + ".embeddings." + suffix
            x = node(
                "PatchProjection",
                module,
                {
                    "x": x,
                    "weight": weight(module + ".weight", (out, depth, side, side)),
                    "bias": weight(module + ".bias", (out,)),
                },
                rows if suffix == "dense_embedding" else rows * merge**2,
                out,
                image=image,
            )
        return x

    text_rows = branch_rows["text"]
    prefix = "language_model.model."
    packed = Extent("tokens")
    ids = graph.source("ids", TensorSpec((packed,), "int64", False))
    embedded = node(
        "Embedding",
        prefix + "embed_tokens",
        {"ids": ids, "weight": weight(prefix + "embed_tokens.weight", (vocab, width))},
        packed,
        width,
    )
    vision_tokens = vision_path("vision_model", Extent("vision"), False)
    understanding = node(
        "VisualMerge", "understanding", {"x": embedded, "images": vision_tokens}, text_rows, width
    )
    rows = branch_rows["image"]
    generation = vision_path("fm_modules.vision_model_mot_gen", rows, True)
    for attribute in ("timestep_embedder", "noise_scale_embedder"):
        module = "fm_modules." + attribute + ".mlp."
        encoded = graph.source(
            attribute, TensorSpec((Extent("condition_rows"), config.get("frequency_size", 256)))
        )
        hidden = linear(module + "0", encoded, width, True)
        act = node("SiLU", module + "1", {"x": hidden}, *hidden.spec.shape)
        cond = linear(module + "2", act, width, True)
        generation = node("Condition", attribute, {"x": generation, "condition": cond}, rows, width)

    states = {"text": understanding, "image": generation}
    suffixes = {"text": "", "image": "_mot_gen"}
    for layer in range(text["num_hidden_layers"]):
        base = f"{prefix}layers.{layer}."
        projections = {}
        for branch, suffix in suffixes.items():
            x = norm(base + "input_layernorm" + suffix, states[branch], width)
            for port, count in (("q", heads), ("k", kv), ("v", kv)):
                module = base + "self_attn." + port
                v = linear(module + "_proj" + suffix, x, count * dim)
                if port != "v":
                    parts = {
                        k: weight(module + "_norm" + k + suffix + ".weight", (dim // 2,))
                        for k in ("", "_hw")
                    }
                    v = node(
                        "SpatialQKNorm",
                        module + "_norm" + suffix,
                        {"x": v, "time": parts[""], "spatial": parts["_hw"]},
                        *v.spec.shape,
                    )
                projections[branch + "_" + port] = v
        values = graph.append(
            "JointAttention",
            projections,
            {"heads": heads, "kv_heads": kv, "width": dim},
            {key: TensorSpec((n, heads * dim)) for key, n in branch_rows.items()},
            module=base + "self_attn",
        )
        for branch, suffix in suffixes.items():
            rows = branch_rows[branch]
            attn = linear(base + "self_attn.o_proj" + suffix, values[branch], width)
            skip = node(
                "Add", base + "attn_residual" + suffix, {"x": states[branch], "y": attn}, rows, width
            )
            x = norm(base + "post_attention_layernorm" + suffix, skip, width)
            module = base + "mlp" + suffix + "."
            gate = linear(module + "gate_proj", x, inner)
            up = linear(module + "up_proj", x, inner)
            mixed = node("SwiGLU", module + "activation", {"gate": gate, "up": up}, rows, inner)
            down = linear(module + "down_proj", mixed, width)
            states[branch] = node(
                "Add", base + "mlp_residual" + suffix, {"x": skip, "y": down}, rows, width
            )

    tokens = norm(prefix + "norm", states["text"], width)
    vision = norm(prefix + "norm_mot_gen", states["image"], width)
    # The unmasked output projection receives the complete restored sequence,
    # even when the labels of all generated pixels are ignored by the loss.
    restored = node("MergeBranches", "output_sequence", {"text": tokens, "image": vision}, packed, width)
    logits = linear("language_model.lm_head", restored, vocab)
    hidden = linear("fm_modules.fm_head.0", vision, width, True)
    hidden = node("SiLU", "fm_modules.fm_head.1", {"x": hidden}, *hidden.spec.shape)
    velocity = linear("fm_modules.fm_head.2", hidden, channels * (patch * merge) ** 2, True)
    objective = node("MixedLoss", "objective", {"logits": logits, "velocity": velocity}, 1, 1)
    return TrainingGraph.trace(graph.calls, graph.parameters, graph.aliases, objective.value_id)
