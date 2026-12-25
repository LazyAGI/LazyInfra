"""Built-in network declarations. Custom Modules bypass this configuration adapter."""
from ...common.contracts import Failure, InputError
from .flash import FlashModel
from .projection import ProjectionModel

_MODELS = {"flash": FlashModel, "projection": ProjectionModel, "F5": ProjectionModel}


def declared(spec):
    kind = spec.get("kind")
    factory = _MODELS.get(kind)
    unknown = set(spec) - {"kind", "layers", "source_version"}
    if factory is FlashModel:
        unknown -= {"structure", "engram_trainable", "index_projection", "engram_projection",
                    "vision_enabled", "vision_frozen", "prediction", "tie_embeddings", "shared", "vision"}
        if "vision" in spec:
            vision = spec.pop("vision")
            if set(vision) != {"attention", "frozen"} or vision["attention"] != "full":
                return Failure("PENDING", "missing_semantics", "vision")
            if {"vision_enabled", "vision_frozen"} & spec.keys():
                raise InputError("conflict", "model.vision")
            spec.update(vision_enabled=True, vision_frozen=vision["frozen"])
    else:
        unknown -= {"width", "dx", "tensors"}
        for layer in spec.get("layers", ()):
            unknown.update(set(layer) - {"weight", "width", "transpose", "frozen", "group",
                                         "norm", "freeze_norm", "epsilon"})
        if kind == "F5":
            spec.update(width=3, dx=True, layers=({"weight": "W", "width": 5, "transpose": True},))
    if unknown:
        raise InputError("structure", "model", sorted(unknown))
    if not factory or factory is ProjectionModel and not spec.get("layers"):
        return Failure("PENDING", "missing_semantics", "model", required=kind)
    return factory(spec)
