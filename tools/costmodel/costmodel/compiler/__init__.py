"""Bind Flow IR to the specified mesh and compute local work."""

from costmodel.compiler.analysis import backward_reads, saved_capacity
from costmodel.compiler.lowering import compile_model
from costmodel.ir import GradientTargets, ModelIR, differentiate
from costmodel.ir.contracts import require


def distribute(model, mesh, training=None):
    """Accept a joint graph or bind the gradient targets of a portable Flow IR 2 file."""
    training = dict(training or {})
    if not isinstance(model, ModelIR):
        goals = model.get("autograd", {}).get("goals", {})
        model = differentiate(model, GradientTargets.from_training(goals | training))
    else:
        require(
            GradientTargets.from_training(vars(model.goals) | training) == model.goals,
            "gradient targets changed, rebuild the logical graph",
        )
    defaults = GradientTargets()
    for name, values in vars(model.goals).items():
        if values != getattr(defaults, name):
            training.setdefault(name, list(values))
    ir = compile_model(model, mesh, training)
    saved = backward_reads(ir)
    ir["backward_reads"] = saved
    ir["summary"]["saved_candidate_bytes"] = saved_capacity(ir, saved)
    return ir
