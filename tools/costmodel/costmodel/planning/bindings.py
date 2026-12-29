"""Bind a sealed logical graph to an update at the entrance to planning."""
from dataclasses import replace

from ..common.contracts import validate
from ..model.builder import GraphBuilder
from ..model.graph import ExecutionGraph
from ..model.model import (_bind, _bind_states, _check_bound, _declared_rows, row_sources,
                           symbolic_rows, tile_axes)
from ..model.placement import place
from ..model.workload import CountedUpdate, packed_counts, wave_shapes


def bind_execution(analyzer, bundle, task, workload):
    if not isinstance(workload.sequences[0].updates[0], CountedUpdate):
        return analyzer._bind_loaded(bundle, task, workload)
    template = ExecutionGraph(**bundle.graph.__getstate__())
    training = task["placement"]
    update = workload.sequences[0].updates[0]
    replicas = training["world_size"] // training["pp"]
    common = dict(sequence=0, attempt=0, version=0, replicas=replicas)
    if "row_block" in training:
        for group in template.metadata.get("shared_storage", ()):
            validate(all(template.parameters[name].frozen for name in group), "alias", "parameters", group)
        # A row template describes one sequence. Bind every port, saved
        # alias and work expression before counting physical invocations.
        bindings = {"tokens": workload.length, "length": workload.length}
        bundle.guard(bindings)
        if symbolic_rows(template):
            template = _bind(template, bindings)
            for node in template.calls:
                _check_bound(analyzer.registry, node, node.inputs, node.attrs)
        physical = training["dp"] * training["wave_count"]
        meta = dict(template.metadata, **common, tokens=workload.length * physical, effective_tokens=update.tokens,
                    effective_flops=template.effective_flops * physical, placement={})
        if axes := tile_axes(template):
            meta["tile_axes"] = axes
        if "tensors" not in meta:
            return replace(template, metadata=meta)
        state = GraphBuilder(analyzer.registry)
        state.calls, state.refs, state.metadata = list(template.calls), template.values.refs, meta
        if meta.get("mutations"):
            state.pending("row_state", "row_block", "invocation state commits and replay")
        else:
            _bind_states(state)
            declared = _declared_rows(bundle)
            for vid, name in row_sources(template):
                role = declared.get(name)
                if role != (0, "tokens"):
                    state.pending("row_layout", f"row_block.{name}", "tokens on axis 0")
                meta.setdefault("row_inputs", {})[vid] = role
        return replace(template, calls=state.calls, metadata=meta, gaps=(*template.gaps, *state.gaps))
    shapes = tuple(wave_shapes(workload, training))
    indexes = {shape: i for i, shape in enumerate(dict.fromkeys(shapes))}
    counts = [packed_counts(shape, workload, training, template, task["policy"]) for shape in indexes]
    algorithm = task["optimizer"]
    if algorithm == "muon":
        algorithm = dict(kind=algorithm, iterations=task["policy"]["muon_steps"])
    graphs = []
    for bindings in counts:
        b = GraphBuilder(analyzer.registry)
        b.metadata.update(bindings, dtype="BF16", **common)
        analyzer._instantiate(b, template, update, algorithm if algorithm != "adamw" else "elementwise", {})
        place(b, task, template, counts)
        graphs.append(b.freeze(ExecutionGraph))
    waves = tuple(indexes[shape] for shape in shapes)
    total = sum(graphs[i].effective_flops * replicas + graphs[i].metadata.get("group_flops", 0)
                for i in waves)
    tokens = sum(shape[0] for shape in shapes) * replicas
    meta = dict(graphs[0].metadata, waves=waves, variants=tuple(graphs[1:]), global_tokens=tokens,
                effective_tokens=update.tokens, effective_flops=total)
    return replace(graphs[0], metadata=meta)
