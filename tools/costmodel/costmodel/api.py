"""Prepare logical inputs and call the single native prediction loop."""

from pathlib import Path

from . import native as n
from .common.io import read
from .dsl import expand
from .hardware import HardwareCalibrator
from .native import Prediction, PredictRequest


def _sequence_lengths(specs, bindings):
    # Prefer the token axis to other modalities, independent of JSON key order.
    batched = [spec for spec in specs.values() if spec.get("batch", True)]
    shapes = [spec["shape"] for spec in batched or specs.values()]
    sequences = [shape for shape in shapes if "S" in shape]
    sizes = set()
    for shape in sequences or shapes:
        if not shape:
            continue
        batch = shape[0] if len(shape) >= 3 or shape[0] == "B" else 1
        seq = "S" if sequences else shape[max(0, len(shape) - 2)]
        sizes.add((bindings.get(batch, batch), bindings.get(seq, seq)))
    if len(sizes) != 1:
        raise ValueError("ambiguous token dimensions, specify sequence_lengths")
    batch, seq = sizes.pop()
    if type(batch) is not int or batch < 1:
        raise ValueError("expected a positive batch size")
    return [seq] * batch


def _workload(config, model, workload):
    inputs = config.get("inputs", model.input_specs if model else {})
    symbols = config.get("symbols", model.symbols if model else {})
    name = config.get("workload_id", "mock")
    items = config.get("microbatches", [{}])
    if workload is not None:
        if all(
            m.inputs and symbols.keys() <= m.symbols.keys()
            for m in workload.microbatches
        ):
            return workload
        name = workload.workload_id
        items = [
            {
                "inputs": m.inputs or inputs,
                "symbols": m.symbols,
                "sequence_lengths": list(m.sequence_lengths),
                "effective_tokens": m.effective_tokens,
            }
            for m in workload.microbatches
        ]
    batches = []
    for item in items:
        specs = item.get("inputs", inputs)
        bindings = {**symbols, **item.get("symbols", {})}
        if not specs:
            raise ValueError("missing logical inputs")
        lengths = item.get("sequence_lengths")
        if lengths is None:
            lengths = _sequence_lengths(specs, bindings)
        if any(type(x) is not int for x in lengths):
            raise ValueError("expected positive sequence lengths")
        tokens = item.get("effective_tokens", sum(lengths))
        if type(tokens) is not int:
            raise ValueError("invalid effective_tokens")
        batches.append(n.Microbatch(lengths, tokens, specs, bindings))
    return n.Workload(name, batches)


def _candidate(item, index, policy):
    if isinstance(item, n.ParallelCandidate):
        if not policy:
            return item
        item = {
            name: getattr(item, name)
            for name in (
                "candidate_id",
                "mesh",
                "policy",
                "device_by_rank",
                "stage_by_layer",
                "replica_by_microbatch",
                "estimated_bytes_by_rank",
                "estimated_step_ns",
                "rejection",
            )
        }
    options = {"mesh": item} if isinstance(item, n.Mesh) else dict(item)
    mesh = options.pop("mesh")
    if not isinstance(mesh, n.Mesh):
        mesh = n.Mesh(**mesh)
    name = options.pop("candidate_id", f"candidate-{index}")
    return n.ParallelCandidate(
        name, mesh, policy={**policy, **options.pop("policy", {})}, **options
    )


def load_request(
    source,
    config=None,
    *,
    mock=False,
    extractor=None,
    structure=None,
    hardware=None,
    calibrator=None,
    specification=None,
    measurements=(),
    workload=None,
    models=(),
    candidates=None,
    strategies=None,
    batch_size=None,
    cache=True,
) -> PredictRequest:
    """Accept Flow text/path, an expanded definition, or a bound Flow IR 2 model."""
    if not mock:
        raise RuntimeError(
            "prediction requires mock=True until rank compilation and simulation are available"
        )
    cfg = read(config) if isinstance(config, (str, Path)) else dict(config or {})
    capacity = cfg.get("batch_size", 4) if batch_size is None else batch_size
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("batch_size must be a positive integer")
    if extractor is not None:
        source = extractor.extract(source, structure or {})
    if isinstance(source, Path):
        source = (
            source.read_text(encoding="utf8")
            if source.suffix == ".flow"
            else read(source)
        )

    training = cfg.get("training", {})
    goal_keys = n.GradientTargets().portable().keys()
    goals = (
        n.GradientTargets.from_training(training)
        if goal_keys & training.keys()
        else None
    )
    if isinstance(source, dict) and source.get("schema") == "flow.model.2":
        source = n.load(source, goals, cache)
    if isinstance(source, n.ModelIR):
        models, source = (source, *models), None
    first = models[0] if models else None
    arguments = cfg.get("arguments", first.arguments if first else {})
    goals = goals or (first.goals if first else n.GradientTargets())
    program = expand(source, arguments) if isinstance(source, str) else source
    if program is None and not models:
        raise ValueError("missing Flow definition or ModelIR")
    workload = _workload(cfg, first, workload)
    if hardware is None:
        if specification is None:
            devices = [n.Device(f"mock-{i}", None, 0, 0, {}, 0) for i in range(2)]
            specification = n.HardwareModel(devices, [], mock=True)
        hardware = (calibrator or HardwareCalibrator()).calibrate(
            specification, measurements
        )

    if candidates is None:
        candidates = cfg.get(
            "candidates",
            [
                {"candidate_id": "tp2", "mesh": {"tp": 2}},
                {"candidate_id": "tp2-sp", "mesh": {"tp": 2, "sp": True}},
            ],
        )
    policy = {k: v for k, v in training.items() if k not in goal_keys}
    if isinstance(candidates, (str, bytes, dict)):
        raise TypeError("candidates must be a sequence of candidates")
    space = [_candidate(item, i, policy) for i, item in enumerate(candidates)]
    if strategies is None:
        strategies = cfg.get("strategies", ["mock-a", "mock-b"])
    if isinstance(strategies, (str, bytes, dict)):
        raise TypeError("strategies must be a sequence of strategies")
    selected = [n.MockStrategy(s) if isinstance(s, str) else s for s in strategies]
    return PredictRequest(
        program,
        arguments,
        goals,
        models,
        workload,
        hardware,
        space,
        selected,
        capacity,
        cache,
    )


class CostModel:
    def __init__(self, *, mock=False, **backends):
        if not mock:
            raise RuntimeError("only CostModel.mock() is available")
        self._driver = n.CostModel.mock(**backends)

    @classmethod
    def mock(cls, **backends):
        return cls(mock=True, **backends)

    def predict(self, request) -> Prediction:
        if isinstance(request, Path):
            request = load_request(request.with_suffix(".flow"), request, mock=True)
        return self._driver.predict(request)
