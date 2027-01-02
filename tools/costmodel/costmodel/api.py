"""Prepare logical inputs and call the single native prediction loop."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from inspect import signature
from pathlib import Path
from sys import maxsize
from time import monotonic_ns
from types import MappingProxyType

from . import extraction
from . import native as n
from .common.config import read_config, read_text
from .common.io import read
from .common.snapshot import ValueBudget, inspect_values, snapshot, snapshot_arguments
from .dsl import expand
from .hardware import HardwareCalibrator
from .native import Prediction, PredictRequest

_MAXIMUM = (1 << 64) - 1
_EMPTY = MappingProxyType({})
_MISSING = object()
_BACKENDS = {"planner", "compiler", "scheduler", "simulator", "make_evaluator"}


class _Assembly:
    def __init__(self, budget, cache):
        self.budget = budget
        self.cache = cache
        self.evidence = None
        self.stage_ns = {}
        self.calls = {}
        self.hits = {}
        self.misses = {}

    @contextmanager
    def stage(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1
        start = monotonic_ns()

        def progress(state):
            n._progress(
                name,
                state,
                self.calls[name],
                self.cache,
                self.hits.get(name, 0),
                self.misses.get(name, 0),
            )

        progress("start")
        try:
            yield
        except BaseException:
            progress("error")
            raise
        else:
            progress("done")
        finally:
            self.stage_ns[name] = self.stage_ns.get(name, 0) + monotonic_ns() - start

    def check_widths(self, i, specs, symbols):
        if self.evidence is None:
            return
        for name, port in self.evidence.ports.items():
            if port.width is None:
                continue
            spec = specs.get(name)
            shape = spec.get("shape") if isinstance(spec, Mapping) else None
            if not shape or symbols.get(shape[-1], shape[-1]) != port.width:
                raise ValueError(
                    f"microbatch {i} @{name} expected width {port.width} "
                    f"at {port.declaration} from {port.use} {port.constructor}"
                )


def _workload(config, model, workload, resolver=None, ctx=None):
    inputs = config.get("inputs", _MISSING)
    symbols = config.get("symbols", _MISSING)
    if inputs is _MISSING:
        inputs = model.input_specs if model else {}
    if symbols is _MISSING:
        symbols = model.symbols if model else {}
    if not isinstance(inputs, Mapping) or not isinstance(symbols, Mapping):
        raise TypeError("inputs and symbols must be mappings")
    if workload is not None and resolver:
        workload = resolver.complete(workload, inputs, symbols)
        ctx.calls.update(resolver.reads)
        if ctx.evidence is not None:
            for i, batch in enumerate(workload.microbatches):
                ctx.check_widths(i, batch.inputs, batch.symbols)
        return workload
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
                "sequence_lengths": m.sequence_lengths,
                "effective_tokens": m.effective_tokens,
                "format": m.format,
            }
            for m in workload.microbatches
        ]
    rows = []
    step_tokens = slots = 0
    copied_lengths = set()
    walks = copies = 0
    for i, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise TypeError(f"microbatch {i} must be a mapping")
        specs = item.get("inputs", inputs)
        bindings = {**symbols, **item.get("symbols", {})}
        if not isinstance(specs, Mapping) or not specs:
            raise ValueError(f"microbatch {i} missing logical inputs")
        if ctx:
            ctx.check_widths(i, specs, bindings)
        fmt = item.get("format", config.get("format", "Padded"))
        if fmt not in ("Padded", "Packed"):
            raise ValueError(f"microbatch {i} unknown microbatch format {fmt}")
        lengths = item.get("sequence_lengths", config.get("sequence_lengths"))
        if lengths is None:
            size = (
                resolver.check(specs, bindings, None, i)
                if resolver
                else n._request_token_capacity(specs, bindings)
            )
            if size is None:
                raise ValueError(
                    "ambiguous token dimensions, specify batch_axis and sequence_axis or sequence_lengths"
                )
            count, length = size
            if not count or not length:
                raise ValueError("expected positive batch and sequence sizes")
            total = count * length
        else:
            if not lengths or any(
                type(x) is not int or not 1 <= x <= _MAXIMUM for x in lengths
            ):
                raise ValueError(f"microbatch {i} expected positive sequence lengths")
            count, length = len(lengths), max(lengths)
            if resolver:
                resolver.check(specs, bindings, (count, length), i, fmt == "Packed")
            total = sum(lengths)
            if ctx:
                # Validation, maximum and total each traverse the length table.
                walks += 3 * count
                # A configuration snapshot preserves aliases.
                if id(lengths) not in copied_lengths:
                    copies += count
                    copied_lengths.add(id(lengths))
        tokens = item.get("effective_tokens", config.get("effective_tokens", total))
        if type(tokens) is not int or not 0 <= tokens <= _MAXIMUM or total > _MAXIMUM:
            raise ValueError(f"microbatch {i} invalid effective_tokens or total length")
        if fmt == "Padded" and tokens > total:
            raise ValueError(f"microbatch {i} invalid effective_tokens for sequence lengths")
        step_tokens += tokens
        slots += count
        if step_tokens > _MAXIMUM or slots > maxsize // 8:
            raise ValueError(f"microbatch {i} length or token count overflow")
        rows.append((lengths, length, count, tokens, specs, bindings, fmt))

    # Reserve all batches before allocating the first repeated-length list.
    def build():
        batches = [
            n.Microbatch(
                lengths if lengths is not None else [length] * count,
                tokens,
                specs,
                bindings,
                fmt,
            )
            for lengths, length, count, tokens, specs, bindings, fmt in rows
        ]
        result = n.Workload(name, batches)
        if ctx:
            # Each native Microbatch owns its lengths, then Workload copies it.
            ctx.calls["length_reads.assemble.walk"] = walks
            ctx.calls["length_reads.assemble.copy"] = copies + 2 * slots
        return result

    storage = n._hold(8 * slots + 128 * len(rows))
    try:
        return n._convert_reserved(24 * slots + 512 * len(rows), build)
    finally:
        del storage


def _fields(item, budget=None):
    if isinstance(item, n.Mesh):
        return {"mesh": item}
    if isinstance(item, n.ParallelCandidate):
        # Subclasses can supply mutable Python properties. Snapshot those
        # fields before an iterator can change them on the next pull.
        row = {
            key: getattr(item, key)
            for key in (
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
    else:
        if not isinstance(item, Mapping):
            raise TypeError(
                "candidates must contain a Mesh, ParallelCandidate or mapping"
            )
        if budget:
            budget.retain(128 * len(item))
        row = dict(item)
    if budget:
        values = {
            k: v
            for k, v in row.items()
            if k != "estimated_step_ns" and not (k == "mesh" and isinstance(v, n.Mesh))
        }
        row.update(snapshot(values, budget))
    return row


def _space(items, policy, budget=None):
    if isinstance(items, (str, bytes)):
        raise TypeError("candidates must be a sequence of candidates")
    if isinstance(items, (n.Mesh, n.ParallelCandidate, dict)):
        items = [items]
    storage = budget or ValueBudget()
    rows = []
    reserved = 0
    for i, item in enumerate(items):
        # Reserve row headers, list growth, generated names and the ID set
        # in small blocks. Never ask a one-shot iterator for its length.
        if i == reserved:
            count = 32
            if type(items) in (list, tuple):
                count = max(1, min(count, len(items) - i))
            storage.retain(count * 1024)
            reserved += count
        rows.append(
            item if type(item) is n.ParallelCandidate else _fields(item, budget)
        )

    used = set()
    for i, row in enumerate(rows):
        if type(row) is n.ParallelCandidate:
            key, rows[i] = n._native_candidate(row, policy, storage)
        else:
            key = row.get("candidate_id")
        if key is not None:
            if type(key) is not str or not key or key in used:
                raise ValueError("empty or duplicate candidate id")
            used.add(key)
    cursor = 0
    # Only the current mapping carries a merged dictionary before its native
    # record replaces it. Reuse the space for the default fields.
    if policy:
        storage.retain(128 * len(policy))
    for i, row in enumerate(rows):
        if type(row) is n.ParallelCandidate:
            continue
        if row.get("candidate_id") is None:
            cursor = max(i, cursor)
            while f"candidate-{cursor}" in used:
                cursor += 1
            row["candidate_id"] = f"candidate-{cursor}"
            cursor += 1
        if not isinstance(row["mesh"], n.Mesh):
            row["mesh"] = n.Mesh(**row["mesh"])
        row["policy"] = {**policy, **row.get("policy", {})}
        rows[i] = n.ParallelCandidate(**row)
    return rows


def _strategies(items, real, budget=None):
    if isinstance(items, n.ScheduleStrategy):
        items = [items]
    if items is None or isinstance(items, (str, bytes, Mapping)):
        raise TypeError("strategies must be a sequence of strategies")
    storage = budget or ValueBudget()
    result = []
    for i, item in enumerate(items):
        if i % 64 == 0:
            # References in the selected list and its growing backing array.
            storage.retain(64 * 32)
        if real and (
            not isinstance(item, n.ScheduleStrategy) or isinstance(item, n.MockStrategy)
        ):
            raise TypeError("strategies must contain real schedule strategies")
        result.append(n.MockStrategy(item) if isinstance(item, str) else item)
    return result


def _capacity(config, batch_size):
    capacity = config.get("batch_size", 4) if batch_size is None else batch_size
    if type(capacity) is not int or not 1 <= capacity <= _MAXIMUM:
        raise ValueError("batch_size must be a positive integer")
    return capacity


def _training(config):
    training = config.get("training", {})
    goal_keys = n.GradientTargets().portable().keys()
    goals = (
        n.GradientTargets.from_training(training)
        if goal_keys & training.keys()
        else None
    )
    policy = {k: v for k, v in training.items() if k not in goal_keys}
    return goals, policy


def _definition(source, config, models, cache, goals, ctx=None):
    prepared = None
    if isinstance(source, dict) and source.get("schema") == "flow.model.2":

        def load():
            return n.load(source, None if "autograd" in source else goals, cache)

        if ctx:
            with ctx.stage("load_model"):
                size = inspect_values(source, ctx.budget).total.copy_bytes
                prepared = source = n._convert_reserved(size, load)
        else:
            prepared = source = load()
    if isinstance(source, n.ModelIR):
        models, source = (source, *models), None
    first = models[0] if models else None
    if "arguments" in config:
        arguments = config["arguments"]
    elif first and ctx:
        arguments = n._model_arguments(first, ctx.budget)
    else:
        arguments = first.arguments if first else {}
    goals = goals or (first.goals if first else n.GradientTargets())
    if ctx:
        if ctx.evidence is not None:
            if not isinstance(arguments, Mapping) or arguments:
                raise ValueError("extracted Flow requires empty arguments")
            arguments = _EMPTY
        else:
            arguments = snapshot_arguments(arguments, ctx.budget)
    program = source
    if isinstance(source, str):
        if ctx:
            prior = ctx.evidence.counts if ctx.evidence is not None else None
            with ctx.stage("preflight"):
                counts = extraction._preflight.preflight(
                    source, arguments, ctx.budget, prior
                )
                ctx.expansion_storage = ctx.budget.reserve(counts.bytes)
        stage = ctx.stage("expand") if ctx else nullcontext()
        workspace = (
            extraction._preflight.workspace(ctx.expansion_storage)
            if ctx
            else nullcontext()
        )
        with stage, workspace:
            program = expand(source, arguments)
    if program is None and not models:
        raise ValueError("missing Flow definition or ModelIR")
    return program, arguments, goals, models, prepared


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
    if mock is not True:
        raise RuntimeError("prediction requires explicit mock=True")
    cfg = read(config) if isinstance(config, (str, Path)) else dict(config or {})
    capacity = _capacity(cfg, batch_size)
    if extractor is not None:
        if (
            not cache
            and type(extractor) is extraction.ModelExtractor
            and extractor.flow is None
            and hasattr(extractor, "_extract")
        ):
            budget = extraction._preflight.Budget()
            source = extractor._extract(source, structure or {}, budget, cache).text
        else:
            source = extractor.extract(source, structure or {})
    if isinstance(source, Path):
        source = (
            source.read_text(encoding="utf8")
            if source.suffix == ".flow"
            else read(source)
        )
    goals, policy = _training(cfg)
    program, arguments, goals, models, prepared = _definition(
        source, cfg, models, cache, goals
    )
    workload = _workload(cfg, models[0] if models else None, workload)
    if hardware is None:
        if specification is None:
            devices = [n.Device(f"mock-{i}", None, 0, 0, {}, 0) for i in range(2)]
            specification = n.HardwareModel(devices, [], mock=True)
        if calibrator is None:
            calibrator = HardwareCalibrator()
        hardware = calibrator.calibrate(specification, measurements)
    if candidates is None:
        candidates = cfg.get(
            "candidates",
            [
                {"candidate_id": "tp2", "mesh": {"tp": 2}},
                {"candidate_id": "tp2-sp", "mesh": {"tp": 2, "sp": True}},
            ],
        )
    if strategies is None:
        strategies = cfg.get("strategies", ["mock-a", "mock-b"])
    return PredictRequest(
        program,
        arguments,
        goals,
        models,
        workload,
        hardware,
        _space(candidates, policy),
        _strategies(strategies, False),
        capacity,
        cache,
        prepared,
    )


def _real_source(source, options, ctx):
    extractor = options["extractor"]
    if extractor is not None or (isinstance(source, Path) and source.suffix == ".py"):
        designated = getattr(extraction, "_real", None)
        if not isinstance(source, Path) or designated is None:
            raise TypeError("source extraction requires a path and the real extractor")
        if extractor is not None and extractor is not designated:
            raise TypeError("unknown or sample extractor")
        structure = options["structure"]
        if structure is None:
            structure = _EMPTY
        if not isinstance(structure, Mapping):
            raise TypeError("structure must be a mapping")
        with ctx.stage("extract"):
            ctx.evidence = designated._extract(
                source, structure, ctx.budget, options["cache"]
            )
            state = ctx.evidence.cache_state
            ctx.hits["extract"] = int(state == "hit")
            ctx.misses["extract"] = int(state == "miss")
        return ctx.evidence.text
    if isinstance(source, Path):
        if source.suffix == ".flow":
            return read_text(source, ctx.budget)
        source = read_config(source, ctx.budget)
    if isinstance(source, Mapping):
        source = snapshot(source, ctx.budget)
    if source is not None and not isinstance(source, (str, dict, n.ModelIR)):
        raise TypeError("expected Flow, an expanded definition or ModelIR")
    return source


def _real_hardware(options, ctx):
    from . import hardware as calibration

    hardware = options["hardware"]
    resolve = getattr(calibration, "_real_hardware", None)
    if hardware is not None:
        ctx.calls["calibrate.skipped.explicit_hardware"] = 1
        n._progress("calibrate", "skipped.explicit_hardware", 0, ctx.cache, 0, 0)
    if resolve is None:
        if not isinstance(hardware, n.HardwareModel) or hardware.mock:
            raise ValueError("real prediction requires non-mock hardware")
        return hardware
    with ctx.stage("calibrate") if hardware is None else nullcontext():
        return resolve(
            hardware,
            options["specification"],
            options["measurements"],
            options["calibrator"],
            cache=ctx.cache,
        )


def _assemble(source, config, options, constraints):
    preflight = getattr(extraction, "_preflight", None)
    cache = options["cache"]
    if type(cache) is not bool:
        raise TypeError("cache must be a boolean")
    ctx = _Assembly(preflight.Budget() if preflight else ValueBudget(), cache)
    with ctx.stage("read"):
        if isinstance(config, (str, Path)):
            if source is None and not options["models"]:
                source = Path(config).with_suffix(".flow")
            config = read_config(config, ctx.budget)
        if config is None:
            config = {}
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping or a path")
        cfg = {}
        for key, value in config.items():
            if not isinstance(key, str) or key in cfg:
                raise ValueError(f"invalid or duplicate configuration key {key!r}")
            if key not in ("arguments", "candidates", "strategies"):
                value = snapshot(value, ctx.budget)
            cfg[key] = value
        capacity = _capacity(cfg, options["batch_size"])
        candidates = options["candidates"]
        if candidates is None:
            candidates = cfg.get("candidates")
        if (candidates is None) == (constraints is None):
            raise ValueError("provide exactly one of candidates and constraints")
        strategies = options["strategies"]
        if strategies is None:
            strategies = cfg.get("strategies")
        goals, ctx.policy = _training(cfg)
        # Freeze ordinary selections before extraction, model iteration or
        # calibration can change them. Iterators keep their first-use timing.
        if candidates is not None and not isinstance(candidates, Iterator):
            candidates = _space(candidates, ctx.policy, ctx.budget)
        if not isinstance(strategies, Iterator):
            strategies = _strategies(strategies, True, ctx.budget)
        source = _real_source(source, options, ctx)
    if isinstance(source, str) and preflight is None:
        raise RuntimeError("Flow expansion preflight is unavailable")
    program, arguments, goals, models, prepared = _definition(
        source, cfg, tuple(options["models"]), cache, goals, ctx
    )
    with ctx.stage("inputs"):
        # The JSON binding copies shared Python subtrees once per occurrence.
        program_bytes = inspect_values(program, ctx.budget).total.copy_bytes
        ctx.resolver = n._convert_reserved(
            program_bytes, lambda value=program: n._input_resolver(value, models)
        )
        # The resolver owns the one native conversion and transfers it to
        # PredictRequest. Nothing in Python needs the expanded program now.
        del program
        if isinstance(source, str):
            del ctx.expansion_storage
        workload = _workload(
            cfg, models[0] if models else None, options["workload"], ctx.resolver, ctx
        )
    hardware = _real_hardware(options, ctx)
    with ctx.stage("assemble"):
        if isinstance(candidates, Iterator):
            candidates = _space(candidates, ctx.policy, ctx.budget)
        if isinstance(strategies, Iterator):
            strategies = _strategies(strategies, True, ctx.budget)

        def bind():
            return ctx.resolver.bind(
                dict(arguments) if arguments is _EMPTY else arguments,
                goals,
                models,
                workload,
                hardware,
                [] if candidates is None else candidates,
                strategies,
                capacity,
                cache,
                prepared,
            )

        argument_bytes = inspect_values(arguments, ctx.budget).total.copy_bytes
        ctx.request = n._convert_reserved(argument_bytes, bind)
    return ctx


_DEFAULTS = {
    key: param.default
    for key, param in signature(load_request).parameters.items()
    if param.kind == param.KEYWORD_ONLY and key != "mock"
}


def _predict_real(
    source, config=None, *, constraints=None, backends=None, **inputs
) -> Prediction:
    """Assemble and consume a real prediction in a single request boundary."""
    if isinstance(source, PredictRequest):
        raise TypeError("real prediction requires a source")
    if backends is None:
        backends = {}
    if not isinstance(backends, dict) or backends.keys() - _BACKENDS:
        raise TypeError("unknown prediction backend")
    unknown = inputs.keys() - _DEFAULTS.keys()
    if unknown:
        raise TypeError(f"unexpected prediction options {sorted(unknown)}")
    from .supervision import execute

    return execute(
        lambda: n._predict_real(
            source, config, {**_DEFAULTS, **inputs}, backends, constraints
        ),
        source=source,
        config=config,
    )


class CostModel:
    def __init__(self, *, mock=False, **backends):
        if mock is not True:
            raise RuntimeError("only CostModel.mock() is available")
        self._driver = n.CostModel.mock(**backends)

    @classmethod
    def mock(cls, **backends):
        return cls(mock=True, **backends)

    def predict(self, request) -> Prediction:
        from .supervision import execute

        def predict():
            if isinstance(request, Path):
                return n._request_boundary(
                    lambda: self._driver.predict(
                        load_request(request.with_suffix(".flow"), request, mock=True)
                    )
                )
            return self._driver.predict(request)

        return execute(predict, config=request)
