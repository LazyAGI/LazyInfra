"""One synchronous native entry per verified plan and batch of independent sequences."""
from collections.abc import Mapping
from dataclasses import replace
import os
from time import perf_counter_ns

import _lazyinfra_costmodel as native

from ..common.contracts import Failure, Fields, digest, uint64, validate_fields
from ..planning.columns import MemoryLimit, budget_options, holding
from ..planning.executable import PlanVerifier
from .services import Services, ERRORS, failure
from .run_record import Change, ReplaySequence, RunRecord, StopRun
from . import simulator as runtime


def failed(simulator, plan, sequence, failure):
    if failure.work is None and hasattr(plan, "base"):
        failure = replace(failure, work=plan.base.work)
    fingerprint = digest(plan) if isinstance(plan, Failure) else plan.fingerprint
    source = getattr(plan, "source", "synthetic")
    if not simulator.machine or getattr(simulator.performance, "source", "synthetic") == "synthetic":
        source = "synthetic"
    event = Change(0, 0, "failure", None, Fields(dict(failure=failure, waiting={})))
    tracked = getattr(sequence.limits, "host_bytes", None) is not None
    stats = dict(events=0, resident=0, host_bytes=0 if tracked else None,
                 sequence_key=digest(sequence), host={}, updates=0, limits=sequence.limits)
    return RunRecord(fingerprint, sequence.index, source, (event,), {}, (), {}, {}, stats, 0, failure)


def prepare(simulator, plan, sequence, stop_at, recording):
    packed = plan.base.packed is not None
    if stop_at is not None and not callable(stop_at):
        raise TypeError("stop_at must be callable")
    if problem := sequence.check():
        return problem
    bindings = any(update.get("bindings") for update in sequence.updates)
    config = plan.fingerprint
    if not plan.terminals:
        return Failure("PENDING", "terminals", "plan")
    theory = bool(simulator.performance and simulator.performance.mode == "theory")
    frames = sequence.cycles * len(sequence.updates)
    options = native.run_options(packed, simulator.compact, bindings, frames,
                                 sequence.drain, theory, budget_options(not packed))
    if recording is not None:
        validate_fields(recording, "recording", optional=("detail", "journal", "destination"), flags=("detail",))
        # The legacy row-only journal cannot identify outputs across frames.
        if options["window"]:
            options.update(window=False, empty_boundary=False, summary=False, journal="extended")
        options.update(recording)
        if (options["journal"] not in ("none", "legacy", "extended")
                or options["destination"] not in ("memory", "mapped")):
            raise ValueError("invalid journal mode or destination")
        if options["journal"] == "legacy" and not options["empty_boundary"]:
            raise ValueError("legacy journal needs the original single-frame row order")
        if not options["detail"] and options["journal"] == "none":
            options["journal"] = "extended"
    # A complete log may span many more events than there are plan rows.
    if options["detail"] and frames * len(plan.base.columns.rank) >= 256:
        options["destination"] = (recording or {}).get("destination", "mapped")
    with holding("simulation.prepare", 4096 * min(256, len(plan.base.columns.rank)), ordinary=not packed):
        return Services(simulator, plan, sequence).compile(stop_at, config, options)


class _SequenceBudget(runtime.RunBudget):
    """Pause one sequence while other members of the batch are running."""

    def failure(self):
        try:
            self.check_budget()
        except StopRun as exc:
            return exc.failure
        return None

    def prepared(self, batched):
        self.batched = batched
        self.expired = self.failure() is not None
        self.elapsed = runtime.monotonic() - self.started_at
        return self

    def active_seconds(self):
        return runtime.monotonic() - self.started_at

    def resume(self):
        if self.batched:
            # A higher peak during the gap belongs to another sequence. A
            # retained live allocation still counts on the next RSS check.
            self.initial_rss_peak = runtime._peak_rss()
            self.started_at = runtime.monotonic() - self.elapsed
        return self.expired, self.wall_seconds, self.rss_bytes, self.initial_rss_peak, self.elapsed


def simulate(simulator, plan, sequences, stop_at, started, *, recording=None):
    from .native_records import run_record

    checked = PlanVerifier().checkExecutable(plan)
    if not isinstance(checked, Failure):
        plan = checked
    stops = tuple(stop_at) if isinstance(stop_at, (tuple, list)) else (stop_at,) * len(sequences)
    batch = []
    metrics = dict(calls=0, sequences=len(sequences), jobs=[])
    for i, (raw, stop) in enumerate(zip(sequences, stops, strict=True)):
        options = dict(profile=os.getenv("COSTMODEL_PROFILE") == "1",
                       full_rates=os.getenv("COSTMODEL_FULL_RATES") == "1",
                       observe=os.getenv("COSTMODEL_OBSERVE", ""), callbacks=0,
                       input_bytes=0, output_bytes=0, kernel_ns=0, adapter="columnar")
        if options["observe"] and len(sequences) > 1:
            options["observe"] += f".{len(batch)}"
        budget = _SequenceBudget() if simulator.compact else None
        prepared = checked
        try:
            sequences[i] = simulator._sequence(raw)
            if not isinstance(checked, Failure):
                prepared = prepare(simulator, plan, sequences[i], stop, recording)
                if budget and not isinstance(prepared, Failure):
                    prepared["sequence_budget"] = budget.prepared(len(sequences) > 1)
        except ERRORS as exc:
            prepared = failure(exc)
        except MemoryError:
            prepared = Failure("INCOMPLETE", "host_memory", "SimulationRun")
        if not isinstance(sequences[i], ReplaySequence):
            index = raw.get("index") if isinstance(raw, Mapping) else None
            sequences[i] = ReplaySequence(index=index if uint64(index) else i)
        batch.append((prepared, stop, options))
        metrics["jobs"].append(options)
    prepared_ns = perf_counter_ns() - started
    results = native.simulate(batch, metrics)
    records = []
    for sequence, job, raw in zip(sequences, batch, results, strict=True):
        if isinstance(raw, Failure):
            record = failed(simulator, plan, sequence, raw)
        else:
            try:
                record = run_record(raw)
                prepared, stop, _ = job
                if prepared.get("window") is not None:
                    for boundary in record.boundaries:
                        stop.__self__.observe(boundary)
            except StopRun as exc:
                record = failed(simulator, plan, sequence, exc.failure)
            except (MemoryLimit, MemoryError, OSError) as exc:
                from .result_pages import storage_failure
                record = failed(simulator, plan, sequence, storage_failure(exc, plan.base.work))
        records.append(record)
    elapsed = perf_counter_ns() - started
    kernel = sum(row["kernel_ns"] for row in metrics["jobs"])
    incoming = prepared_ns + sum(row["begin_ns"] - row["enter_ns"]
                                 for row in metrics["jobs"] if "begin_ns" in row)
    metrics.update(kernel_ns=kernel, elapsed_ns=elapsed, input_ns=incoming,
                   output_ns=elapsed - incoming - kernel)
    simulator.native_stats = metrics
    return tuple(records)
