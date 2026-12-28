"""Reserve a wave before launching any workers. All sizes are bytes."""
from contextlib import contextmanager
from dataclasses import dataclass

from ..planning.archive import BLOCK
from ..planning.columns import _budget, admit, budget_options, memory_budget, native, promise


@dataclass(frozen=True)
class Capacity:
    binding: int
    execution: int
    output: int
    ordinary: bool

    @property
    def pending(self):
        # Evaluation and the ordered history encoder run in separate phases.
        # A finished D08 remains in RSS or in the window ledger throughout.
        return max(self.execution, self.output)


class InFlight:
    """A process-local lease. Only the controller owns its lifetime."""
    def __init__(self, size):
        self.output = size.output
        self.options = budget_options(size.ordinary)
        self.token = promise("parallel.reserve", size.pending, ordinary=size.ordinary)

    @contextmanager
    def execution(self):
        # The execution forecast covers queued work. Once running, individual
        # allocations are admitted against RSS and all other outstanding work.
        with self.token, memory_budget(**(_budget.get() or self.options)):
            self.token.shrink(self.output)
            yield


def _frontier(prepared, plan, rows):
    # A launch can remain live past host admission until its stream finishes.
    # An issuer can also have a waiting head before it acquires a host slot.
    try:
        runtime = dict(prepared.snapshot.conditions.get("runtime", {}))
        slots = dict(runtime.get("slots") or {})
    except (TypeError, ValueError):
        # Malformed settings still fail in their original evaluation phase.
        return 0
    active = len(plan.threads)
    for rank, program in plan.ranks.items():
        default = plan.schedule.devices[rank].depth
        depth = slots.get(("host", rank), default)
        if type(depth) is not int or not 0 <= depth < 1 << 64:
            return 0
        active += min(len(program.queue), depth + len(program.streams))
    return min(rows, active) * native._launch_node_bytes


def capacity(prepared, plan):
    """Estimate future allocations, excluding the resident base and bound plan.

    The next binding needs a lock, stream links, queue projection, validation
    marks and staging space. Execution uses dense signal/clock/storage columns
    plus template, resource and frame state. Dynamic growth is still guarded
    inside the allocator. Output includes the history encoder's block window.
    """
    base = plan.base
    rows = len(base.columns.rank)
    ranks = len(plan.ranks)
    binding = 56 * rows + 16 * len(plan.schedule.gates) + 4 * BLOCK
    simulation = prepared.snapshot.conditions["simulation"]
    cycles = 1 if simulation.get("mode") == "drain" else simulation.get("cycle_cap", 30)
    attempts = sum(len(s.updates) for s in prepared.workload.sequences)
    frames = max(1, cycles * attempts)
    if base.packed:
        execution = 20 * rows + 4096 * len(base.packed.profiles) + 131072 * ranks
        execution += _frontier(prepared, plan, rows)
    else:
        execution = 8192 * rows + 131072 * ranks
    execution += (frames - 1) * rows * 128
    output = 8 * BLOCK + 65536 * ranks + frames * (1024 + 64 * len(plan.terminals))
    return Capacity(binding, execution, output, base.packed is None)


def reserve(point, active, extra=0):
    # No worker starts while these reservations are being assembled. Bound
    # columns and earlier buffered results are already in the native RSS sample.
    return admit(point, sum(item.pending for item in active) + extra,
                 ordinary=all(item.ordinary for item in active))
