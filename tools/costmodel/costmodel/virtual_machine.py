"""Shared physical state for a single finite replay."""
from .arbiter import ResourceArbiter
from .event_kernel import EventKernel
from .memory import MemorySystem


class VirtualMachine:
    """Bindings use the caller's stable integer device map for AllocationId."""

    def __init__(self, machine=None, performance=None, *, pools=(), slots=None,
                 capacity=None, loads=None, on_trial=None, on_stale=None):
        self.machine = machine
        self.performance = performance
        self.memory = MemorySystem(pools, on_trial)
        capacities = dict(machine.capacities if machine else {})
        capacities.update(capacity or {})
        self.arbiter = ResourceArbiter(slots, capacities, machine, self.memory, performance, loads)
        self.clock = EventKernel(self.arbiter, on_stale)

    def admit(self, requests):
        decisions = self.arbiter.admit(requests, self.clock.now)
        for decision in decisions:
            for aid in decision.allocations:
                block = self.memory.pool(aid).blocks[aid]
                for signal in block.accesses:
                    self._watch_access(aid, signal)
                if block.capture is not None:
                    self.clock.tracker.on_signal(block.capture,
                        lambda token, aid=aid: self.release(aid, capture=token))
        return decisions

    def _watch_access(self, aid, signal):
        self.clock.tracker.on_signal(signal, lambda token: self.release(aid, access=token))

    def retain(self, aid, signals):
        """Register new uses before dropping a conditional reference."""
        signals = tuple(signals)
        pool = self.memory.pool(aid)
        if not pool.retain(aid, signals, self.clock.now, self.arbiter.held):
            return False
        for signal in signals:
            self._watch_access(aid, signal)
        return True

    def release(self, aid, **tokens):
        return self.memory.pool(aid).release(aid, self.clock.now, self.arbiter.held, **tokens)

    def release_on(self, aid, owner_signal):
        self.clock.tracker.on_signal(owner_signal, lambda _: self.release(aid))
