"""Shared physical state for a single finite replay."""
from .arbiter import ResourceArbiter
from .event_kernel import EventKernel
from .memory import MemorySystem


class VirtualMachine:
    """Bindings use the caller's stable integer device map for AllocationId."""

    def __init__(self, machine=None, performance=None, *, pools=(), slots=None,
                 capacity=None, loads=None, on_stale=None):
        self.machine = machine
        self.memory = MemorySystem(pools)
        capacities = dict(machine.capacities if machine else {})
        capacities.update(capacity or {})
        self.arbiter = ResourceArbiter(slots, capacities, machine, self.memory, performance, loads)
        self.clock = EventKernel(self.arbiter, on_stale)

    def admit(self, requests):
        decisions = self.arbiter.admit(requests, self.clock.now)
        for decision in decisions:
            self.track(decision.allocations)
        return decisions

    def track(self, allocations):
        """Attach release signals only after the whole reservation commits."""
        for aid in allocations:
            block = self.memory.pool(aid).blocks[aid]
            if block.accesses:
                def release_access(token, aid=aid):
                    self.release(aid, access=token)
                for signal in block.accesses:
                    self.clock.tracker.on_signal(signal, release_access)
            if block.capture is not None:
                self.clock.tracker.on_signal(block.capture,
                    lambda token, aid=aid: self.release(aid, capture=token))

    def release(self, aid, **tokens):
        return self.memory.pool(aid).release(aid, self.clock.now, self.arbiter.held, **tokens)
