"""Request-local work limits and reservations for static source and Flow processing."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import NamedTuple

from . import native
from .common.snapshot import ValueBudget, location
from .dsl import _workspace


class Pos(NamedTuple):
    line: int
    column: int


# Upper bounds for CPython object headers, table growth, intermediate copies
# and Lark metadata. Keep the rate version in the preflight reuse key.
RATES = (sys.implementation.cache_tag, "flow-storage-1")
SLOT = 256
FLOW = 3072
OP = 4096
STATEMENT = 512
STRING = 4


def parse_space(length):
    # At most one token per UTF-8 byte. A token may also have several Tree,
    # Meta and transformed objects alive at the same time.
    return 65536 + length * 1536


class Budget(ValueBudget):
    """Only the ledger is shared by requests. Each request keeps its own counters."""

    cache = None

    def __init__(
        self,
        *,
        operators=1 << 24,
        flows=1 << 24,
        comparisons=10_000_000,
        scans=10_000_000,
        visits=1 << 27,
        paths=1 << 30,
        rates=RATES,
        stack=None,
        **limits,
    ):
        super().__init__(visits=visits, **limits)
        self.operators = operators
        self.flows = flows
        self.comparisons = comparisons
        self.scans = scans
        self.paths = paths
        self.rates = rates
        self.stack = stack
        self.spent = self.scanned = 0
        self.value_depth = self._frames() // 3

    def reserve(self, size):
        try:
            return super().reserve(size)
        except MemoryError:
            if self.cache is None:
                raise
        # No ledger lock across cache operations. Retry only the reservation.
        for _ in range(len(self.cache)):
            if not self.cache.evict():
                break
            try:
                return super().reserve(size)
            except MemoryError:
                pass
        limit, live, pending, _ = native._host_usage()
        raise MemoryError(
            f"host memory limit {limit}, live {live}, pending {pending}, requested {size}"
        )

    @contextmanager
    def temporary(self, size):
        saved = self._storage
        self._storage = [self.reserve(size)]
        try:
            with _workspace(self._storage):
                yield
        finally:
            self._storage = saved

    @staticmethod
    def check(amount, limit, label, where):
        if amount > limit:
            raise ValueError(f"{where}: {label} needs {amount}, available {limit}")

    def _frames(self):
        available = sys.getrecursionlimit() - 48
        frame = sys._getframe()
        while frame is not None:
            available -= 1
            frame = frame.f_back
        if self.stack is not None:
            available = min(available, self.stack)
        return min(available, (native._stack_available() - 65536) // 4096)

    def check_stack(self, stage, depth, site):
        # Include comprehension, generator and wrapper frames per tree level.
        factor = {"parse": 2, "source": 2, "transform": 6, "values": 3}.get(stage, 1)
        self.check(depth * factor, self._frames(), f"{stage} stack frames", site)

    def check_depth(self, depth, where):
        super().check_depth(depth, where)
        # inspect_values uses a flat stack. Probe the thread once per
        # traversal, then validate every descent and completed alias.
        if where is None:
            self.value_depth = self._frames() // 3
        if depth > self.value_depth:
            raise ValueError(f"argument stack depth exceeded at {location(where)}")

    def charge_key(self, size):
        self.visit(size.visits + 4 * size.key_bytes, "template key")
        super().charge_key(size)

    def visit(self, n, where):
        self.check(n, self.value_limits.visits - self.spent, "visits", where)
        self.spent += n

    def scan(self, n, where):
        self.check(n, self.scans - self.scanned, "domain scans", where)
        self.scanned += n

    def check_shape(self, operators, flows, comparisons, where):
        self.check(operators, self.operators, "operators", where)
        self.check(flows, self.flows, "subflows", where)
        self.check(comparisons, self.comparisons, "layer comparisons", where)

    def check_expand(self, counts):
        self.check_shape(counts.N, counts.F, counts.C, counts.site)
        self.check(counts.P, self.paths, "path bytes", counts.site)
        self.check(counts.visits, self.value_limits.visits - self.spent, "visits", counts.site)
        self.check(counts.scans, self.scans - self.scanned, "domain scans", counts.site)
        for stage, depth, site in counts.stack:
            self.check_stack(stage, depth, site)
        # The assembler reserves again just before expand, against the then
        # current ledger. A standalone extraction never owns that reservation.
        self.reserve(counts.bytes)
