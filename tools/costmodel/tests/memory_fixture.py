"""Exercise the native pool without compiling a full instruction plan."""
from copy import deepcopy

from costmodel.common.contracts import sort_key
from costmodel.simulation.memory import PoolPolicy
from tests.native import probes


class MemoryPool:
    def __init__(self, capacity, pools=None, on_change=None):
        self.capacity = capacity
        self.pools = pools or {"default": PoolPolicy()}
        self.names = tuple(sorted(self.pools, key=sort_key))
        self.on_change = on_change
        self._pool = probes.Memory(capacity, ("device", "data", *self.names),
                                   [self.pools[name].ideal for name in self.names])
        self._actions = []
        self.peak_snapshot = self.snapshot()

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        memo[id(self._pool)] = self._pool.copy()
        clone.__dict__ = deepcopy(vars(self), memo)
        return clone

    def __getstate__(self):
        return self.capacity, self.pools, self._actions

    def __setstate__(self, state):
        capacity, pools, actions = state
        self.__init__(capacity, pools)
        for action, args in actions:
            getattr(self, action)(*args)

    @property
    def peak(self):
        return self._pool.peak

    @property
    def blocks(self):
        return self.snapshot().blocks

    def snapshot(self, time_ns=0):
        return self._pool.snapshot(time_ns)

    def _changed(self, action, *args):
        self._actions.append((action, args))
        if self.peak > self.peak_snapshot.total:
            self.peak_snapshot = self.snapshot()
        if self.on_change:
            self.on_change(self.snapshot())

    def reserve(self, request):
        result = self._pool.reserve(request.size, self.names.index(request.pool), request.accesses)
        if result.status == "START":
            self._changed("reserve", request)
        return result

    def release(self, key, access=None):
        released = self._pool.release(self.names.index(key.pool), key.segment, key.block, key.generation, access)
        self._changed("release", key, access)
        return released
