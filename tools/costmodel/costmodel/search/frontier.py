"""Persistent-value frontier entries. A range always refers to its original column."""
from dataclasses import replace
from heapq import heapify, heappop, heappush

from ..common.contracts import FrozenRecord, check
from .bounds import Bound
from .decisions import decision_key


class Branch(FrozenRecord):
    choices: tuple = ()
    bound: Bound = Bound()
    score: object = 0
    split: object = None
    training: object = None
    initial: object = None
    column: object = None
    cursor: int = 0

    @property
    def key(self):
        return decision_key(self.choices)

    @property
    def priority(self):
        return (self.bound.lower, -len(self.choices), self.score is None, self.score,
                self.key, self.cursor)

    def advance(self, column):
        """Emit the next child and retain its unexplored siblings as one cursor."""
        check(0 <= self.cursor < len(column.options), "invalid cursor")
        choice = column.choose(column.options[self.cursor])
        score = column.scores[choice.ordinal] if column.scores else self.score
        child = replace(self, choices=(*self.choices, choice), score=score, column=None, cursor=0)
        if self.cursor + 1 == len(column.options):
            return (child,)
        return child, replace(self, column=column, cursor=self.cursor + 1)


class Frontier:
    """Single-owner atomic replacement. The old entry survives a failed reservation."""
    def __init__(self, items=(), *, seed=True):
        self.seed = seed
        self._queue = []
        self._number = 0
        self.extend(items)

    def __len__(self):
        return len(self._queue)

    def _key(self, item):
        if item.initial is not None:
            return (0 if item.initial == 0 else 2, item.initial, item.key)
        if self.seed:
            suffix = ((99, item.cursor),) if item.column else ()
            return (1, item.key + suffix, item.priority)
        return (1, item.priority)

    def finish_seed(self):
        if self.seed:
            self.seed = False
            self._queue = [(self._key(item),number,item) for _,number,item in self._queue]
            heapify(self._queue)

    def extend(self, items):
        for item in items:
            heappush(self._queue,(self._key(item),self._number,item))
            self._number += 1

    def snapshot(self):
        return tuple(item for _,_,item in sorted(self._queue))

    def peek(self):
        return self._queue[0][2]

    def _pop(self):
        heappop(self._queue)

    def exchange(self, old, new, reserve=None):
        check(old is self.peek(), "lost frontier ownership")
        new = tuple(new)
        if reserve and not reserve(old,new):
            return False
        self._pop()
        self.extend(new)
        return True
