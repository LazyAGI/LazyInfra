"""Persistent-value frontier entries. A range always refers to its original column."""
from dataclasses import dataclass, replace
from heapq import heapify, heappop, heappush

from ..common.contracts import Record
from .bounds import Bound
from .decisions import decision_key


@dataclass(frozen=True)
class Branch(Record):
    choices: tuple = ()
    bound: Bound = Bound()
    score: object = 0
    split: object = None
    training: object = None
    schedule: object = None
    initial: object = None

    @property
    def key(self):
        return decision_key(self.choices)

    @property
    def priority(self):
        return (self.bound.lower, -len(self.choices), self.score is None, self.score,
                self.key, 0)

    def child(self, column, i, bound=None):
        value = column.options[i]
        choice = column.choose(value)
        score = column.scores[choice.ordinal] if column.scores else self.score
        if bound is None:
            bound = self.bound
        else:
            bound = replace(bound,lower=max(bound.lower,self.bound.lower),
                            inherited=max(bound.inherited,self.bound.lower))
        return replace(self,choices=(*self.choices,choice),bound=bound,score=score)


@dataclass(frozen=True)
class Remaining(Record):
    parent: Branch
    column: object
    number: int
    cursor: int
    stop: int

    @property
    def bound(self):
        return self.parent.bound

    @property
    def split(self):
        return self.parent.split

    @property
    def priority(self):
        return (*self.parent.priority[:-1],1,self.number,self.cursor,self.stop)

    def advance(self, bound=None):
        if not 0 <= self.cursor < self.stop <= len(self.column.options):
            raise ValueError("invalid cursor")
        first = self.parent.child(self.column,self.cursor,bound)
        if self.cursor+1 == self.stop:
            return (first,)
        return first, replace(self,cursor=self.cursor+1)


def successors(parent, column, bound=None):
    return Remaining(parent,column,len(parent.choices),0,len(column.options)).advance(bound)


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
        branch = item.parent if isinstance(item,Remaining) else item
        trial = branch.initial
        if trial is not None:
            return (0,trial,branch.key)
        if self.seed:
            # Retain the unexplored right siblings of each seed decision as cursors.
            return (1,branch.key + (((99,item.cursor),) if isinstance(item,Remaining) else ()),
                    item.priority)
        return (1,item.priority)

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

    def exchange(self, old, new, reserve=None):
        if old is not self.peek():
            raise ValueError("lost frontier ownership")
        new = tuple(new)
        if reserve and not reserve(old,new):
            return False
        heappop(self._queue)
        self.extend(new)
        return True
