"""Deterministic two-level search over training plans and schedules."""
from collections import Counter
from dataclasses import dataclass, replace
from operator import attrgetter
from time import monotonic

from ..common.contracts import Failure, Incompatible, InputError, Record, count, digest, freeze
from ..common.units import NS_PER_SECOND
from ..evaluation.evaluation import Evaluation
from ..evaluation.replay import CandidateRunner, precision_gap
from ..prediction import CostModel
from ..planning.executable import PlanCompiler
from ..planning.pipeline import delayable
from ..planning.schedule import Schedule, SchedulePlanner
from .bounds import BoundEstimator
from .candidates import CandidateSpace, split_identity
from .decisions import STREAM_ORDER, plan_identity
from .frontier import Branch, Frontier, Remaining, successors
from .selection import Outcome, Region, assess, cutoff, finalists


def _selected(schedule, item):
    if item.family == "count":
        return sum(rank==item.key for rank, lane in schedule.streams)
    if item.family == "assign":
        return schedule.placement[item.key[0]][1]
    if item.family == "priority":
        return schedule.priorities[item.key]
    group, position = item.key
    sequence = schedule.streams if item.family == "order" else schedule.queues
    return sequence[group][position]


def _expand(node, choices, columns):
    """Check every saved choice and return the next children or the completed domain value."""
    choices = iter(choices)
    try:
        column = next(columns)
        for choice in choices:
            if column.choose(choice.value) != choice:
                raise ValueError("decision prefix no longer agrees with domain")
            column = columns.send(choice.value)
        return successors(node, column)
    except StopIteration as end:
        if not isinstance(end.value, Failure) and next(choices, None) is not None:
            raise ValueError("decision prefix longer than domain")
        return end.value


@dataclass(frozen=True)
class Job(Record):
    key: str
    branch: Branch
    plan: object
    gap: object = None

    def evaluate(self, prepared):
        return CandidateRunner(prepared, self.plan).evaluate(self.plan)


@dataclass(frozen=True)
class SearchState(Record):
    version: str
    frontier: tuple
    seed: bool
    active: object
    plans: object
    bases: object
    outcomes: object
    evaluations: object
    pruned: tuple
    history: tuple
    columns: tuple
    splits: object
    revoked: tuple
    schema: str = "D10.v1"


def _comparable(evaluation):
    return (evaluation.step_ns and (evaluation.status == "FEASIBLE" or evaluation.estimated)
            and not any(r.failure for r in evaluation.records))


@dataclass(frozen=True)
class SearchResult(Record):
    source: str
    keys: object
    work: object
    scope: object
    columns: tuple
    assessment: object
    outcomes: object
    evaluations: object
    plans: object
    frontier: tuple
    active: object
    pruned: tuple
    history: tuple
    coverage: object
    stopped: object = None
    schema: str = "D10.v1"

    status = property(attrgetter("assessment.status"))
    ranking = property(attrgetter("assessment.ranking"))
    fastest = property(attrgetter("assessment.fastest"))

    @property
    def formal(self):
        return bool(self.ranking)

    def timeline(self, key):
        return self.evaluations[key].timeline(self.plans[key])

    @property
    def best_schedule(self):
        """Include estimates in movement comparisons without certifying them."""
        def score(key):
            ev = self.evaluations[key]
            peak = max((c.peak or 0 for c in ev.capacity.values() if c.key[1:] == ("device",)), default=0)
            return ev.step_ns, peak, key
        winner = min((k for k,v in self.evaluations.items() if _comparable(v)), key=score, default=None)
        return self.plans[winner].schedule if winner else None


class SearchSession:
    """One owner per request. next_work and commit are also transaction boundaries."""
    def __init__(self, prepared, constraints=None, budget=None, *, registry=None):
        self.prepared = prepared
        from ..task.prepare import reject_timings
        reject_timings(constraints)
        reject_timings(budget, "budget")
        options = dict(constraints or {})
        if "placement" in prepared.graph.metadata:
            options.setdefault("training", prepared.task["placement"])
        self.devices = prepared.device_count(options.get("training"))
        if options.get("fixed"):
            prepared.device_count({**options.get("training", {}), **options["fixed"]})
        self.constraints = freeze(options)
        self.budget = freeze(budget or {})
        self.k = self.constraints.get("k",1)
        if self.constraints.get("full",False):
            self.k = None
        if self.k is not None and (type(self.k) is not int or self.k<1):
            raise InputError("range","k",self.k,"positive integer")
        for field in ("candidates","expansions","wall_ns"):
            if self.budget.get(field) is not None:
                count(self.budget[field],field)
        self.compiler = PlanCompiler(prepared,registry=registry)
        self.space = CandidateSpace(prepared,self.constraints,self.compiler)
        self.planner = SchedulePlanner(prepared.machine, policy=self.constraints.get("streams", {}))
        self.estimator = BoundEstimator(prepared)
        self.root = self.estimator.bounds(self.estimator.root)
        self.version = digest((prepared.fingerprint,self.constraints))
        self.queue = Frontier([Branch(bound=self.root)])
        self._reset()

    def _reset(self, state=None):
        """Create fresh mutable collections both at startup and on journal recovery."""
        for name in ("active", "plans", "bases", "outcomes", "evaluations", "splits"):
            setattr(self, name, dict(getattr(state, name, ())))
        self.bindings = {plan.schedule.fingerprint: key for key, plan in self.plans.items()}
        self.pruned = list(state.pruned) if state else []
        self.history = list(state.history) if state else []
        self.revoked = set(state.revoked) if state else set()
        self.stopped = None
        self.started = monotonic()

    def snapshot(self, *, frontier=True):
        queued = self.queue.snapshot() if frontier else ()
        return SearchState(self.version,queued,self.queue.seed,self.active,
                           self.plans,self.bases,self.outcomes,self.evaluations,self.pruned,
                           self.history,tuple(self.space.table.columns),self.splits,sorted(self.revoked))

    def restore(self, state):
        if state.schema != "D10.v1" or self.version != state.version:
            raise InputError("version","search",state.version,self.version)
        self.queue = Frontier(state.frontier,seed=state.seed)
        self._reset(state)
        self.space.table.columns = dict.fromkeys(state.columns)

    def _streams(self, base, step, seed=None, choices=None):
        while not isinstance(step, Failure) and step.decision:
            item = step.decision
            key = STREAM_ORDER.index(item.family), item.key
            column = self.space.table.column("stream", key, item.options)
            if seed is None:
                value = yield column
            else:
                # Recover the actual branch choices for tie-breaking, even on the fast path.
                value = _selected(seed, item)
                if value not in column.options:
                    return None
                choices.append(column.choose(value))
            step = self.planner.expand(base, step.children[item.options.index(value)])
        return step if isinstance(step, Failure) else step.schedule

    def _seeds(self, base, parent):
        start = self.planner.expand(base)
        for i, seed in enumerate(getattr(start, "initial", ())):
            choices = list(parent.choices)
            if _expand(parent, (), self._streams(base, start, seed, choices)) == seed:
                yield replace(parent, schedule=seed, initial=i, choices=choices)

    def _outer(self, node):
        training = _expand(node, node.choices, self.space.generate())
        if isinstance(training, (tuple, Failure)):
            return training
        graph = self.prepared.graph.at(training.get("sequence",0),training.get("attempt",0))
        key = digest(training)
        if key not in self.bases:
            self.bases[key] = self.compiler.lower(graph,training)
        base = self.bases[key]
        if isinstance(base,Failure):
            return base
        split = split_identity(base)
        if split in self.splits:
            return ()
        gap = precision_gap(self.prepared, base)
        if gap and gap.status == "REJECTED":
            return replace(gap,work=base.work)
        bound = self.estimator.bounds(self.estimator.facts(base,node.bound.lower))
        inner = replace(node,split=split,training=key,bound=bound)
        if "schedule" in self.constraints:
            schedule = self.constraints["schedule"]
            if not isinstance(schedule,Schedule):
                raise InputError("schedule","schedule",required="complete Schedule")
            children = (replace(inner,schedule=schedule),)
        elif self.planner.policy.get("movement") == "auto":
            moves = [(0, 0)]
            policy = self.planner.policy
            if any(map(delayable, base.instructions.values())):
                moves.extend((0, n) for n in (1, 2) if n <= count(policy.get("max_delay", 2)))
            if any(t.attrs.get("protocol") in ("Expand", "H2D") or
                   "fetch_for" in t.attrs.get("schedule", {}) for t in base.instructions.values()):
                moves.extend((n, 0) for n in (1, 2) if n <= count(policy.get("distance", 2)))
            children = tuple(replace(inner, schedule=move, initial=i) for i, move in enumerate(moves))
        elif base.fixed:
            schedule = self.planner.initial(base)
            if isinstance(schedule, Failure):
                return schedule
            children = (replace(inner, schedule=schedule),)
        elif bound.failures:
            children = (inner,)
        else:
            children = (*self._seeds(base, inner), inner)
        self.splits[split] = key
        return children

    def _job(self, node):
        base = self.bases[node.training]
        schedule = node.schedule
        if schedule is None:
            prefix = (c for c in node.choices if c.family == "stream")
            schedule = _expand(node, prefix, self._streams(base, self.planner.expand(base)))
        elif isinstance(schedule, tuple) and self.planner.policy.get("movement") == "auto":
            schedule = self.planner.movement(base, *schedule)
        if not isinstance(schedule,Schedule):
            return schedule
        key = schedule.fingerprint
        if key in self.bindings:
            return ()
        compiled = self.compiler.bind(base,schedule)
        if isinstance(compiled,Failure):
            return compiled
        actual = plan_identity(compiled,node.split)
        if actual in self.outcomes or actual in self.active:
            return ()
        gap = precision_gap(self.prepared, base)
        bound = self.estimator.scheduled(compiled,node.bound)
        return Job(actual,replace(node,bound=bound),compiled,gap)

    def _failure(self, node, failure):
        key = digest(("static",node))
        parent = node.parent if isinstance(node,Remaining) else node
        hard = failure.status == "REJECTED" and failure.reason not in ("schema","missing_implementation")
        self.outcomes[key] = Outcome(key,node.split,parent.key,failure.status,node.bound,
                                     evidence=failure,necessary=hard)

    def limit(self, **usage):
        for field, value in usage.items():
            maximum = self.budget.get(field)
            if maximum is not None and value >= maximum:
                return field

    def advance(self, reserve=None):
        """Replace one entry. A reservation callback can refuse without losing the cursor."""
        node = self.queue.peek()
        ordered = finalists(self.outcomes.values())
        threshold = cutoff(ordered,self.k)

        def pruned(bound):
            basis = tuple(row.key for row, _ in ordered[:self.k])
            return Region("PRUNED", bound, node.split, node, threshold, basis)

        try:
            if node.bound.failures:
                result = node.bound.failures[0]
            elif node.bound.prune(threshold):
                result = pruned(node.bound)
            elif isinstance(node,Remaining):
                result = node.advance()
            elif node.training is None:
                result = self._outer(node)
            else:
                result = self._job(node)
                if isinstance(result,Job) and result.branch.bound.prune(threshold):
                    result = pruned(result.branch.bound)
        except Incompatible as exc:
            result = exc.failure
        children = result if isinstance(result,tuple) else ()
        if not self.queue.exchange(node,children,reserve):
            if children and node.split is None and children[0].split is not None:
                self.splits.pop(children[0].split,None)
            self.stopped = "storage"
            return None
        if isinstance(result,Job):
            self.active[result.key] = result
            self.plans[result.key] = result.plan
            self.bindings[result.plan.schedule.fingerprint] = result.key
            self.history.append(("lease",node,result.key))
            return result
        if isinstance(result,Region):
            self.pruned.append(result)
            self.history.append(("prune",node,result.basis))
        elif isinstance(result,Failure):
            self._failure(node,result)
            self.history.append(("failure",node,result))
        else:
            self.history.append(("expand" if children else "duplicate",node,children))

    def cancel(self):
        self.stopped = "cancelled"

    def next_work(self, reserve=None):
        while self.queue and not self.stopped:
            self.stopped = self.limit(candidates=len(self.evaluations) + len(self.active),
                                      expansions=len(self.history),
                                      wall_ns=int((monotonic() - self.started) * NS_PER_SECOND))
            if self.stopped:
                return None
            job = self.advance(reserve)
            if job:
                return job

    def evaluate(self, job):
        return job.evaluate(self.prepared)

    def _assessment(self):
        frontier = tuple(Region("FRONTIER",item.bound,item.split,item)
                         for item in self.queue.snapshot())
        leased = tuple(Region("INFLIGHT",job.branch.bound,job.branch.split,job.branch)
                       for job in self.active.values())
        return assess(self.outcomes.values(),(*self.pruned,*frontier,*leased),
                      devices=self.devices,tokens=self.root.tokens,k=self.k)

    def _reopen(self):
        for item in self._assessment().reopened:
            self.pruned.remove(item)
            self.queue.extend((item.entry,))
            self.history.append(("reopen",item.entry,item.basis))

    def revoke(self, keys):
        for key in keys:
            row = self.outcomes[key]
            status = "PENDING" if row.status=="FEASIBLE" else row.status
            self.outcomes[key] = replace(row,status=status,qualified=False)
            self.revoked.add(key)
        self._reopen()

    def commit(self, job, evaluation):
        if self.active.get(job.key) != job:
            raise ValueError("no matching lease")
        if (not isinstance(evaluation,Evaluation) or evaluation.plan != job.plan.fingerprint or
                evaluation.reference.task != self.prepared.keys.comparison):
            raise ValueError("foreign evaluation")
        branch = job.branch
        qualified = (evaluation.formal and self.prepared.snapshot.formal_inputs_ready and
                     evaluation.reference.version == self.prepared.keys.prediction and
                     evaluation.reference.qualification == self.prepared.snapshot.conditions["acceptance"]
                     and job.gap is None and job.key not in self.revoked)
        status = evaluation.status
        if status == "FEASIBLE" and not qualified:
            status = "PENDING"
        interval = evaluation.reference.interval
        acceptance = evaluation.reference.qualification
        if qualified and interval is None and acceptance:
            interval = acceptance.get("interval_ns")
        result = Outcome(job.key,branch.split,branch.key,status,branch.bound,evaluation.step_ns,
                         qualified,interval,job.gap or evaluation.summary)
        self.evaluations[job.key] = evaluation
        self.outcomes[job.key] = result
        del self.active[job.key]
        if self.planner.policy.get("movement") == "auto" and _comparable(evaluation):
            policy = job.plan.schedule.policy
            d, w = policy["distance"], policy["max_delay"]
            if bool(d) != bool(w):
                for key, other in self.evaluations.items():
                    if self.outcomes[key].split != branch.split or not _comparable(other):
                        continue
                    peer = self.plans[key].schedule.policy
                    if bool(d) == bool(peer["max_delay"]) and bool(w) == bool(peer["distance"]):
                        distance, delay = d or peer["distance"], w or peer["max_delay"]
                        self.queue.extend((replace(branch, schedule=(distance, delay), initial=5),))
        if status != "REJECTED":
            self.queue.finish_seed()
        if result.contradiction:
            self._reopen()
        return result

    def result(self):
        summary = self._assessment()
        coverage = Counter(item.status for item in self.outcomes.values())
        coverage.update(evaluated=len(self.evaluations),frontier=len(self.queue),
                        inflight=len(self.active),speed_pruned=len(self.pruned),
                        splits=len(self.splits),expansions=len(self.history))
        return SearchResult(self.prepared.snapshot.source,self.prepared.keys,self.prepared.work,
                            self.space.restrictions,tuple(self.space.table.columns),summary,
                            self.outcomes,self.evaluations,self.plans,self.queue.snapshot(),
                            self.active,self.pruned,self.history,coverage,self.stopped)

    def run(self):
        while True:
            job = self.next_work()
            if job is None:
                return self.result()
            self.commit(job,self.evaluate(job))
