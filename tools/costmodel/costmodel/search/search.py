"""Deterministic two-level search over training plans and schedules."""
from collections import Counter
from dataclasses import dataclass, replace
from time import monotonic

from ..common.contracts import Failure, Incompatible, InputError, Record, count, digest, freeze
from ..common.units import NS_PER_SECOND
from ..evaluation.evaluation import Evaluation
from ..evaluation.replay import CandidateRunner, CostModel as ReplayModel, _memory
from ..planning.executable import PlanCompiler
from ..planning.schedule import Schedule, SchedulePlanner
from .bounds import BoundEstimator
from .candidates import CandidateSpace, split_identity
from .decisions import STREAM_ORDER, plan_identity
from .frontier import Branch, Frontier, Remaining, successors
from .selection import Outcome, Region, assess, cutoff, finalists


def conversion_gap(task, rules, qualification, version):
    """Numerical equivalence is scoped to a measured family and evidence version."""
    authorized = task.get("allowed_conversions", ())
    for rule in rules:
        conversion = rule.get("conversion")
        if conversion is None:
            continue
        family = rule.get("numerical_family")
        if conversion not in authorized:
            return Failure("REJECTED","forbidden_precision",str(rule["id"]),actual=conversion,
                           required=authorized)
        evidence = (qualification or {}).get("families",{}).get(family,{})
        if (not family or evidence.get("source") != "measured" or
                evidence.get("version") != version or evidence.get("status") != "PASS" or
                evidence.get("conversion") != conversion):
            return Failure("PENDING","precision_evidence",str(rule["id"]),required=family)


def _rules(base, catalog):
    for t in base.instructions.values():
        key = t.attrs.get("implementation")
        if key in catalog.rules:
            yield catalog.rules[key]
    for exchange in base.exchanges.calls:
        yield exchange.rule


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


class ScheduleSpace:
    """The planner supplies legal next values. Search maintains the ordering and cursor."""
    def __init__(self, planner, table):
        self.planner = planner
        self.table = table

    def _column(self, step):
        item = step.decision
        key = (STREAM_ORDER.index(item.family),item.key)
        return self.table.column("stream",key,item.options)

    def seeds(self, base, parent):
        start = self.planner.expand(base)
        if isinstance(start,Failure):
            return ()
        seeds = []
        for i, schedule in enumerate(start.initial):
            # Recover the actual branch choices for tie-breaking, even on the fast path.
            step = start
            choices = []
            while not isinstance(step,Failure) and step.decision:
                column = self._column(step)
                value = _selected(schedule,step.decision)
                if value not in column.options:
                    break
                choices.append(column.choose(value))
                child = step.children[step.decision.options.index(value)]
                step = self.planner.expand(base,child)
            if not isinstance(step,Failure) and step.schedule == schedule:
                seeds.append(replace(parent,schedule=schedule,initial=i,
                                     choices=(*parent.choices,*choices)))
        return tuple(seeds)

    def expand(self, base, node):
        if node.schedule is not None:
            return node.schedule
        step = self.planner.expand(base)
        for choice in node.choices:
            if choice.family != "stream":
                continue
            if isinstance(step,Failure):
                return step
            if not step.decision or self._column(step).choose(choice.value) != choice:
                raise ValueError("schedule prefix no longer agrees with domain")
            child = step.children[step.decision.options.index(choice.value)]
            step = self.planner.expand(base,child)
        if isinstance(step,Failure):
            return step
        if step.schedule:
            return step.schedule
        return successors(node,self._column(step))


@dataclass(frozen=True)
class Job(Record):
    key: str
    branch: Branch
    plan: object
    gap: object = None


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

    @property
    def status(self):
        return self.assessment.status

    @property
    def ranking(self):
        return self.assessment.ranking

    @property
    def fastest(self):
        return self.assessment.fastest

    @property
    def formal(self):
        return bool(self.ranking)

    def timeline(self, key):
        return self.evaluations[key].timeline(self.plans[key])


def _candidate_runner(prepared, plan):
    """Pool choices live in the plan key. Reuse the prepared comparison and graph."""
    training = plan.base.training
    runner = CandidateRunner(prepared)
    if training.get("pools") is not None:
        conditions = dict(prepared.snapshot.conditions,pools=training["pools"])
        view = replace(prepared,snapshot=replace(prepared.snapshot,conditions=conditions))
        pools,domains,limits,nodes = _memory(view)
        runner.simulator = type(runner.simulator)(**dict(vars(runner.simulator),pools=pools,
                                                        domains=domains))
        runner.reference = replace(runner.reference,budgets=limits,nodes=nodes)
    if training.get("inflight") is not None:
        # Slots apply to fetch commands, including prefetch reservations.
        limit = count(training["inflight"],"inflight")
        if limit < 1:
            raise InputError("inflight","training",limit,"positive")
        extra = {("fetch",r):limit for r in plan.ranks}
        slots = {**runner.simulator.slots,**extra}
        runner.simulator = type(runner.simulator)(**dict(vars(runner.simulator),slots=slots))
        sequences = []
        for seq in runner.reference.sequences:
            updates = []
            for update in seq.updates:
                bindings = dict(update.get("bindings",{}))
                for rank,program in plan.ranks.items():
                    for fetch in program.fetches:
                        entry = bindings.get(fetch.command,{})
                        request = {**entry.get("slots",{}),("fetch",rank):1}
                        bindings[fetch.command] = dict(entry,slots=request)
                updates.append(dict(update,bindings=bindings))
            sequences.append(replace(seq,updates=updates))
        runner.reference = replace(runner.reference,sequences=sequences)
    return runner


class SearchSession:
    """One owner per request. next_work and commit are also transaction boundaries."""
    def __init__(self, prepared, constraints=None, budget=None, *, registry=None):
        self.prepared = prepared
        self.constraints = freeze(constraints or {})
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
        planner = SchedulePlanner(prepared.machine,policy=self.constraints.get("streams",{}))
        self.inner = ScheduleSpace(planner,self.space.table)
        self.estimator = BoundEstimator(prepared)
        self.root = self.estimator.bounds(self.estimator.root)
        self.devices = len(prepared.machine.devices)
        self.version = digest((prepared.fingerprint,self.constraints))
        self.queue = Frontier([Branch(bound=self.root)])
        self.bases = {}
        self.splits = {}
        self.plans = {}
        self.bindings = {}
        self.active = {}
        self.outcomes = {}
        self.evaluations = {}
        self.pruned = []
        self.history = []
        self.revoked = set()
        self.stopped = None
        self.started = monotonic()

    def snapshot(self):
        return SearchState(self.version,self.queue.snapshot(),self.queue.seed,self.active,
                           self.plans,self.bases,self.outcomes,self.evaluations,self.pruned,
                           self.history,tuple(self.space.table.columns),self.splits,sorted(self.revoked))

    def restore(self, state):
        if state.schema != "D10.v1" or self.version != state.version:
            raise InputError("version","search",state.version,self.version)
        self.queue = Frontier(state.frontier,seed=state.seed)
        for name in ("active","plans","bases","outcomes","evaluations","splits"):
            setattr(self,name,dict(getattr(state,name)))
        self.bindings = {plan.schedule.fingerprint:key for key,plan in self.plans.items()}
        self.pruned = list(state.pruned)
        self.history = list(state.history)
        self.space.table.columns = dict.fromkeys(state.columns)
        self.revoked = set(state.revoked)
        self.started = monotonic()
        self.stopped = None

    def _outer(self, node):
        gen = self.space.generate()
        try:
            column = next(gen)
            for choice in node.choices:
                if column.choose(choice.value) != choice:
                    raise ValueError("training prefix no longer agrees with domain")
                column = gen.send(choice.value)
            return successors(node,column)
        except StopIteration as end:
            training = end.value
        if isinstance(training,Failure):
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
        gap = conversion_gap(self.prepared.task,_rules(base,self.prepared.catalog),
                             self.prepared.snapshot.conditions.get("acceptance"),
                             self.prepared.keys.prediction)
        if gap and gap.status == "REJECTED":
            return replace(gap,work=base.work)
        bound = self.estimator.bounds(self.estimator.facts(base,node.bound.lower))
        inner = replace(node,split=split,training=key,bound=bound)
        if "schedule" in self.constraints:
            schedule = self.constraints["schedule"]
            if not isinstance(schedule,Schedule):
                raise InputError("schedule","schedule",required="complete Schedule")
            children = (replace(inner,schedule=schedule),)
        elif bound.failures:
            children = (inner,)
        else:
            seeds = self.inner.seeds(base,inner)
            children = (*seeds,inner)
        self.splits[split] = key
        return children

    def _job(self, node):
        base = self.bases[node.training]
        schedule = self.inner.expand(base,node)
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
        gap = conversion_gap(self.prepared.task,_rules(base,self.prepared.catalog),
                             self.prepared.snapshot.conditions.get("acceptance"),
                             self.prepared.keys.prediction)
        bound = self.estimator.scheduled(compiled,node.bound)
        return Job(actual,replace(node,bound=bound),compiled,gap)

    def _failure(self, node, failure):
        key = digest(("static",node))
        parent = node.parent if isinstance(node,Remaining) else node
        hard = failure.status == "REJECTED" and failure.reason not in ("schema","missing_implementation")
        self.outcomes[key] = Outcome(key,node.split,parent.key,failure.status,node.bound,
                                     evidence=failure,necessary=hard)

    def _limit(self):
        for field,value in (("candidates",len(self.evaluations)+len(self.active)),
                            ("expansions",len(self.history)),
                            ("wall_ns",int((monotonic()-self.started)*NS_PER_SECOND))):
            maximum = self.budget.get(field)
            if maximum is not None and value >= maximum:
                return field

    def advance(self, reserve=None):
        """Replace one entry. A reservation callback can refuse without losing the cursor."""
        node = self.queue.peek()
        ordered = finalists(self.outcomes.values())
        threshold = cutoff(ordered,self.k)
        try:
            if node.bound.failures:
                result = node.bound.failures[0]
            elif node.bound.prune(threshold):
                result = Region("PRUNED",node.bound,node.split,node,threshold,
                                tuple(row.key for row,_ in ordered[:self.k]))
            elif isinstance(node,Remaining):
                result = node.advance()
            elif node.training is None:
                result = self._outer(node)
            else:
                result = self._job(node)
                if isinstance(result,Job) and result.branch.bound.prune(threshold):
                    result = Region("PRUNED",result.branch.bound,node.split,node,threshold,
                                    tuple(row.key for row,_ in ordered[:self.k]))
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
            self.stopped = self._limit()
            if self.stopped:
                return None
            job = self.advance(reserve)
            if job:
                return job

    def evaluate(self, job):
        return _candidate_runner(self.prepared,job.plan).evaluate(job.plan)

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


class CostModel(ReplayModel):
    def replay(self, prepared, base, schedule):
        if any(isinstance(v,Failure) for v in (prepared,base,schedule)):
            return super().replay(prepared,base,schedule)
        if not set(base.training).intersection(("pools","inflight")):
            return super().replay(prepared,base,schedule)
        registry = prepared.require_registry(self.registry)
        if isinstance(registry,Failure):
            return super().replay(prepared,base,schedule)
        plan = PlanCompiler(prepared,registry=registry).bind(base,schedule)
        if isinstance(plan,Failure):
            return CandidateRunner(prepared).evaluate(plan)
        return _candidate_runner(prepared,plan).evaluate(plan)

    def optimize(self, prepared, constraints=None, budget=None):
        if isinstance(prepared,Failure):
            return prepared
        registry = prepared.require_registry(self.registry)
        if isinstance(registry,Failure):
            return registry
        try:
            session = SearchSession(prepared,constraints,budget,registry=registry)
            issue = CandidateRunner(prepared).reference.check()
            return issue or session.run()
        except InputError as exc:
            return replace(exc.failure,work=prepared.work)
        except (KeyError,IndexError,ValueError,TypeError,AttributeError) as exc:
            return Failure("INVALID_INPUT","configuration","search",actual=str(exc),work=prepared.work)
