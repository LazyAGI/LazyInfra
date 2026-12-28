"""Deterministic two-level search over training plans and schedules."""
from collections import Counter
from contextlib import nullcontext
from heapq import heappop, heappush
from dataclasses import replace
from hashlib import file_digest
from operator import attrgetter
from numbers import Real
from pathlib import Path
import sqlite3
from time import monotonic

from ..common.contracts import Failure, Incompatible, FrozenRecord, check, count, digest, freeze, validate
from ..common.units import NS_PER_SECOND
from ..evaluation.evaluation import Evaluation
from ..evaluation.replay import CandidateRunner, precision_gap
from ..prediction import CostModel as CostModel
from ..planning.executable import PlanCompiler, PlanVerifier
from ..planning.columns import MemoryLimit, Projection, checked
from ..planning.archive import load_schedule, signature
from ..planning.cp_sat import feedback, propose, VERSION, WINDOW, SEED
from ..planning.schedule import Schedule, SchedulePlanner, canonical_policy, constrain
from .bounds import BoundEstimator
from .candidates import CandidateSpace, split_identity, apply_rule
from .frontier import Branch, Frontier
from .history import Binary, Entry, History, Results, candidate_score, resolve, score
from .selection import Outcome, Region, assess, ranking_cutoff


def _admitted(value):
    if isinstance(value, Failure) and value.reason == "host_memory":
        raise MemoryLimit(value)
    return value


def _expand(node, columns):
    """Check every saved choice and return the next children or the completed domain value."""
    choices = iter(node.choices)
    try:
        column = next(columns)
        for choice in choices:
            check(column.choose(choice.value) == choice, "decision prefix no longer agrees with domain")
            column = columns.send(choice.value)
        return node.advance(column)
    except StopIteration as end:
        check(isinstance(end.value, Failure) or next(choices, None) is None, "decision prefix longer than domain")
        return end.value


class Job(FrozenRecord):
    key: str
    branch: Branch
    plan: object
    gap: object = None

    def evaluate(self, prepared):
        owner = self.__dict__.get("_reservation")
        reservation = owner() if owner else None
        with reservation.execution() if reservation else nullcontext():
            return CandidateRunner(prepared, self.plan).evaluate(self.plan)


class SearchState(FrozenRecord):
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
    progress: object
    schema: str = "D10.v2"
    elapsed_ns: int = 0


def _winner(evaluations, keys):
    def scores():
        for key in keys:
            if key in evaluations:
                if hasattr(evaluations, "score"):
                    yield evaluations.score(key)
                else:
                    yield candidate_score(evaluations[key], key)
    best = min(filter(None, scores()), default=None)
    return best[-1] if best else None


class SearchResult(FrozenRecord):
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
    schema: str = "D10.v2"

    status = property(attrgetter("assessment.status"))
    ranking = property(attrgetter("assessment.ranking"))
    fastest = property(attrgetter("assessment.fastest"))

    @property
    def formal(self):
        return bool(self.ranking)

    def timeline(self, key):
        return self.evaluations[key].timeline(self.plans[key])

    @property
    def best_key(self):
        return _winner(self.evaluations, (k for k,row in self.outcomes.items() if row.status != "INCOMPLETE"))

    @property
    def best_schedule(self):
        key = self.best_key
        return self.plans[key].schedule if key else None


class SearchSession:
    """One owner per request. Fixed locks may precede feedback-driven proposals.

    Pass schedules in proposal order for a single training configuration, as
    Schedule objects or paths to canonical snapshots. Paths are checked against
    their original content when read, so large locks need not all stay resident.
    """
    def __init__(self, prepared, constraints=None, budget=None, *, registry=None, history_cache=1,
                 schedules=(), continue_search=False):
        self.prepared = prepared
        from ..task.prepare import reject_timings
        reject_timings(constraints)
        reject_timings(budget, "budget")
        options = dict(constraints or {})
        if "schedule" in options:
            validate(isinstance(options["schedule"], Schedule), "schedule", "constraints", required="complete Schedule")
            reject_timings(options["schedule"].policy, "schedule")
        if "placement" in prepared.graph.metadata:
            options.setdefault("training", prepared.task["placement"])
        for field in ("training", "fixed"):
            if "schedule" in options.get(field, {}):
                options[field] = dict(options[field], schedule=canonical_policy(options[field]["schedule"]))
        if "streams" in options:
            options["streams"] = canonical_policy(options["streams"])
        self.devices = prepared.device_count(options.get("training"))
        if options.get("fixed"):
            prepared.device_count({**options.get("training", {}), **options["fixed"]})
        self.constraints = freeze(options)
        maxima = dict(per_config=8, combinations=32, bases=4, solves=16)
        limits = dict(maxima, deterministic=0.2)
        limits.update(budget or {})
        global_limits = ("candidates", "expansions", "wall_ns")
        unknown = limits.keys() - {*maxima, "deterministic", *global_limits}
        validate(not unknown, "unknown", "budget", tuple(unknown))
        limit = limits["deterministic"]
        validate(isinstance(limit, Real) and type(limit) is not bool and 0 <= limit <= 0.2, "range", "deterministic")
        for key, high in maxima.items():
            validate(int(key != "solves") <= count(limits[key]) <= high, "range", key, limits[key], high)
        self.budget = freeze(limits)
        validate(type(options.get("full", False)) is bool and type(continue_search) is bool,
                 "boolean", "full/continue_search")
        self.k = None if options.get("full") else options.get("k", 1)
        validate(self.k is None or type(self.k) is int and self.k > 0, "range", "k", self.k, "positive integer")
        for field in global_limits:
            if self.budget.get(field) is not None:
                count(self.budget[field],field)
        self.compiler = PlanCompiler(prepared,registry=registry)
        self.space = CandidateSpace(prepared,self.constraints,self.compiler)
        self.planner = SchedulePlanner(prepared.machine, policy=self.constraints.get("streams", {}),
                                       reserve=prepared.snapshot.constraints["reserve_bytes"],
                                       performance=prepared.performance)
        self.compiled_bounds = {}
        self.estimator = BoundEstimator(prepared)
        self.root = self.estimator.root
        policy = "D10.v2-policy9" if prepared.snapshot.row_block else "D10.v2-policy8"
        self.version = signature((policy, prepared.fingerprint, prepared.keys.prediction,
                               self.constraints, self.budget, VERSION, SEED, WINDOW),
                               ordinary=not prepared.snapshot.row_block)
        self.schedules = tuple(schedules)
        self.continue_search = continue_search
        if self.schedules:
            validate("training" in options and "schedule" not in options, "schedule", "training")
            validate(len(self.schedules) <= limits["per_config"], "range", "per_config")
            keys = []
            for lock in self.schedules:
                if isinstance(lock, Schedule):
                    reject_timings(lock.policy, "schedule")
                    keys.append(signature(lock, ordinary=lock.ordinary))
                else:
                    with Path(lock).open("rb") as source:
                        keys.append(file_digest(source, "sha256").hexdigest())
            self.schedule_keys = tuple(keys)
            self.version = digest((self.version, self.schedule_keys, continue_search))
        self.queue = Frontier([Branch(bound=self.root)])
        self.archive = History(history_cache)
        self.recipes = {}
        self._reset()

    def _reset(self, state=None):
        """Create fresh mutable collections both at startup and on journal recovery."""
        for name in ("active", "bases", "outcomes", "splits"):
            setattr(self, name, dict(getattr(state, name, ())))
        self.plans = Results(state.plans if state else ())
        self.evaluations = Results(state.evaluations if state else (), evaluation=True)
        self.progress = {k: dict(v) for k, v in state.progress.items()} if state else {}
        self.pruned = list(state.pruned) if state else []
        self.history = list(state.history) if state else []
        self.revoked = set(state.revoked) if state else set()
        self.stopped = None
        self.started = monotonic() - (state.elapsed_ns / NS_PER_SECOND if state else 0)

    def snapshot(self, *, frontier=True, _journal=False):
        queued = self.queue.snapshot() if frontier else ()
        bases = self.bases if _journal else {k: resolve(v) for k, v in self.bases.items()}
        elapsed = 0 if _journal or self.budget.get("wall_ns") is None else self.elapsed_ns()
        return SearchState(self.version,queued,self.queue.seed,self.active,
                           self.plans.snapshot(),bases,self.outcomes,self.evaluations.snapshot(),self.pruned,
                           self.history, tuple(self.space.table.columns), self.splits, sorted(self.revoked), self.progress,
                           elapsed_ns=elapsed)

    def elapsed_ns(self):
        return int((monotonic() - self.started) * NS_PER_SECOND)

    def matches(self, plan, evaluation):
        if not isinstance(evaluation, Evaluation) or evaluation.plan != plan.fingerprint or (
                evaluation.schedule is not None and evaluation.schedule != plan.schedule):
            return False
        runner = CandidateRunner(self.prepared, plan)
        return (evaluation.reference == runner.timed_reference(plan)
                or not evaluation.records and evaluation.reference == runner.reference)

    def _outcome(self, key, branch, evaluation, evidence, revoked):
        snapshot = self.prepared.snapshot
        acceptance = evaluation.reference.qualification
        qualified = (evaluation.formal and snapshot.formal_inputs_ready and not revoked
                     and not isinstance(evidence, Failure)
                     and acceptance == snapshot.conditions["acceptance"])
        status = "PENDING" if evaluation.status == "FEASIBLE" and not qualified else evaluation.status
        interval = evaluation.reference.interval
        if qualified and interval is None and acceptance:
            interval = acceptance.get("interval_ns")
        order = (*branch.key, score(evaluation, key)[1:])
        return Outcome(key, branch.split, order, status, branch.bound, evaluation.step_ns,
                       qualified, interval, evidence)

    def restore(self, state):
        validate(state.schema == "D10.v2" and self.version == state.version, "version", "search", state.version, self.version)
        active = set(state.active)
        validate(active.isdisjoint(state.outcomes) and active <= state.plans.keys() <= active | state.outcomes.keys()
                 and state.evaluations.keys() <= state.plans.keys(), "inconsistent", "search.plans")
        plans = Results(state.plans)
        evaluations = Results(state.evaluations, evaluation=True)
        issued = {key: node for action, node, key in state.history if action == "lease"}
        revoked = set(state.revoked)
        for key in state.outcomes.keys() - evaluations.entries.keys():
            row = state.outcomes[key]
            validate(row.key == key and isinstance(row.evidence, Failure) and row.status == row.evidence.status
                     and row.step_ns is None and row.qualified is False, "inconsistent", "search.failure", key)
        for key, entry in evaluations.entries.items():
            row = state.outcomes.get(key)
            validate(row and key in issued and type(row.qualified) is bool, "inconsistent", "search.outcome", key)
            binary = (isinstance(entry, Entry) and isinstance(entry.stored, Binary)
                      and plans.entries.get(key) is entry)
            evaluation = entry.metadata(verify=True) if binary else state.evaluations[key]
            branch = replace(issued[key], bound=row.bound)
            expected = self._outcome(key, branch, evaluation, row.evidence, key in revoked)
            # Withdrawal after commit preserves the original acceptance interval.
            if key in revoked and expected.interval is None and row.interval is not None:
                acceptance = evaluation.reference.qualification or {}
                expected = replace(expected, interval=acceptance.get("interval_ns"))
            validate(row == expected, "inconsistent", "search.outcome", key)
            gap = isinstance(row.evidence, Failure)
            if binary:
                saved = entry.stored
                validate(saved.candidate == key and saved.base == entry.base.fingerprint
                         and saved.origin == saved.receipt() and (gap or row.evidence == saved.summary),
                         "inconsistent", "search", key)
                plans[key] = evaluations[key] = entry.attach(self.archive)
                continue
            plan = state.plans.get(key)
            validate(plan and key == plan.schedule.fingerprint and self.matches(plan, evaluation)
                     and (gap or row.evidence == evaluation.summary),
                     "inconsistent", "search", key)
            entry = plans.entries[key]
            if not isinstance(entry, Entry) or entry.archive is not self.archive:
                verified = checked(PlanVerifier().checkExecutable(plan))
                entry = self.archive.stage(key, verified, evaluation)
                plans[key] = evaluations[key] = entry
        for key, job in state.active.items():
            validate(key in issued and replace(issued[key], bound=job.branch.bound) == job.branch,
                     "inconsistent", "lease", key)
            stored = state.plans[key]
            plan = checked(PlanVerifier().checkExecutable(job.plan))
            if stored is not job.plan:
                stored = checked(PlanVerifier().checkExecutable(stored))
                validate(stored == plan, "inconsistent", "lease", key)
            validate(key == job.key == plan.schedule.fingerprint, "inconsistent", "lease", key)
            plans[key] = plan
        active = {key: replace(job, plan=plans[key]) for key, job in state.active.items()}
        state = replace(state, plans=plans.snapshot(), evaluations=evaluations.snapshot(), active=active)
        self.queue = Frontier(state.frontier, seed=state.seed)
        self._reset(state)
        self.space.table.columns = dict.fromkeys(state.columns)

    def _outer(self, node):
        training = _admitted(_expand(node, self.space.generate()))
        if isinstance(training, (tuple, Failure)):
            return training
        fixed = {k: v for k, v in self.planner.policy.items() if k in ("locks", "threads")}
        if fixed:
            training = dict(training, schedule=constrain(training.get("schedule", {}), fixed,
                                                         machine=self.prepared.machine))
        config = digest(training)
        if config in self.progress:
            return ()
        graph = self.prepared.graph.at(training.get("sequence", 0), training.get("attempt", 0))
        queue = [(0, (), training)]
        selected, attempts, splits = [], [], {}
        while queue and len(attempts) < self.budget["combinations"] and len(selected) < self.budget["bases"]:
            changes, path, inputs = heappop(queue)
            key = digest(inputs)
            if key not in self.bases:
                self.bases[key] = _admitted(self.compiler.lower(graph, inputs))
            if key not in self.recipes:
                self.recipes[key] = freeze(inputs)
            base = resolve(self.bases[key])
            if isinstance(base, Failure) and base.reason == "unbound":
                item = base.required[0]
                try:
                    options = self.space.table.column("communication", (item.family, item.key), item.options)
                except Incompatible as exc:
                    attempts.append((path, key, exc.failure))
                    continue
                for i, value in enumerate(options.options):
                    heappush(queue, (changes + bool(i), (*path, i), apply_rule(inputs, item, value)))
                continue
            if not isinstance(base, Failure):
                gap = precision_gap(self.prepared, base)
                if gap and gap.status == "REJECTED":
                    base = replace(gap, work=base.work)
            attempts.append((path, key, base if isinstance(base, Failure) else None))
            if isinstance(base, Failure):
                continue
            only = "training" in self.constraints and not queue and len(attempts) == 1
            identity = base.fingerprint if only else split_identity(base)
            if identity not in self.splits and identity not in splits:
                selected.append(key)
                splits[identity] = key
        lock = self.constraints.get("schedule")
        if lock is not None:
            selected.sort(key=lambda key: not resolve(self.bases[key]).matches_lock(lock,self.prepared))
        # Each queued path still represents a subtree, even if every leaf
        # inspected so far failed. Only complete combinations consume budget.
        self.splits.update(splits)
        if self.schedules:
            validate(len(selected) == 1, "schedule", "training", len(selected), 1)
        self.progress[config] = dict(bases=tuple(selected), attempts=tuple(attempts), solves=0, simulations=0,
                                     remaining=tuple(path for _,path,_ in sorted(queue)),
                                     rejected=(), closed=(), notes=(), truncated=bool(queue))
        return replace(node, split=config, training=selected[0] if selected else None, initial=0)

    def _next(self, node):
        state = self.progress[node.split]
        keys = state["bases"]
        turn = node.initial + 1
        if self.schedules:
            if turn < len(self.schedules):
                return (replace(node, initial=turn, bound=self.root),)
            if not self.continue_search:
                return ()
        if "schedule" in self.constraints or len(state["closed"]) >= len(keys):
            return ()
        while keys[turn % len(keys)] in state["closed"]:
            turn += 1
        if (state["simulations"] >= self.budget["per_config"] or
                turn >= len(keys) and state["solves"] >= self.budget["solves"]):
            state["truncated"] = True
            return ()
        return (replace(node, training=keys[turn % len(keys)], initial=turn, bound=self.root),)

    def _plan(self, node, base, state):
        if node.initial < len(self.schedules):
            lock = self.schedules[node.initial]
            if not isinstance(lock, Schedule):
                from ..task.prepare import reject_timings
                ordinary = base.packed is None
                lock = load_schedule(lock, ordinary=ordinary)
                validate(signature(lock, ordinary=ordinary) == self.schedule_keys[node.initial], "version", "schedule")
                reject_timings(lock.policy, "schedule")
            return lock
        if "schedule" in self.constraints:
            return self.constraints["schedule"]
        if node.initial < len(state["bases"]):
            return self.planner.initial(base)
        prior = [key for kind, entry, key in self.history if kind == "lease" and entry.training == node.training]
        rejected = [(s, f) for s, f in state["rejected"] if s.base == base.fingerprint]
        domain = self.planner.domain(base)
        reports = [k for k in prior if k in self.evaluations and self.outcomes[k].status != "INCOMPLETE"]
        winner = _winner(self.evaluations, reports)
        if not prior and not rejected or not hasattr(domain, "ends"):
            seed = domain.initial(relax=True)
        seed_key = winner or (prior[0] if prior else None)
        if seed_key:
            seed = self.plans.schedule(seed_key)
        elif rejected:
            seed = rejected[0][0]
        # The solver projects one prior queue at a time. Preserve seed identity
        # for the exact outside-window checks and never pin all prior schedules.
        def previous(item):
            if isinstance(item, Schedule):
                return item
            return seed if item == seed_key else self.plans.schedule(item)

        seen = Projection((*prior, *(s for s, _ in rejected)), previous)
        if prior:
            focus = feedback(domain, self.evaluations.feedback(reports[-1])) if reports else ()
        elif rejected:
            focus = tuple(domain.index.get(k, k) for k in rejected[0][1].causes
                          if type(k) is int or k in domain.index)
        else:
            conflict = next(f for kind, entry, f in self.history if kind == "failure" and entry.training == node.training)
            focus = (conflict.actual,)
        blocked = ()
        if domain.multiqueue and not winner and node.initial // len(state["bases"]) == 1 and reports:
            for run in self.evaluations.feedback(reports[0]):
                if run.failure and run.failure.reason == "deadlock":
                    ids = (getattr(cause, "instruction", cause) for cause in run.failure.causes)
                    blocked = tuple(domain.index.get(i, i) for i in ids
                                    if (type(i) is int and i in domain.ids) or i in domain.index)
                    break
        # Keep the selected schedule and feedback while making room for
        # the next bound plan. Committed entries remain readable on disk.
        self.archive.trim(reserve=1)
        candidate, info = propose(domain, seed, seen,
                                  self.budget["solves"] - state["solves"], machine=self.prepared.machine,
                                  turn=node.initial // len(state["bases"]) - 1, focus=focus,
                                  limit=self.budget["deterministic"], blocked=blocked)
        state["solves"] += len(info["calls"])
        state["notes"] = (*state["notes"], info)
        if info.get("reason") or any(status in ("UNKNOWN", "FEASIBLE") for _, status in info["calls"]):
            state["truncated"] = True
        if not candidate and (len(domain.ids) > WINDOW or info.get("shared_issuer")) and info["calls"]:
            return ()
        return candidate

    def _job(self, node):
        state = self.progress[node.split]
        base = resolve(self.bases[node.training])
        if node.training not in self.compiled_bounds:
            self.compiled_bounds[node.training] = self.estimator.compiled(base, node.bound)
        bound = self.compiled_bounds[node.training]
        if "training" in self.constraints or self.estimator.bindings:
            bound = replace(bound, failures=())
        elif bound.failures:
            state["closed"] = (*state["closed"], node.training)
            return bound.failures[0]
        schedule = _admitted(self._plan(node, base, state))
        if not isinstance(schedule, Schedule):
            if schedule is None or isinstance(schedule, Failure) and schedule.location != "initial":
                state["closed"] = (*state["closed"], node.training)
            return schedule or ()
        compiled = _admitted(self.compiler.bind(base,schedule))
        if isinstance(compiled,Failure):
            state["rejected"] = (*state["rejected"], (schedule, compiled))
            return compiled
        key = compiled.schedule.fingerprint
        if key in self.plans:
            return ()
        gap = precision_gap(self.prepared, base)
        return Job(key, replace(node, bound=self.estimator.scheduled(compiled, bound)), compiled, gap)

    def record_failure(self, key, node, failure):
        hard = (failure.status == "REJECTED" and failure.location != "initial"
                and failure.reason not in ("schema", "missing_implementation"))
        self.outcomes[key] = Outcome(key, node.split, node.key, failure.status, node.bound,
                                     evidence=failure, necessary=hard)
        return self.outcomes[key]

    def limit(self, **usage):
        for field, value in usage.items():
            maximum = self.budget.get(field)
            if maximum is not None and value >= maximum:
                return field

    def advance(self, reserve=None):
        """Replace one entry. A reservation callback can refuse without losing the cursor."""
        node = self.queue.peek()
        ordered, threshold = ranking_cutoff(self.outcomes.values(), self.k)
        checkpoint = self.progress[node.split].copy() if node.split in self.progress else None
        try:
            if node.bound.failures:
                result = node.bound.failures[0]
            elif not self._fixed(node) and node.bound.prune(threshold):
                basis = tuple(row.key for row, _ in ordered[:self.k])
                result = Region("PRUNED", node.bound, node.split, node, threshold, basis)
            elif node.column:
                result = node.advance(node.column)
            elif node.training is None:
                result = self._outer(node)
            else:
                result = self._job(node)
        except MemoryLimit:
            # No exchange has occurred. Preserve committed results and the
            # exact next proposal, including its remaining solve budget.
            if checkpoint is not None:
                self.progress[node.split] = checkpoint
            raise
        except Incompatible as exc:
            result = exc.failure
            if node.split is not None:
                state = self.progress[node.split]
                state["closed"] = (*state["closed"], node.training)
        outer = result if isinstance(result, Branch) else None
        if outer:
            result = (outer,) if outer.training else ()
        children = result if isinstance(result,tuple) else ()
        if isinstance(result, Job) and node.initial + 1 < len(self.schedules):
            # Only an already locked successor can enter the frontier before
            # commit. The last lock's settlement resumes adaptive proposals.
            children = self._next(node)
        if node.split is not None and (isinstance(result, Failure) or result == ()):
            children = self._next(node)
        if not self.queue.exchange(node,children,reserve):
            if checkpoint is not None:
                self.progress[node.split] = checkpoint
            if outer:
                state = self.progress.pop(outer.split)
                self.splits = {k: v for k, v in self.splits.items() if v not in state["bases"]}
            self.stopped = "storage"
            return None
        if outer:
            failures = []
            for path, key, issue in self.progress[outer.split]["attempts"]:
                if issue:
                    branch = replace(outer, training=key)
                    self.record_failure(digest(("combination", outer.split, path)), branch, issue)
                    failures.append(issue)
            if failures and not children:
                # A rejected alternative is not an exclusion proof for a pending one.
                first = next((i for i,f in enumerate(failures) if f.status != "REJECTED"), 0)
                issue = failures.pop(first)
                self.history.append(("failure", node, replace(issue, causes=(*issue.causes, *failures))))
                return None
        if isinstance(result,Job):
            self.active[result.key] = result
            self.plans[result.key] = result.plan
            self.history.append(("lease",node,result.key))
            return result
        if isinstance(result, Region):
            self.pruned.append(result)
            self.history.append(("prune", node, result.basis))
        elif isinstance(result, Failure):
            self.record_failure(digest(("static", node)), node, result)
            self.history.append(("failure", node, result))
        else:
            self.history.append(("expand" if children else "duplicate", node, children))

    def cancel(self):
        self.stopped = "cancelled"

    def _fixed(self, node):
        return node.initial is not None and node.initial < len(self.schedules)

    def next_work(self, reserve=None, *, limit=None, stop_at=None):
        while self.queue and not self.stopped and (stop_at is None or len(self.history) < stop_at):
            if self.active and not self._fixed(self.queue.peek()):
                return None
            self.stopped = limit() if limit else self.limit(
                candidates=len(self.evaluations) + len(self.active),
                expansions=len(self.history),
                wall_ns=self.elapsed_ns())
            if not self.stopped and (job := self.advance(reserve)):
                return job

    def evaluate(self, job):
        return job.evaluate(self.prepared)

    def _assessment(self, frontier):
        regions = list(self.pruned)
        # Snapshots order mappings by key. Match that order before freezing
        # regions and outcomes into tuples, including tied pending candidates.
        inflight = (self.active[key].branch for key in sorted(self.active))
        for status, entries in (("FRONTIER", frontier), ("INFLIGHT", inflight)):
            regions.extend(Region(status, entry.bound, entry.split, entry) for entry in entries)
        for key in sorted(self.progress):
            state = self.progress[key]
            if state["truncated"]:
                regions.append(Region("FRONTIER", self.root, key, state["remaining"]))
        outcomes = (self.outcomes[key] for key in sorted(self.outcomes))
        return assess(outcomes, regions, devices=self.devices, tokens=self.root.tokens, k=self.k)

    def _reopen(self):
        for item in self._assessment(self.queue.snapshot()).reopened:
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

    def finish(self, job):
        del self.active[job.key]
        self.progress[job.branch.split]["simulations"] += 1
        if job.branch.initial + 1 >= len(self.schedules):
            self.queue.extend(self._next(job.branch))

    def commit(self, job, evaluation, *, _issued=None):
        active = self.active.get(job.key)
        check(active is job or active == job, "no matching lease")
        if _issued is None:
            check(self.matches(job.plan, evaluation), "foreign evaluation")
        result = self._outcome(job.key, job.branch, evaluation, job.gap or evaluation.summary, job.key in self.revoked)
        for record in evaluation.records:
            if record.failure and record.failure.reason in ("host_memory", "storage"):
                raise MemoryLimit(record.failure)
        try:
            saved = self.archive.stage(job.key, job.plan, evaluation, issued=_issued)
        except (sqlite3.Error, OSError, MemoryError) as exc:
            reason = "host_memory" if isinstance(exc, MemoryError) else "storage"
            raise MemoryLimit(Failure("INCOMPLETE", reason, "history", actual=str(exc),
                                      work=job.plan.base.work)) from exc
        self.evaluations[job.key] = self.plans[job.key] = saved
        self.archive.remember(saved, job.plan, evaluation)
        self.outcomes[job.key] = result
        self.finish(job)
        if result.status != "REJECTED":
            self.queue.finish_seed()
        if result.contradiction:
            self._reopen()
        return result

    def result(self):
        frontier = self.queue.snapshot()
        summary = self._assessment(frontier)
        coverage = Counter(item.status for item in self.outcomes.values())
        coverage.update(evaluated=len(self.evaluations),frontier=len(self.queue),
                        inflight=len(self.active),speed_pruned=len(self.pruned),
                        splits=len(self.splits), expansions=len(self.history),
                        solves=sum(x["solves"] for x in self.progress.values()),
                        combinations=sum(len(x["attempts"]) for x in self.progress.values()))
        coverage["implementations"] = {k:dict(checked=x["attempts"], remaining=x["remaining"])
                                       for k,x in self.progress.items()}
        coverage["truncated"] = bool(self.queue) or any(x["truncated"] for x in self.progress.values())
        coverage["windows"] = tuple(n for k in sorted(self.progress) for n in self.progress[k]["notes"])
        coverage["proposals"] = tuple(k for action, entry, k in self.history if action == "lease")
        return SearchResult(self.prepared.snapshot.source,self.prepared.keys,self.prepared.work,
                            self.space.restrictions,tuple(self.space.table.columns),summary,
                            self.outcomes,self.evaluations.snapshot(),self.plans.snapshot(),frontier,
                            self.active,self.pruned,self.history,coverage,self.stopped)

    def run(self):
        while job := self.next_work():
            self.commit(job, self.evaluate(job))
        return self.result()
