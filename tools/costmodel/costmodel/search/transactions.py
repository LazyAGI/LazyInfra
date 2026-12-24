"""Durable batch ownership, ordered result settlement and retry for SearchSession."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from multiprocessing import get_context
from time import time_ns
from uuid import uuid4

from ..common.contracts import Failure, InputError, Record, count, digest, freeze
from ..evaluation.evaluation import Evaluation
from ..planning.executable import ExecutablePlan
from .invalidation import rescreen, seed_revision
from .search import SearchState, _candidate_runner
from .search_journal import Journal, StoredFrontier
from .selection import Outcome, cutoff, finalists


@dataclass(frozen=True)
class Policy(Record):
    batch: int = 1
    seed: int = 0
    attempts: int = 2
    lease_ns: int = 300_000_000_000

    def __post_init__(self):
        super().__post_init__()
        if min(self.batch, self.attempts, self.lease_ns) == 0:
            raise ValueError("batch, attempts and lease_ns must be positive")


@dataclass(frozen=True)
class Lease(Record):
    run: str
    key: str
    batch: int
    order: int
    slot: int
    generation: int
    attempt: int
    expires_ns: int


@dataclass(frozen=True)
class Ticket(Record):
    lease: Lease
    state: str = "RUNNING"
    summary: object = None
    failure: object = None


def _worker(prepared, job):
    # One process owns the complete plan, including every rank and replay sequence.
    return _candidate_runner(prepared, job.plan).evaluate(job.plan)


class ResultStore:
    """One controller thread. Workers receive immutable inputs, never the store.

    Opening an existing search recovers its last durable boundary. An outstanding
    issuance counts even when no worker saw it. Clock values are absolute ns.
    """
    def __init__(self, path, session, policy=Policy(), *, memory=128, spill=None,
                 clock=time_ns, fault=None, previous=None):
        if not count(memory, "memory"):
            raise ValueError("memory must hold the head")
        if spill is not None:
            count(spill, "spill")
        self.memory, self.spill = memory, spill
        self.session = session
        self.policy = policy
        self.clock = clock
        self.fault = fault
        self.previous = previous
        self.identity = freeze(dict(schema="D11.v1", version=session.version, budget=session.budget,
                                    prior=digest(previous) if previous is not None else None,
                                    policy=policy, limits=session.prepared.snapshot.conditions["limits"]))
        self.buffer = {}
        self.journal = Journal(path)
        try:
            state = self.journal.restore()
            if state is None:
                self._create()
            else:
                self._load(state)
                self._recover()
        except BaseException:
            self.close()
            raise

    def _create(self):
        if self.session.active or self.session.evaluations:
            raise ValueError("new searches require an unissued session")
        self.run_id = uuid4().hex
        self.tickets = {}
        self.settled = []
        self.batch = -1
        self.wall_start = self.clock()
        self.paused_at = None
        self.conflicts = {}
        self.invalidations = []
        self.reused = {}
        self.qualification_withdrawn = False
        if self.previous is not None:
            prior = self.previous.coverage.get("transactions", {})
            self.qualification_withdrawn = (prior.get("qualification_withdrawn", False)
                                            and self.previous.keys.formal == self.session.prepared.keys.formal)
            reopened = seed_revision(self.session, self.previous)
            self.invalidations.append(("revision", self.previous.keys, reopened))
        queue = self.session.queue
        if self.spill is not None and len(queue) > self.memory + self.spill:
            raise ValueError("initial queue exceeds storage")
        with self.journal.transaction():
            self.session.queue = StoredFrontier(self.journal, queue.seed, self.memory, self.spill)
            self.session.queue.extend(queue.snapshot())
            self._write("initialize")
            self.journal.checkpoint()

    def _load(self, state):
        if state["identity"] != self.identity:
            raise InputError("version", "journal", state["identity"], self.identity)
        self.run_id = state["run"]
        self.tickets = dict(state["tickets"])
        self.settled = list(state["settled"])
        self.batch = state["batch"]
        self.wall_start = state["wall_start"]
        self.paused_at = state["paused_at"]
        self.conflicts = dict(state["conflicts"])
        self.invalidations = list(state["invalidations"])
        self.reused = dict(state["reused"])
        self.qualification_withdrawn = state["qualification_withdrawn"]
        snapshot = SearchState(**{f.name: state[f.name] for f in fields(SearchState)})
        self.session.restore(snapshot)
        self.session.queue = StoredFrontier(self.journal, snapshot.seed, self.memory, self.spill)
        self.session.stopped = state["stopped"]
        if self._ranking() != state["ranking"]:
            raise ValueError("inconsistent restored ranking")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.buffer.clear()
        self.journal.close()

    @property
    def elapsed_ns(self):
        now = self.paused_at if self.paused_at is not None else self.clock()
        return max(0, now - self.wall_start)

    @property
    def coverage(self):
        return freeze(dict(reserved=len(self.tickets), settled=len(self.settled),
                           attempts=sum(t.lease.attempt for t in self.tickets.values()),
                           retries=sum(t.state == "RETRY" for t in self.tickets.values()),
                           running=sum(t.state == "RUNNING" for t in self.tickets.values()),
                           qualification_withdrawn=self.qualification_withdrawn,
                           wall_ns=self.elapsed_ns, hot=len(self.session.queue.hot),
                           spilled=self.session.queue.spilled))

    def checkpoint(self):
        with self.journal.transaction():
            return self.journal.checkpoint()

    def _ranking(self):
        ordered = finalists(self.session.outcomes.values())
        return tuple((item.key, item.step_ns, tie) for item, tie in ordered), cutoff(ordered, self.session.k)

    def _write(self, kind, detail=None):
        # The queue already lives in this SQL transaction. Its stamp and ordering
        # mode are part of the log patch, so restore never enqueues an item twice.
        # Avoid materializing all spill rows for each internal transaction.
        session = self.session
        snapshot = SearchState(session.version, (), session.queue.seed, session.active,
                               session.plans, session.bases, session.outcomes, session.evaluations,
                               session.pruned, session.history, tuple(session.space.table.columns),
                               session.splits, sorted(session.revoked))
        state = {field.name: getattr(snapshot, field.name) for field in fields(snapshot)}
        state.update(frontier=(), identity=self.identity, run=self.run_id, tickets=self.tickets,
                     settled=self.settled, batch=self.batch, wall_start=self.wall_start,
                     paused_at=self.paused_at, conflicts=self.conflicts, stopped=self.session.stopped,
                     ranking=self._ranking(), invalidations=self.invalidations,
                     qualification_withdrawn=self.qualification_withdrawn, reused=self.reused)
        self.journal.append(kind, (detail, self.coverage), state)

    @contextmanager
    def _atomic(self, kind):
        note = []
        buffered = self.buffer.copy()
        try:
            with self.journal.transaction():
                yield note
                if self.spill is not None and self.session.queue.spilled > self.spill:
                    self.session.stopped = "storage"
                self._write(kind, note)
                if self.fault:
                    self.fault(kind, "before")
        except BaseException:
            self.buffer = buffered
            self._load(self.journal.restore())
            raise
        if self.fault:
            self.fault(kind, "after")

    def _recover(self):
        live = [ticket.lease for ticket in self.tickets.values() if ticket.state == "RUNNING"]
        if live or self.paused_at is not None or self.session.stopped == "storage":
            with self._atomic("recover") as note:
                if self.paused_at is not None:
                    self.wall_start += max(0, self.clock() - self.paused_at)
                    self.paused_at = None
                if self.session.stopped in ("storage", "cancelled"):
                    self.session.stopped = None
                for lease in live:
                    self._lost(lease, "interrupted")
                    note.append(lease)
        self._drain()

    def _issue(self, key, order):
        if self.qualification_withdrawn:
            self.session.revoked.add(key)
        old = self.tickets.get(key)
        attempt = old.lease.attempt + 1 if old else 1
        slot = old.lease.slot if old else len(self.tickets)
        lease = Lease(self.run_id, key, self.batch, order, slot, attempt, attempt,
                      self.clock() + self.policy.lease_ns)
        self.tickets[key] = Ticket(lease)
        return lease

    def _limit(self):
        budget = self.session.budget
        for field, used in (("wall_ns", self.elapsed_ns), ("candidates", len(self.tickets)),
                            ("expansions", len(self.session.history))):
            if budget.get(field) is not None and used >= budget[field]:
                return field

    def claim_batch(self, *, max_steps=None):
        """Issue a batch or its outstanding retries, never mixing two batches.

        max_steps bounds cooperative queue progress for a checkpoint or cancel.
        """
        if max_steps is not None:
            count(max_steps, "max_steps")
        if self.paused_at is not None:
            return ()
        self.expire()
        pending = sorted((t.lease for t in self.tickets.values() if t.state == "RETRY"),
                         key=lambda lease: lease.order)
        if not pending and (self.session.active or self.session.stopped or not self.session.queue):
            return ()
        with self._atomic("claim") as issued:
            if self._limit() == "wall_ns":
                self.session.stopped = "wall_ns"
            elif pending:
                issued.extend(self._issue(lease.key, lease.order) for lease in pending)
            else:
                steps = 0
                while self.session.queue and len(issued) < self.policy.batch:
                    if max_steps is not None and steps >= max_steps:
                        break
                    self.session.stopped = self._limit()
                    if self.session.stopped:
                        break
                    job = self.session.advance(self.session.queue.accepts)
                    steps += 1
                    if self.session.stopped:
                        break
                    if job is None:
                        continue
                    if job.key in self.tickets:
                        raise ValueError("duplicate reservation")
                    if not issued:
                        self.batch += 1
                    issued.append(self._issue(job.key, len(issued)))
        return tuple(issued)

    def _lost(self, lease, reason):
        self.buffer.pop(lease.key, None)
        state = "RETRY" if lease.attempt < self.policy.attempts else "EXHAUSTED"
        self.tickets[lease.key] = Ticket(lease, state, failure=reason)

    def fail(self, lease, reason="worker_exit"):
        if self.tickets.get(lease.key) != Ticket(lease) or lease.key in self.buffer:
            return "STALE"
        with self._atomic("failure") as note:
            self._lost(lease, reason)
            note.append((lease, reason))
        self._drain()
        return self.tickets[lease.key].state

    def expire(self):
        now = self.clock()
        expired = [t.lease for t in self.tickets.values()
                   if t.state == "RUNNING" and t.lease.key not in self.buffer
                   and now >= t.lease.expires_ns]
        if expired:
            with self._atomic("expired") as note:
                for lease in expired:
                    self._lost(lease, "expired")
                    note.append(lease)
            self._drain()
        return tuple(expired)

    def cancel(self):
        if self.paused_at is not None:
            return
        with self._atomic("cancel") as note:
            self.session.cancel()
            self.paused_at = self.clock()
            for ticket in tuple(self.tickets.values()):
                if ticket.state == "RUNNING":
                    self._lost(ticket.lease, "cancelled")
                    note.append(ticket.lease)

    def _check_evaluation(self, lease, evaluation):
        job = self.session.active[lease.key]
        if not isinstance(job.plan, ExecutablePlan):
            return
        if not isinstance(evaluation, Evaluation) or evaluation.plan != job.plan.fingerprint:
            raise ValueError("foreign evaluation")
        reference = _candidate_runner(self.session.prepared, job.plan).reference
        cap = reference.simulation.get("cycle_cap", 30)
        sequences = tuple(s if s.pressure else replace(s, cycles=cap) for s in reference.sequences)
        timed = replace(reference, sequences=sequences, expert_rows=reference.expert_rows or
                        job.plan.base.training.get("expert_rows", {}))
        # Evaluation may return before window expansion on a deterministic failure.
        if evaluation.reference != timed and not (
                not evaluation.records and evaluation.reference == reference):
            raise ValueError("foreign evaluation")

    def commit(self, lease, evaluation, *, _prior_summary=None):
        """Buffer an early answer. Each terminal update gets its own ordered commit."""
        ticket = self.tickets.get(lease.key)
        if ticket is None or ticket.lease != lease or ticket.state not in ("RUNNING", "DONE"):
            return "STALE"
        summary = digest(evaluation)
        previous = self.buffer.get(lease.key)
        expected = ticket.summary if previous is None else previous[0]
        if expected is not None:
            if summary == expected:
                if ticket.state == "RUNNING":
                    # A previous SQL write may have rolled back while its result
                    # was still buffered. Retry that settlement in the same owner.
                    self._drain()
                    if lease.key in self.settled:
                        return "COMMITTED"
                return "DUPLICATE"
            return self._conflict(lease, expected, summary)
        if self.clock() >= lease.expires_ns:
            self.expire()
            return "STALE"
        self._check_evaluation(lease, evaluation)
        self.buffer[lease.key] = (summary, evaluation, _prior_summary)
        self._drain()
        return "BUFFERED" if lease.key in self.buffer else "COMMITTED"

    def _drain(self):
        if self.paused_at is not None:
            return
        pending = sorted((self.tickets[key] for key in self.session.active),
                         key=lambda t: t.lease.order)
        for ticket in pending:
            lease = ticket.lease
            key = lease.key
            if ticket.state not in ("EXHAUSTED", "PAUSED") and key not in self.buffer:
                break
            with self._atomic("settle") as note:
                job = self.session.active[key]
                if ticket.state in ("EXHAUSTED", "PAUSED"):
                    failure = Failure("INCOMPLETE", ticket.failure, key, lower=job.branch.bound.lower)
                    outcome = Outcome(key, job.branch.split, job.branch.key, "INCOMPLETE",
                                      job.branch.bound, evidence=failure)
                    self.session.outcomes[key] = outcome
                    del self.session.active[key]
                    summary = digest(outcome)
                    state = "CONFLICT" if ticket.state == "PAUSED" else "INCOMPLETE"
                else:
                    summary, evaluation, previous = self.buffer[key]
                    outcome = self.session.commit(job, evaluation)
                    if previous is not None:
                        self.reused[key] = previous
                    state = "DONE"
                self.tickets[key] = Ticket(lease, state, summary, ticket.failure)
                self.settled.append(key)
                note.append((lease, summary, outcome.status))
            self.buffer.pop(key, None)

    def _conflict(self, lease, previous, different):
        key = lease.key
        with self._atomic("conflict") as note:
            self.conflicts[key] = (previous, different)
            note.append((lease, previous, different))
            ticket = self.tickets[key]
            if ticket.state == "DONE":
                self.session.revoke((key,))
                # Even a deterministic rejection is no longer an exclusion proof.
                row = self.session.outcomes[key]
                self.session.outcomes[key] = replace(row, status="INCOMPLETE", necessary=False)
                self.tickets[key] = replace(ticket, state="CONFLICT")
            else:
                self.buffer.pop(key, None)
                self.tickets[key] = Ticket(lease, "PAUSED", failure="inconsistent_result")
        self._drain()
        return "CONFLICT"

    def revoke(self, keys=None, reason="expired"):
        """Withdraw named results, or the entire acceptance snapshot including future jobs."""
        with self._atomic("revoke") as note:
            if keys is None:
                self.qualification_withdrawn = True
                keys = (*self.session.outcomes, *self.session.active)
            keys = tuple(keys)
            active = set(self.session.active).intersection(keys)
            self.session.revoked.update(active)
            start = len(self.session.history)
            self.session.revoke(key for key in keys if key not in active)
            reopened = tuple(row[1] for row in self.session.history[start:] if row[0] == "reopen")
            record = (reason, keys, reopened)
            note.append(record)
            self.invalidations.append(record)
        return reopened

    def result(self):
        result = self.session.result()
        return replace(result, coverage=dict(result.coverage, transactions=self.coverage))

    def run(self, workers=1):
        if not count(workers, "workers"):
            raise ValueError("workers must be positive")
        while True:
            batch = self.claim_batch()
            if not batch:
                return self.result()
            leases = []
            for lease in batch:
                evaluation = None
                if self.previous is not None:
                    job = self.session.active[lease.key]
                    evaluation = rescreen(self.session.prepared, job, self.previous)
                if evaluation is None:
                    leases.append(lease)
                else:
                    source = self.previous.evaluations[lease.key].summary
                    self.commit(lease, evaluation, _prior_summary=source)
            if not leases:
                continue
            if workers == 1:
                for lease in leases:
                    try:
                        evaluation = self.session.evaluate(self.session.active[lease.key])
                    except (ChildProcessError, ConnectionError, TimeoutError, OSError) as exc:
                        self.fail(lease, type(exc).__name__)
                    else:
                        self.commit(lease, evaluation)
            else:
                self._parallel(leases, workers)

    def _parallel(self, leases, workers):
        with ProcessPoolExecutor(min(len(leases), workers), mp_context=get_context("spawn")) as pool:
            work = {pool.submit(_worker, self.session.prepared, self.session.active[lease.key]): lease
                    for lease in leases}
            for future in as_completed(work):
                lease = work[future]
                try:
                    evaluation = future.result()
                except Exception as exc:
                    self.fail(lease, type(exc).__name__)
                else:
                    self.commit(lease, evaluation)
