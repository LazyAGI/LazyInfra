"""Durable batch ownership, ordered result settlement and retry for SearchSession."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import AbstractContextManager, contextmanager
from dataclasses import fields, replace
from multiprocessing import get_context
from time import time_ns
from uuid import uuid4

from ..common.contracts import Failure, FrozenRecord, check, count, digest, freeze, validate
from ..evaluation.replay import CandidateRunner
from .invalidation import rescreen, seed_revision
from .search import SearchState
from .search_journal import Journal, StoredFrontier
from .selection import ranking_cutoff


class Policy(FrozenRecord):
    batch: int = 1
    seed: int = 0
    attempts: int = 2
    lease_ns: int = 300_000_000_000

    def __post_init__(self):
        super().__post_init__()
        check(min(self.batch, self.attempts, self.lease_ns) > 0, "batch, attempts and lease_ns must be positive")


class Lease(FrozenRecord):
    run: str
    key: str
    batch: int
    order: int
    slot: int
    generation: int
    attempt: int
    expires_ns: int


class Ticket(FrozenRecord):
    lease: Lease
    state: str = "RUNNING"
    summary: object = None
    failure: object = None


class ResultStore(AbstractContextManager):
    """One controller thread. Workers receive immutable inputs, never the store.

    Opening an existing search recovers its last durable boundary. An outstanding
    issuance counts even when no worker saw it. Clock values are absolute ns.
    """
    def __init__(self, path, session, policy=Policy(), *, memory=128, spill=None,
                 clock=time_ns, fault=None, previous=None):
        check(count(memory, "memory"), "memory must hold the head")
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
        check(not self.session.active and not self.session.evaluations, "new searches require an unissued session")
        self.run_id = uuid4().hex
        for name, factory in self._persisted.items():
            setattr(self, name, factory() if callable(factory) else factory)
        self.wall_start = self.clock()
        if self.previous is not None:
            prior = self.previous.coverage.get("transactions", {})
            self.qualification_withdrawn = (prior.get("qualification_withdrawn", False)
                                            and self.previous.keys.formal == self.session.prepared.keys.formal)
            reopened = seed_revision(self.session, self.previous)
            self.invalidations.append(("revision", self.previous.keys, reopened))
        queue = self.session.queue
        check(self.spill is None or len(queue) <= self.memory + self.spill, "initial queue exceeds storage")
        with self.journal.transaction():
            self.session.queue = StoredFrontier(self.journal, queue.seed, self.memory, self.spill)
            self.session.queue.extend(queue.snapshot())
            self._write("initialize")
            self.journal.checkpoint()

    # The journal restores frozen collections. Detach mutable controller state on load.
    _persisted = dict(tickets=dict, settled=list, conflicts=dict, invalidations=list,
                      reused=dict, batch=-1, wall_start=0, paused_at=None, qualification_withdrawn=False)

    def _load(self, state):
        validate(state["identity"] == self.identity, "version", "journal", state["identity"], self.identity)
        self.run_id = state["run"]
        for name, factory in self._persisted.items():
            setattr(self, name, factory(state[name]) if callable(factory) else state[name])
        snapshot = SearchState(**{f.name: state[f.name] for f in fields(SearchState)})
        self.session.restore(snapshot)
        self.session.queue = StoredFrontier(self.journal, snapshot.seed, self.memory, self.spill)
        self.session.stopped = state["stopped"]
        check(self._ranking() == state["ranking"], "inconsistent restored ranking")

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
        ordered, threshold = ranking_cutoff(self.session.outcomes.values(), self.session.k)
        return tuple((item.key, item.step_ns, tie) for item, tie in ordered), threshold

    def _write(self, kind, detail=None):
        # The queue already lives in this SQL transaction. Its stamp and ordering
        # mode are part of the log patch, so restore never enqueues an item twice.
        # Avoid materializing all spill rows for each internal transaction.
        state = self.session.snapshot(frontier=False).__getstate__()
        state.update({name: getattr(self, name) for name in self._persisted})
        state.update(identity=self.identity, run=self.run_id, stopped=self.session.stopped,
                     ranking=self._ranking())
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

    def _leases(self, state="RUNNING"):
        return tuple(ticket.lease for ticket in self.tickets.values() if ticket.state == state)

    def _recover(self):
        live = self._leases()
        if live or self.paused_at is not None or self.session.stopped == "storage":
            with self._atomic("recover") as note:
                if self.paused_at is not None:
                    self.wall_start += max(0, self.clock() - self.paused_at)
                    self.paused_at = None
                if self.session.stopped in ("storage", "cancelled"):
                    self.session.stopped = None
                note.extend(self._lost(live, "interrupted"))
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
        return self.session.limit(wall_ns=self.elapsed_ns, candidates=len(self.tickets),
                                  expansions=len(self.session.history))

    def claim_batch(self, *, max_steps=None):
        """Issue a batch or its outstanding retries, never mixing two batches.

        max_steps bounds cooperative queue progress for a checkpoint or cancel.
        """
        if max_steps is not None:
            count(max_steps, "max_steps")
        if self.paused_at is not None:
            return ()
        self.expire()
        pending = sorted(self._leases("RETRY"), key=lambda lease: lease.order)
        if not pending and (self.session.active or self.session.stopped or not self.session.queue):
            return ()
        with self._atomic("claim") as issued:
            if self._limit() == "wall_ns":
                self.session.stopped = "wall_ns"
            elif pending:
                issued.extend(self._issue(lease.key, lease.order) for lease in pending)
            else:
                end = None if max_steps is None else len(self.session.history) + max_steps
                while len(issued) < self.policy.batch:
                    job = self.session.next_work(self.session.queue.accepts, limit=self._limit, stop_at=end)
                    if job is None:
                        break
                    check(job.key not in self.tickets, "duplicate reservation")
                    if not issued:
                        self.batch += 1
                    issued.append(self._issue(job.key, len(issued)))
        return tuple(issued)

    def _lost(self, leases, reason):
        for lease in leases:
            self.buffer.pop(lease.key, None)
            state = "RETRY" if lease.attempt < self.policy.attempts else "EXHAUSTED"
            self.tickets[lease.key] = Ticket(lease, state, failure=reason)
        return leases

    def fail(self, lease, reason="worker_exit"):
        if self.tickets.get(lease.key) != Ticket(lease) or lease.key in self.buffer:
            return "STALE"
        with self._atomic("failure") as note:
            self._lost((lease,), reason)
            note.append((lease, reason))
        self._drain()
        return self.tickets[lease.key].state

    def expire(self):
        now = self.clock()
        expired = tuple(lease for lease in self._leases()
                        if lease.key not in self.buffer and now >= lease.expires_ns)
        if expired:
            with self._atomic("expired") as note:
                note.extend(self._lost(expired, "expired"))
            self._drain()
        return expired

    def cancel(self):
        if self.paused_at is not None:
            return
        with self._atomic("cancel") as note:
            self.session.cancel()
            self.paused_at = self.clock()
            note.extend(self._lost(self._leases(), "cancelled"))

    def _check_evaluation(self, lease, evaluation):
        job = self.session.active[lease.key]
        check(self.session.matches(job.plan, evaluation), "foreign evaluation")
        runner = CandidateRunner(self.session.prepared, job.plan)
        timed = runner.timed_reference(job.plan)
        # Evaluation may return before window expansion on a deterministic failure.
        check(evaluation.reference == timed or not evaluation.records and evaluation.reference == runner.reference,
              "foreign evaluation")

    def commit(self, lease, evaluation, *, _prior_summary=None):
        """Buffer an early answer. Each terminal update gets its own ordered commit."""
        ticket = self.tickets.get(lease.key)
        if ticket is None or ticket.lease != lease or ticket.state not in ("RUNNING", "DONE"):
            return "STALE"
        summary = digest(evaluation)
        previous = self.buffer.get(lease.key)
        expected = ticket.summary if previous is None else previous[0]
        if expected is not None:
            if summary != expected:
                return self._conflict(lease, expected, summary)
            # A previous SQL write may have rolled back while its result
            # was still buffered. Retry that settlement in the same owner.
            if ticket.state == "RUNNING":
                self._drain()
                if lease.key in self.settled:
                    return "COMMITTED"
            return "DUPLICATE"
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
            failed = ticket.state in ("EXHAUSTED", "PAUSED")
            if not failed and key not in self.buffer:
                break
            with self._atomic("settle") as note:
                job = self.session.active[key]
                if failed:
                    failure = Failure("INCOMPLETE", ticket.failure, key, lower=job.branch.bound.lower,
                                      causes=self.conflicts.get(key, ()))
                    outcome = self.session.record_failure(key, job.branch, failure)
                    self.session.finish(job)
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
                # Keep both digests in the audit log. The disputed trace cannot
                # provide a physical cost, a search hint or an exclusion proof.
                row = self.session.outcomes[key]
                failure = Failure("INCOMPLETE", "inconsistent_result", key, lower=row.bound.lower,
                                  causes=self.conflicts[key])
                self.session.outcomes[key] = replace(row, status=failure.status, necessary=False,
                                                     step_ns=None, interval=None, evidence=failure)
                del self.session.evaluations[key]
                self.session.revoke((key,))
                self.tickets[key] = replace(ticket, state="CONFLICT", failure=failure.reason)
            else:
                self.buffer.pop(key, None)
                self.session.revoked.add(key)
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
        check(count(workers, "workers"), "workers must be positive")
        while batch := self.claim_batch():
            leases = []
            for lease in batch:
                job = self.session.active[lease.key]
                evaluation = rescreen(self.session.prepared, job, self.previous)
                if evaluation is None:
                    leases.append(lease)
                else:
                    source = self.previous.evaluations[lease.key].summary
                    self.commit(lease, evaluation, _prior_summary=source)
            if workers == 1:
                for lease in leases:
                    self._evaluate(lease, self.session.evaluate, self.session.active[lease.key])
            elif leases:
                with ProcessPoolExecutor(min(len(leases), workers), mp_context=get_context("spawn")) as pool:
                    work = {pool.submit(self.session.active[lease.key].evaluate, self.session.prepared): lease
                            for lease in leases}
                    for future in as_completed(work):
                        self._evaluate(work[future], future.result, errors=Exception)

        return self.result()

    def _evaluate(self, lease, evaluate, *args, errors=OSError):
        try:
            evaluation = evaluate(*args)
        except errors as exc:
            self.fail(lease, type(exc).__name__)
        else:
            self.commit(lease, evaluation)
