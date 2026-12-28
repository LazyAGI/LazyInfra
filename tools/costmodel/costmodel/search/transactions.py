"""Durable batch ownership, ordered result settlement and retry for SearchSession."""
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from contextvars import copy_context
from dataclasses import fields, replace
from time import time_ns
from uuid import uuid4
from weakref import ref

from ..common.contracts import Failure, FrozenRecord, check, count, digest, freeze, validate
from ..planning.archive import BLOCK
from ..planning.columns import MemoryLimit, holding
from .admission import InFlight, capacity, reserve
from .history import Binary, DeferredBase, Entry, Stored, View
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
    def __init__(self, path, session, policy=None, *, memory=128, spill=None,
                 clock=time_ns, fault=None, previous=None):
        if policy is None:
            policy = Policy(batch=4) if session.schedules else Policy()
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
        self.reservations = {}
        self.buffer = {}
        self.packed = {}
        self.journal = Journal(path)
        try:
            with holding("journal.restore", 4 * BLOCK, ordinary=not session.prepared.snapshot.row_block):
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
    _persisted = dict(tickets=dict, settled=list, legacy_settled=tuple, conflicts=dict, invalidations=list,
                      reused=dict, batch=-1, wall_start=0, paused_at=None, qualification_withdrawn=False)

    def _load(self, state, *, rollback=None):
        validate(state["identity"] == self.identity, "version", "journal", state["identity"], self.identity)
        self.run_id = state["run"]
        # Earlier journals recorded the committed outcomes but no pre-settle
        # frontier. Retain their withdrawal semantics for those tickets only.
        state.setdefault("legacy_settled", state["settled"])
        state.setdefault("elapsed_ns", 0)
        for name, factory in self._persisted.items():
            setattr(self, name, factory(state[name]) if callable(factory) else state[name])
        self._check_prefix(state)
        self.packed.clear()
        if "result_layout" in state:
            self._expand_results(state, rollback)
        snapshot = SearchState(**{f.name: state[f.name] for f in fields(SearchState)})
        self.session.restore(snapshot)
        self.session.queue = StoredFrontier(self.journal, snapshot.seed, self.memory, self.spill)
        self.session.stopped = state["stopped"]
        check(self._ranking() == state["ranking"], "inconsistent restored ranking")

    def _check_prefix(self, state):
        # A pre-layout lease counted attempts as generations. Match the
        # complete issuance instead of inferring an identity from the slot.
        issued = set()
        accepted = set()
        for _, kind, (detail, _), _, _ in self.journal.audit():
            if kind == "claim":
                issued.update(detail)
            elif kind == "settle":
                accepted.update((lease, summary) for lease, summary, _ in detail)
        order = [key for kind, _, key in state["history"] if kind == "lease"]
        check(len(order) == len(self.tickets) and set(order) == set(self.tickets) == set(state["plans"])
              and self.settled == order[:len(self.settled)]
              and set(state["active"]) == set(order[len(self.settled):]), "inconsistent lease prefix")
        check(set(state["evaluations"]) == {k for k, t in self.tickets.items() if t.state == "DONE"},
              "inconsistent completed results")
        for slot, key in enumerate(order):
            ticket = self.tickets[key]
            lease = ticket.lease
            check(lease in issued and (lease.run, lease.slot, lease.key) == (self.run_id, slot, key)
                  and 0 < lease.generation <= self.journal.tx and lease.attempt > 0,
                  "inconsistent ticket identity")
            if key in state["active"]:
                check(ticket.state in ("RUNNING", "RETRY", "EXHAUSTED", "PAUSED")
                      and key not in state["outcomes"], "inconsistent active ticket")
            else:
                check(ticket.state in ("DONE", "INCOMPLETE", "CONFLICT")
                      and key in state["outcomes"], "inconsistent settled ticket")
                if ticket.state == "DONE":
                    item = state["plans"][key] if "result_layout" in state else state["evaluations"][key]
                    check(item.fingerprint == ticket.summary and (lease, ticket.summary) in accepted,
                          "inconsistent ticket digest")
                    if key not in self.legacy_settled:
                        self.journal.boundary(key)

    def __exit__(self, *args):
        self.close()

    def close(self):
        for item in self.reservations.values():
            item.token.close()
        self.reservations.clear()
        self.buffer.clear()
        self.packed.clear()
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

    def _pack_results(self, state):
        """A transaction references one sealed base and one schedule per lease."""
        session = self.session
        packed = {}
        for key, value in session.plans.entries.items():
            cached = self.packed.get(key)
            if cached is not None and cached[0] is value:
                packed[key] = cached[1]
            else:
                entry = value if isinstance(value, Entry) else session.archive.stage(key, value)
                packed[key] = entry.persist(self.journal)
                self.packed[key] = value, packed[key]
        # Reproduce both graph forms from the frozen inputs, avoiding full
        # conversion of ordinary plans into D01 on every journal append.
        bases = dict(session.bases)
        recipes = {}
        for key, inputs in session.recipes.items():
            if key in bases and not isinstance(bases[key], Failure):
                base = bases.pop(key)
                is_packed = base.packed is not None
                proof = digest((session.version, key, base.fingerprint, is_packed))
                recipes[key] = inputs, base.fingerprint, is_packed, proof
        state.update(result_layout=2, recipes=recipes, bases=bases, plans=packed,
                     evaluations=tuple(session.evaluations),
                     active={k: replace(job, plan=None) for k, job in session.active.items()})

    def _expand_results(self, state, rollback):
        layout = state["result_layout"]
        check(type(layout) is int and layout in (1, 2), "unknown result layout")
        session = self.session
        bases = dict(state["bases"])
        session.recipes = {}
        for key, recipe in state["recipes"].items():
            if layout == 1:
                inputs, expected = recipe
                packed = True
            else:
                inputs, expected, packed, proof = recipe
                check(key == digest(inputs) and type(packed) is bool
                      and proof == digest((session.version, key, expected, packed)),
                      "inconsistent graph recipe")
            session.recipes[key] = inputs
            base = session.bases.get(key)
            if getattr(base, "fingerprint", None) != expected:
                base = DeferredBase(expected, True if packed else None, inputs,
                                    session.prepared.graph, session.compiler)
            bases[key] = base
        by_id = {base.fingerprint: base for base in bases.values() if not isinstance(base, Failure)}
        plans = {}
        active = {}
        evaluations = {}
        with session.archive.store.transaction():
            for key, stored in state["plans"].items():
                check(type(stored) is Stored or (layout == 2 and type(stored) is Binary),
                      "unknown plan encoding")
                check(stored.base in by_id, "missing committed base")
                previous = rollback.get(key) if rollback else None
                if previous and previous[1] == stored:
                    # A failed admission cannot afford to map and bind all
                    # previous results again. Their sealed owners still exist.
                    entry = previous[0]
                else:
                    entry = Entry.recover(session, by_id[stored.base], stored, self.journal)
                if key in state["active"]:
                    plans[key] = entry.bind() if isinstance(entry, Entry) else entry
                    active[key] = replace(state["active"][key], plan=plans[key])
                else:
                    plans[key] = entry
                if key in state["evaluations"]:
                    evaluations[key] = entry
                self.packed[key] = plans[key], stored
        state.update(bases=bases, plans=View(plans, False), active=active,
                     evaluations=View(evaluations, True))

    def _write(self, kind, detail=None):
        # The queue already lives in this SQL transaction. Its stamp and ordering
        # mode are part of the log patch, so restore never enqueues an item twice.
        # Avoid materializing all spill rows for each internal transaction.
        state = self.session.snapshot(frontier=False, _journal=True).__getstate__()
        self._pack_results(state)
        state.update({name: getattr(self, name) for name in self._persisted})
        state.update(identity=self.identity, run=self.run_id, stopped=self.session.stopped,
                     ranking=self._ranking())
        self.journal.append(kind, (detail, self.coverage), state)

    def _reconcile(self):
        # Rebind after rollback, and release only after the SQL boundary.
        # A buffered successor retains its staging allowance until consumed.
        live = set(self._leases())
        for lease, item in tuple(self.reservations.items()):
            if lease in live:
                job = self.session.active[lease.key]
                job.__dict__["_reservation"] = ref(item)
            else:
                self.reservations.pop(lease).token.close()

    @contextmanager
    def _atomic(self, kind):
        note = []
        buffered = self.buffer.copy()
        packed = self.packed.copy()
        try:
            with self.journal.transaction(), self.session.archive.store.transaction():
                yield note
                if self.spill is not None and self.session.queue.spilled > self.spill:
                    self.session.stopped = "storage"
                self._write(kind, note)
                if self.fault:
                    self.fault(kind, "before")
        except BaseException:
            self.buffer = buffered
            self.session.archive.trim(reserve=self.session.archive.limit)
            self._load(self.journal.restore(), rollback=packed)
            raise
        finally:
            self._reconcile()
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
        # A dispute can rewind attempts and slots. Journal sequence never rewinds.
        lease = Lease(self.run_id, key, self.batch, order, slot, self.journal.tx + 1, attempt,
                      self.clock() + self.policy.lease_ns)
        self.tickets[key] = Ticket(lease)
        return lease

    def _limit(self):
        return self.session.limit(wall_ns=self.elapsed_ns, candidates=len(self.tickets),
                                  expansions=len(self.session.history))

    def claim_batch(self, *, max_steps=None, workers=None):
        """Issue a batch or its outstanding retries, never mixing two batches.

        max_steps bounds cooperative queue progress for a checkpoint or cancel.
        """
        if max_steps is not None:
            count(max_steps, "max_steps")
        width = self.policy.batch
        if workers is not None:
            check(count(workers, "workers"), "workers must be positive")
            width = min(workers, width)
        if self.paused_at is not None or self._leases("PAUSED"):
            return ()
        self.expire()
        pending = sorted(self._leases("RETRY"), key=lambda lease: lease.order)
        if not pending and (self.session.active or self.session.stopped or not self.session.queue):
            return ()
        self.session.archive.trim(reserve=self.session.archive.limit)
        with ExitStack() as booking, self._atomic("claim") as issued:
            admitted = []
            if self._limit() == "wall_ns":
                self.session.stopped = "wall_ns"
            elif pending:
                for lease in pending[:width]:
                    job = self.session.active[lease.key]
                    admitted.append(capacity(self.session.prepared, job.plan))
                    try:
                        reserve("parallel.reserve", admitted)
                    except MemoryLimit:
                        if not issued:
                            raise
                        break
                    issued.append(self._issue(lease.key, lease.order))
            else:
                end = None if max_steps is None else len(self.session.history) + max_steps
                while len(issued) < width:
                    if issued:
                        if not self.session.queue or not self.session._fixed(self.session.queue.peek()):
                            break
                        # Same sealed base. Stop before constructing another lock
                        # if that would consume a prior job's execution reserve.
                        try:
                            last = admitted[-1]
                            # One controller may encode a completed predecessor
                            # while the remaining workers are still running.
                            staging = max(item.output for item in admitted)
                            reserve("parallel.bind", admitted, last.binding + last.pending + staging)
                        except MemoryLimit:
                            break
                    job = self.session.next_work(self.session.queue.accepts, limit=self._limit, stop_at=end)
                    if job is None:
                        break
                    check(job.key not in self.tickets, "duplicate reservation")
                    admitted.append(capacity(self.session.prepared, job.plan))
                    reserve("parallel.reserve", admitted)
                    if not issued:
                        self.batch += 1
                    issued.append(self._issue(job.key, len(issued)))
            # The issuing transaction stages the lock before dispatch. Its
            # temporary buffers and this candidate's execution never overlap.
            for lease, item in zip(issued, admitted):
                self.reservations[lease] = InFlight(item)
            for lease in issued:
                booking.enter_context(self.reservations[lease].token)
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
        return self._expire_at(self.clock())

    def _expire_at(self, now):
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
        check(self.session.matches(self.session.plans[lease.key], evaluation), "foreign evaluation")

    def commit(self, lease, evaluation, *, _prior_summary=None):
        """Buffer an early answer. Each terminal update gets its own ordered commit."""
        ticket = self.tickets.get(lease.key)
        if ticket is None or ticket.lease != lease or ticket.state not in ("RUNNING", "DONE"):
            return "STALE"
        summary = evaluation.fingerprint
        previous = self.buffer.get(lease.key)
        expected = ticket.summary if previous is None else previous[0]
        if expected is not None:
            if summary != expected:
                self._check_evaluation(lease, evaluation)
                return self._conflict(lease, expected, summary)
            # A previous SQL write may have rolled back while its result
            # was still buffered. Retry that settlement in the same owner.
            if ticket.state == "RUNNING":
                self._drain()
                if lease.key in self.settled:
                    return "COMMITTED"
            return "DUPLICATE"
        self._check_evaluation(lease, evaluation)
        now = self.clock()
        if now >= lease.expires_ns:
            self._expire_at(now)
            return "STALE"
        if item := self.reservations.get(lease):
            item.token.shrink(item.output)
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
            if ticket.state == "PAUSED":
                break
            failed = ticket.state == "EXHAUSTED"
            if not failed and key not in self.buffer:
                break
            item = self.reservations.get(lease)
            with (item.token if item else nullcontext()), self._atomic("settle") as note:
                self.journal.before_settle(key)
                job = self.session.active[key]
                if failed:
                    failure = Failure("INCOMPLETE", ticket.failure, key, lower=job.branch.bound.lower,
                                      causes=self.conflicts.get(key, ()))
                    outcome = self.session.record_failure(key, job.branch, failure)
                    self.session.finish(job)
                    summary = digest(outcome)
                    state = "INCOMPLETE"
                else:
                    summary, evaluation, previous = self.buffer[key]
                    # The active plan's exact schedule was already sealed on
                    # issuance, including any order certificate outside its key.
                    prior = self.packed.get(key)
                    issued = prior[1] if prior and prior[0] is job.plan else None
                    outcome = self.session.commit(job, evaluation, _issued=issued)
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
            note.append((lease, previous, different))
            ticket = self.tickets[key]
            withdraw = key in self.session.revoked or key in self.legacy_settled
            if ticket.state == "DONE" and not withdraw:
                # Later proposals may have used this cost. Invalidate their
                # generations and resume at the exact pre-settlement frontier.
                # User withdrawals and pauses are independent of the disputed score.
                conflicts, invalidations = self.conflicts, self.invalidations
                revoked = self.session.revoked
                start, paused = self.wall_start, self.paused_at
                self._load(self.journal.dispute(key))
                self.conflicts.update(conflicts)
                self.invalidations = invalidations
                self.wall_start, self.paused_at = start, paused
                if paused is not None:
                    self.session.cancel()
                self.session.revoked.update(revoked)
                self.session.revoke(revoked.intersection(self.session.outcomes))
                self.buffer = {k: v for k, v in self.buffer.items() if k in self.session.active}
                for pending in self._leases():
                    if pending.key not in self.buffer:
                        self.tickets[pending.key] = Ticket(pending, "RETRY")
            self.conflicts[key] = (previous, different)
            if ticket.state == "DONE" and withdraw:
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
                self.tickets[key] = Ticket(lease, "PAUSED", failure="inconsistent_result")
        self._drain()
        return "CONFLICT"

    def retry_conflict(self, key):
        """Explicitly resume a disputed candidate under a fresh lease."""
        ticket = self.tickets[key]
        check(ticket.state == "PAUSED", "no disputed candidate")
        with self._atomic("retry_conflict") as note:
            self.tickets[key] = Ticket(ticket.lease, "RETRY")
            note.append(ticket.lease)
        return "RETRY"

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

    def run(self, workers=4):
        check(count(workers, "workers"), "workers must be positive")
        self._drain()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            width = workers
            while True:
                try:
                    batch = self.claim_batch(workers=width)
                    if not batch:
                        break
                    self._dispatch(batch, pool)
                except MemoryLimit as exc:
                    # RSS can rise between reservation and submission. A
                    # rollback/defer preserves the exact outstanding prefix.
                    if width == 1 or exc.failure.location not in ("parallel.dispatch", "parallel.reserve"):
                        raise
                    width = 1
        return self.result()

    def _dispatch(self, batch, pool):
        # The controller owns all screening, transactions and feedback. Drop
        # futures after consumption and release the whole wave before rebuilding.
        jobs, work = {}, {}
        try:
            for lease in batch:
                job = self.session.active[lease.key]
                evaluation = rescreen(self.session.prepared, job, self.previous)
                if evaluation is None:
                    jobs[lease] = job
                else:
                    source = self.previous.evaluations[lease.key].summary
                    self.commit(lease, evaluation, _prior_summary=source)
            with ExitStack() as batch_scope:
                for lease in jobs:
                    batch_scope.enter_context(self.reservations[lease].token)
                reservations = []
                for job in jobs.values():
                    reservations.append(capacity(self.session.prepared, job.plan))
                    reserve("parallel.dispatch", reservations)
            if len(jobs) == 1:
                lease, job = jobs.popitem()
                self._evaluate(lease, self.session.evaluate, job)
                return
            for lease, job in jobs.items():
                task = pool.submit(copy_context().run, job.evaluate, self.session.prepared)
                work[task] = lease
            for future in as_completed(work):
                self._evaluate(work.pop(future), future.result)
        except BaseException:
            for future in work:
                future.cancel()
            wait(work)
            self._defer()
            raise

    def _defer(self):
        with self._atomic("defer") as note:
            for lease in self._leases():
                if lease.key not in self.buffer:
                    self.tickets[lease.key] = Ticket(lease, "RETRY")
                    note.append(lease)

    def _evaluate(self, lease, evaluate, *args):
        try:
            evaluation = evaluate(*args)
            for record in evaluation.records:
                if record.failure and record.failure.reason in ("host_memory", "storage"):
                    raise MemoryLimit(record.failure)
        except MemoryLimit:
            raise
        except OSError as exc:
            self.fail(lease, type(exc).__name__)
        else:
            self.commit(lease, evaluation)
