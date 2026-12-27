"""Translate late-bound instructions into resource leases and metered stages."""
from collections import Counter
from copy import copy
from dataclasses import replace
from math import ceil

from ..common.contracts import Failure, freeze
from ..common.encoding import byte_size
from ..hardware.performance import reserve_engines
from .arbiter import Admission, Launch, Member, Request
from .event_kernel import Stage
from .memory import MemoryRequest
from .run_record import StopRun


def _select_resource(name, capacities, device):
    local = str(device) + "." + str(name)
    return local if local in capacities else name


class Resources:
    def __init__(self, run):
        self.run = run
        self.vm = run.vm
        self.persistent = {}
        self.previous = {}
        self.profiles = {}
        self.parts = {}

    def snapshot(self, snap):
        if retired := snap.retired(self.previous):
            self.run.staged.difference_update(retired)
            self.run.cache.invalidate(retired)
        if self.run.deferred_memory is not None:
            self.run.deferred_memory.append(snap)
        else:
            self.run.record("memory", snapshot=snap)

    def _request(self, frame, obj, options, size):
        sid = obj.id
        if obj.persistent:
            release = ()
        elif frame.summary:
            release = obj.release
        else:
            release = tuple(("finished", frame.eid(k)) for k in obj.release
                            if frame.rows or k not in frame.plan.ranks[k.rank].conditions
                            or not self.unselected(self.run.active.get(frame.eid(k)), sid))
            if not release:
                release = (("finished", frame.eid(obj.acquire)),)
        pool = options.get("pools", {}).get(sid, "default")
        device, domain = self.run.domain(sid.device, sid.domain)
        return MemoryRequest(size, device, domain, pool, sid.ordinal,
                             (frame.number, sid), obj.category,
                             release, obj.persistent, options.get("capture"), options.get("outside", False))

    def enter(self, frame):
        # Initial state is one transaction before any dispatch. Permanent
        # outputs of later launches still follow the ordinary acquisition path.
        plan = frame.plan.storage
        requests = []
        for sid in plan.initial:
            obj = plan.objects[sid]
            if obj.size:
                requests.append(self._request(frame, obj, frame.options(obj.acquire), obj.size))
        if not requests:
            return
        result = self.vm.memory.reserve_group(requests)
        if result.status != "START":
            sid = next(req.storage[1] for req in requests if req.location == result.location)
            eid = frame.eid(plan.objects[sid].acquire)
            self.run.block(eid, Admission(eid, result.status, result.reason, result.holders, detail=result))
        self.vm.track(result.allocations)
        self._allocated(frame, result.allocations)

    def memory(self, state):
        frame = state.frame
        plan = frame.plan.storage
        options = state.options
        objects = ((plan.object(state.row),) if frame.rows else
                   (plan.objects[sid] for sid in plan.acquire.get(state.key, ())))
        for obj in objects:
            sid = obj.id
            if sid in self.persistent:
                frame.storage[sid] = self.persistent[sid]
                continue
            if sid in frame.storage:
                continue
            size = obj.size
            if obj.expression and state.bound.cost:
                dims = state.bound.cost.emitted.dims
                if obj.expression.traits.get("grouped") and "work_key" not in obj.expression.traits:
                    size = byte_size((sum(dims["rows"]),dims["n"]), obj.dtype)
                elif obj.expression.traits.get("projection") == "y":
                    size = state.bound.buffer
            if options.get("dynamic_allocation") == sid:
                size = state.bound.buffer
            if not size:
                continue
            yield self._request(frame, obj, options, size)

    def commit(self, states, decision):
        # Resident grids and joint reservations outlive the submit command.
        grouped = len(states) > 1 or "lease_until" in states[0].options
        if grouped and (self.vm.arbiter.held[decision.key][0].slots or decision.placements):
            owner = ("lease", states[0].instance)
            self.vm.arbiter.lease(decision.key, owner)
            ends = {("finished", s.frame.eid(s.options.get("lease_until", s.key))) for s in states}

            def release(signal):
                ends.remove(signal)
                if not ends:
                    self.vm.arbiter.release(owner)
                    self.run.record("release_lease", owner[1], owner=owner)

            self.run.record("lease", owner[1], placement=decision.placements, owner=owner)
            for token in tuple(ends):
                self.run.clock.tracker.on_signal(token, release)
        if not states[0].frame.summary:
            self._allocated(states[0].frame, decision.allocations)

    def _allocated(self, frame, allocations):
        for aid in allocations:
            block = self.vm.memory.pool(aid).blocks[aid]
            _, sid = block.storage
            frame.storage[sid] = aid
            obj = frame.plan.storage.objects[sid]
            if obj.persistent:
                self.persistent[sid] = aid
            if not frame.summary:
                self.run.record("allocate", frame.eid(obj.acquire), allocation=aid, storage=sid,
                                size=block.size, accesses=block.accesses)

    @staticmethod
    def unselected(state, sid):
        condition = state and state.bound and state.program.conditions.get(state.key)
        if not condition or sid not in condition.reserved:
            return False
        base = state.frame.plan.base.storage.objects[sid]
        return sid not in state.bound.retained and state.key not in base.release

    def select(self, state):
        """Cancel only a conditional access that is absent in the selected branch."""
        condition = state.program.conditions.get(state.key)
        for sid in condition.reserved if condition else ():
            aid = state.frame.storage.get(sid)
            if aid and self.unselected(state, sid):
                self.vm.release(aid, access=("finished", state.instance))
                self.run.record("unretain", state.instance, allocation=aid)

    def resources(self, state, slots):
        options = state.options
        rank = state.key.rank
        if "launch" in options:
            return options["launch"]
        declarations = [s.get("discrete", {}) for s in state.bound.stages if not s.get("packet")]
        if "discrete" in options:
            declarations.append(options["discrete"])
        grids = [d for d in declarations if "blocks" in d or d.get("transport") == "kernel"]
        for d in declarations:
            required = {"dma": ("engines",), "offload": ("control", "nic", "reduction")}
            fields = required.get(d.get("transport"), ())
            if not all(name in d for name in fields):
                raise StopRun(Failure("PENDING", "missing_resource", str(state.key), required=fields))
        reserve_engines(rank, declarations, slots)
        if state.grid is not None or not grids:
            return state.grid
        grid = grids[0]
        machine = self.vm.machine
        if (not machine or any(name not in grid for name in ("blocks", "threads", "registers"))
                or any(d != grid for d in grids)):
            raise StopRun(Failure("PENDING", "missing_resource", str(state.key), required="CTA"))
        uid = f"g{rank}"
        if uid not in machine.devices:
            uid = tuple(machine.devices)[rank]
        spec = machine.devices[uid]
        sms = grid.get("sm", spec["sm_count"])
        if not isinstance(sms, int) or not 0 < sms <= spec["sm_count"]:
            raise StopRun(Failure("REJECTED", "sm", str(state.key), actual=sms))
        blocks = grid["blocks"]
        placement = machine.occupancy(uid, dict(grid, static=grid.get("shared", grid.get("static", 0))), blocks)
        if grid.get("exclusive_sm") and not placement.failure:
            # An exclusive CTA reserves the entire SM, wherever the arbiter finds it.
            placement = replace(placement, usage=spec["sm_limits"], per_sm=1)
            limit = None
        else:
            limit = sms
        placement = replace(placement, wave_capacity=placement.per_sm * sms)
        return Launch(uid, placement, 0, blocks, grid.get("waves", ()), grid.get("grid_peak"),
                      grid.get("cooperative", "lease_until" in options), limit)

    def demand(self, state):
        if state.profile in self.profiles and not state.next_wave:
            return self.profiles[state.profile]
        slots = Counter(state.options.get("slots", {}))
        grid = self.resources(state, slots)
        amount = max((s.get("discrete", {}).get("slots", 0) for s in state.bound.stages), default=0)
        if amount:
            slots["compute", state.key.rank] += amount
        result = freeze(slots), grid
        if state.profile is not None and not state.next_wave:
            self.profiles[state.profile] = result
        return result

    def request(self, states, *, trial=False, restore=False):
        members, launches, memory = [], [], []
        slots = Counter(states[0].options.get("joint_slots", {})) if len(states) > 1 else None
        for state in states:
            queued = state.ready_ns if state.ready_ns is not None else self.run.now
            key = state.frame.arbitration_key(state.row, state.instance)
            members.append(Member(key,state.launch.priority,queued,state.key.rank))
            if not restore:
                memory.extend(self.memory(state))
            need, state.grid = self.demand(state)
            if slots is None:
                slots = need
            else:
                slots.update(need)
            if state.grid:
                launches.append(state.grid)
        return Request(states[0].instance, members, slots, memory, trial, tuple(launches))

    def lookup_state(self, state, actual=None):
        options = state.options
        isolated = len(state.frame.plan.schedule.streams) == 1
        lookup = dict(options.get("lookup", {}), isolated=isolated)
        if actual and state.grid and actual.placements:
            launch = state.grid
            _, first, placed, issued = next(p for p in actual.placements if p[0] == launch.device)
            if issued < launch.remaining:
                if "lease_until" in options or len(actual.placements) > 1:
                    raise StopRun(Failure("PENDING", "uncompiled_wave", str(state.instance)))
                state.next_wave = replace(launch, first=first+issued, remaining=launch.remaining-issued)
            lookup.update(wave="grid" if launch.grid_peak is not None else issued, residency=len(placed))
            self.run.record("residency", state.instance, device=launch.device, first=first,
                            ctas=len(placed), sms=len(set(placed)), placement=placed,
                            usage=launch.residency.usage)
        cache = options.get("cache")
        if cache:
            partition = (state.key.rank, cache.get("partition", 0))
            accesses = []
            for action, sid, version, line in cache["accesses"]:
                aid = state.frame.storage.get(sid)
                if aid is None:
                    raise StopRun(Failure("PENDING", "cache_reference", str(state.instance), actual=sid))
                accesses.append((action, (aid, version, line)))
            state.cache = (partition, tuple(accesses), cache["capacity"])
            lookup.update(lines=[k for action, k in accesses if action == "read"],
                          ordered=self.run.cache.ordered(partition), bins=cache["bins"])
        return lookup

    def host_cost(self, state):
        state.sync = state.frame.plan.sync_cost(state.row)
        cost = state.launch.submit_ns+state.sync[0]
        if state.template.stages and self.run.binder.performance and not state.launch.submit_ns:
            cache = state.options.get("cache")
            visible = not cache or all(sid in state.frame.storage for _,sid,_,_ in cache["accesses"])
            lookup = self.lookup_state(state) if visible else {}
            for stage in state.template.stages:
                if "totals" in stage or stage.get("packet"):
                    continue
                profile = self.run.binder.performance.lookup(stage, lookup)
                if not profile.failure:
                    cost += ceil(profile.fixed[0])
        return cost

    def stages(self, state, admission):
        if state.profile is None or state.grid and (state.grid.first or admission.issued < state.grid.remaining):
            return self._stages(state, admission)
        key = state.profile, state.sync, state.launch.priority
        if key not in self.parts:
            self.parts[key] = tuple(self._stages(state, admission))
            for _,stage in self.parts[key]:
                self.run.clock.prepare(stage)
        return ((name, copy(stage)) for name, stage in self.parts[key])

    def _stages(self, state, admission):
        options = state.options
        instance = state.instance
        lookup = self.lookup_state(state, admission)
        _,before,after = state.sync
        if before and not (state.grid and state.grid.first):
            yield "wait", Stage(before)
        if state.bound.stages:
            for spec in state.bound.stages:
                profile = self.run.binder.lookup(spec, lookup, instance)
                self.run.record("service", instance, profile=profile, state=lookup)
                _, launch, tail = profile.fixed
                if spec.get("packet"):
                    launch = 0
                if launch and not (state.grid and state.grid.first):
                    yield "launch", Stage(launch)
                mapped = profile
                if "totals" not in spec:
                    rates = {_select_resource(k, self.vm.arbiter.capacity, profile.key["device"]): v
                             for k,v in (profile.rates or {}).items() if v}
                    mapped = replace(profile, rates=rates)
                owner = (state.frame.number, state.key.rank, state.template.attrs.get("index"))
                yield "body", Stage(profile.body, profile=mapped, domain=options.get("domain"),
                                    owner=owner if spec.get("packet") else None,
                                    priority=state.launch.priority,
                                    channels=profile.key.get("channels", 1))
                if tail and not state.next_wave:
                    yield "tail", Stage(tail)
        else:
            duration = options.get("duration_ns", state.template.attrs.get("estimate_ns"))
            structural = (state.template.kind == "control" or state.key.purpose in
                          ("submit", "complete", "receive", "control"))
            if duration is None and not structural:
                raise StopRun(Failure("PENDING", "uncovered", str(instance),
                                      work=state.template.cost.executedWork, causes=(instance,)))
            pause = options.get("pause")
            yield "body", Stage(duration or 0, options.get("demands", {}),
                                options.get("weight", 1), options.get("cap", 1),
                                domain=options.get("domain"),
                                boundaries=(pause["at"],) if pause else ())
        if (after or state.barrier) and not state.next_wave:
            yield "record", Stage(after)
