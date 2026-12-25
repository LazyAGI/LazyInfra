"""Translate late-bound instructions into resource leases and metered stages."""
from collections import Counter
from dataclasses import replace
from math import ceil

from ..common.contracts import Failure
from ..common.encoding import byte_size
from .arbiter import Launch, Member, Request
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

    def snapshot(self, snap):
        location = snap.device, snap.domain
        before = self.previous.get(location, set())
        after = set(snap.blocks)
        if before - after:
            self.run.staged.difference_update(before - after)
            self.run.cache.invalidate(before - after)
        self.previous[location] = after
        if self.run.deferred_memory is not None:
            self.run.deferred_memory.append(snap)
        else:
            self.run.record("memory", snapshot=snap)

    def memory(self, state):
        frame = state.frame
        plan = frame.plan.storage
        options = state.options
        for sid in plan.acquire.get(state.key, ()):
            obj = plan.objects[sid]
            if sid in self.persistent:
                frame.storage[sid] = self.persistent[sid]
                continue
            if sid in frame.storage:
                continue
            users = []
            for k in obj.release:
                future = frame.ranks[k.rank].active.get(k)
                if future and future.bound and self.unselected(future, sid):
                    continue
                users.append(("finished", frame.eid(k)))
            release = tuple(users)
            if not obj.persistent and not release:
                release = (("finished", state.instance),)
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
            pool = options.get("pools", {}).get(sid, "default")
            device, domain = self.run.domain(sid.device, sid.domain)
            yield MemoryRequest(size, device, domain, pool, sid.ordinal,
                                (frame.number, sid), obj.category,
                                () if obj.persistent else release, obj.persistent,
                                options.get("capture"), options.get("outside", False))

    def commit(self, states, decision):
        # Resident grids and joint reservations outlive the submit command.
        grouped = len(states) > 1 or "lease_until" in states[0].options
        if grouped and (self.vm.arbiter.held[decision.key][0].slots or decision.placements):
            held = self.vm.arbiter.held
            owner = ("lease", states[0].instance)
            held[owner] = held[decision.key]
            held[decision.key] = Request(decision.key), ()
            ends = {("finished", s.frame.eid(s.options.get("lease_until", s.key))) for s in states}

            def release(signal):
                ends.remove(signal)
                if not ends:
                    self.vm.arbiter.release(owner)
                    self.run.record("release_lease", owner[1], owner=owner)

            self.run.record("lease", owner[1], placement=decision.placements, owner=owner)
            for token in tuple(ends):
                self.run.clock.tracker.on_signal(token, release)
        for aid in decision.allocations:
            block = self.vm.memory.pool(aid).blocks[aid]
            _, sid = block.storage
            frame = states[0].frame
            frame.storage[sid] = aid
            if frame.plan.storage.objects[sid].persistent:
                self.persistent[sid] = aid
            self.run.record("allocate", frame.eid(frame.plan.storage.objects[sid].acquire),
                            allocation=aid, storage=sid, size=block.size, accesses=block.accesses)

    @staticmethod
    def unselected(state, sid):
        condition = state.program.conditions.get(state.key)
        if not condition or sid not in condition.reserved:
            return False
        base = state.frame.plan.base.storage.objects[sid]
        return sid not in state.bound.retained and state.key not in base.release

    def select(self, state):
        """Cancel only a conditional access that is absent in the selected branch."""
        condition = state.program.conditions.get(state.key)
        if not condition or not condition.reserved:
            return
        for sid in condition.reserved:
            if not self.unselected(state, sid):
                continue
            aid = state.frame.storage.get(sid)
            if aid:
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
        for field in ("engines", "control", "nic", "reduction"):
            for d in declarations:
                if field in d:
                    resource = d[field]
                    if isinstance(resource, str):
                        slots[rank, resource] = 1
                    else:
                        slots.update(resource)
        if state.grid is not None or not grids:
            return state.grid
        grid = grids[0]
        machine = self.vm.machine
        if (not machine or any(name not in grid for name in ("blocks", "threads", "registers"))
                or any(d != grid for d in grids)):
            raise StopRun(Failure("PENDING", "missing_resource", str(state.key), required="CTA"))
        uid = tuple(machine.devices)[rank]
        spec = machine.devices[uid]
        sms = grid.get("sm", spec["sm_count"])
        if not isinstance(sms, int) or not 0 < sms <= spec["sm_count"]:
            raise StopRun(Failure("REJECTED", "sm", str(state.key), actual=sms))
        blocks = grid["blocks"]
        placement = machine.occupancy(uid, dict(grid, static=grid.get("shared", grid.get("static", 0))), blocks)
        placement = replace(placement, wave_capacity=placement.per_sm * sms)
        return Launch(uid, placement, 0, blocks, grid.get("waves", ()), grid.get("grid_peak"),
                      grid.get("cooperative", "lease_until" in options), sms)

    def request(self, states, *, trial=False, restore=False):
        members, launches = [], []
        slots = Counter()
        memory = []
        for state in states:
            rank = state.key.rank
            options = state.options
            queued = state.ready_ns if state.ready_ns is not None else self.run.now
            members.append(Member(state.instance, state.launch.priority, queued, rank))
            if not restore:
                memory.extend(self.memory(state))
            slots.update(options.get("slots", {}))
            state.grid = self.resources(state, slots)
            if state.grid:
                launches.append(state.grid)
            if state.bound and state.bound.stages:
                amounts = [s.get("discrete", {}).get("slots", 0) for s in state.bound.stages]
                if max(amounts):
                    slots["compute", rank] += max(amounts)
        key = states[0].instance
        if len(states) > 1 and states[0].options.get("joint_slots"):
            slots.update(states[0].options["joint_slots"])
        return Request(key, members, slots, memory, trial, tuple(launches))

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
        cost = state.launch.submit_ns
        for sync in (*state.program.records, *state.program.waits):
            if sync.command == state.key:
                cost += sync.host_ns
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
        options = state.options
        instance = state.instance
        lookup = self.lookup_state(state, admission)
        before = sum(s.device_ns for s in state.program.waits if s.command == state.key)
        after = sum(s.device_ns for s in state.program.records if s.command == state.key)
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
        if after and not state.next_wave:
            yield "record", Stage(after)
