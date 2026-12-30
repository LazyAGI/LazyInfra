"""Translate late-bound instructions into resource demands and service stages."""
from collections import Counter
from dataclasses import replace
from math import ceil

from ..common.contracts import Failure, check, freeze
from ..hardware.performance import reserve_engines
from .arbiter import Launch
from .event_kernel import Stage
from .run_record import StopRun


class Resources:
    def __init__(self, machine, capacity, binder):
        self.machine = machine
        self.capacity = capacity
        self.binder = binder

    def resource(self, name, device):
        local = f"{device}.{name}"
        return local if local in self.capacity else name

    def rates(self, rates, device):
        mapped = Counter()
        for key, value in (rates or {}).items():
            if value:
                mapped[self.resource(key, device)] += value
        return mapped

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
        if not grids:
            return None
        grid = grids[0]
        machine = self.machine
        if (not machine or any(name not in grid for name in ("blocks", "threads", "registers"))
                or any(d != grid for d in grids)):
            raise StopRun(Failure("PENDING", "missing_resource", str(state.key), required="CTA"))
        uid = f"g{rank}"
        if uid not in machine.devices:
            uid = tuple(machine.devices)[rank]
        spec = machine.devices[uid]
        sms = grid.get("sm", spec["sm_count"])
        if type(sms) is not int or not 0 < sms <= spec["sm_count"]:
            raise StopRun(Failure("REJECTED", "sm", str(state.key), actual=sms))
        check(type(grid.get("exclusive_sm", False)) is bool, "invalid exclusive_sm")
        blocks = grid["blocks"]
        placement = machine.occupancy(uid, dict(grid, static=grid.get("shared", grid.get("static", 0))), blocks)
        if grid.get("exclusive_sm") and not placement.failure:
            # An exclusive CTA reserves the entire SM, wherever the arbiter finds it.
            placement = replace(placement, usage=spec["sm_limits"], per_sm=1)
        placement = replace(placement, wave_capacity=placement.per_sm * sms)
        return Launch(uid, placement, 0, blocks, grid.get("waves", ()), grid.get("grid_peak"),
                      grid.get("cooperative", "lease_until" in options), sms)

    def demand(self, state):
        slots = Counter(state.options.get("slots", {}))
        grid = self.resources(state, slots)
        amount = max((s.get("discrete", {}).get("slots", 0) for s in state.bound.stages), default=0)
        if amount:
            slots["compute", state.key.rank] += amount
        return freeze(slots), grid

    def host_cost(self, bound, options, isolated):
        # Native dispatch accounts for wait and record costs separately.
        lookup = dict(options.get("lookup", {}), isolated=isolated)
        cache = options.get("cache")
        if cache and cache["accesses"]:
            lookup = {}
        cost = 0
        for stage in bound.stages:
            if "totals" in stage or stage.get("packet"):
                continue
            profile = self.binder.performance.lookup(stage, lookup)
            if not profile.failure:
                cost += ceil(profile.fixed[0])
        return cost

    def stages(self, state, lookup, profiles):
        options = state.options
        instance = state.instance
        if state.bound.stages:
            for spec in state.bound.stages:
                profile = self.binder.lookup(spec, lookup, instance)
                profiles.append(profile)
                _, launch, tail = profile.fixed
                if spec.get("packet"):
                    launch = 0
                if launch and not (state.grid and state.grid.first):
                    yield "launch", Stage(launch)
                mapped = profile
                if "totals" not in spec:
                    mapped = replace(profile, rates=self.rates(profile.rates, profile.key["device"]))
                yield "body", Stage(profile.body, profile=mapped, domain=options.get("domain"),
                                    packet=bool(spec.get("packet")),
                                    channels=profile.key.get("channels", 1))
                if tail:
                    yield "tail", Stage(tail)
        else:
            duration = options.get("duration_ns", state.template.attrs.get("estimate_ns"))
            structural = (state.template.kind == "control" or state.key.purpose in
                          ("submit", "complete", "receive", "control"))
            if duration is None and not structural:
                raise StopRun(Failure("PENDING", "uncovered", str(instance),
                                      work=state.template.cost.executedWork, causes=(instance,)))
            if options.get("pause") and "at" not in options["pause"]:
                raise KeyError("at")
            yield "body", Stage(duration or 0, options.get("demands", {}),
                                options.get("weight", 1), options.get("cap", 1),
                                domain=options.get("domain"))
