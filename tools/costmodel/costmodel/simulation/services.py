"""Prepare shared launch services and sparse, period-local value alternatives.

Only templates, sparse overrides and declared dynamic expressions cross the
language boundary. Execution IDs, ports, queues, allocation requests and
publication state are assembled from the bound columns in the native run.
"""
from collections.abc import Mapping
from dataclasses import replace
from math import ceil
from types import SimpleNamespace

from _lazyinfra_costmodel import service_input

from ..common.contracts import ExecutionId, Failure, Incompatible, InputError, SignalId, count, digest
from ..common.encoding import byte_size
from ..common.units import ratio
from ..hardware.performance import _calibrate_combo, _reason, combo_members, primitive_duration, theoretical_step
from ..planning.columns import admit
from ..planning.exchange import packet_bytes
from ..planning.projection import GeneratedKeys
from .event_kernel import channel_count
from .memory import PoolConfig
from .run_record import StopRun, activity_tags, template_bytes
from .runtime_binding import RuntimeBinder
from .simulation_resources import Resources


NONE = (1 << 64) - 1
USAGE = ("threads", "warps", "registers", "shared", "blocks")
PARTS = ("wait", "launch", "body", "tail", "record", "save", "restore")
ERRORS = (StopRun, Incompatible, InputError, ValueError, KeyError, TypeError, IndexError)


def failure(exc):
    if isinstance(exc, (StopRun, Incompatible, InputError)):
        return exc.failure
    return Failure("INVALID_INPUT", "simulation", type(exc).__name__, actual=str(exc))


def optional(value):
    return NONE if value is None else value


class Symbols:
    """Retain the original key at each logical id for result materialization."""
    def __init__(self):
        self.keys = []
        self.index = {}

    def __call__(self, key):
        if key not in self.index:
            self.index[key] = len(self.keys)
            self.keys.append(key)
        return self.index[key]


def hardware(sim, plan, devices):
    pools = dict(sim.pools)
    slots = {}
    for rank in plan.ranks:
        slots["host", rank] = plan.schedule.devices[rank].depth
        if rank < len(devices):
            spec = devices[rank]
            for connection in range(1, spec["capabilities"].get("submission_connections", 1)):
                slots["host", rank, connection] = plan.schedule.devices[rank].depth
            slots["compute", rank] = spec["capabilities"].get("concurrency", 1)
            for engine, depth in spec.get("dma", {}).items():
                slots[rank, engine] = depth
            loc = sim.domains.get((rank, "device"), (rank, "device"))
            if spec.get("memory") is not None:
                pools.setdefault(loc, dict(capacity=spec["memory"]))
    if not sim.machine:
        for sid in plan.storage.objects:
            loc = sim.domains.get((sid.device, sid.domain), (sid.device, sid.domain))
            pools.setdefault(loc, dict(capacity=2**63 - 1))
    slots.update(sim.slots)
    return slots, [PoolConfig(device=r, domain=d, **pools[r, d]) for r, d in sorted(pools)]


class ServiceTemplate:
    """Transient view of one profile, excluding row-specific physical data."""
    __slots__ = ("id", "wave", "kind", "stages", "attrs", "expression", "table", "row")

    def __init__(self, table, row):
        self.table, self.row = table, row
        self.id, self.wave, self.kind, self.stages, expression, self.attrs = service_input(table, row)
        self.expression = expression or self.attrs.get("expr")

    @property
    def cost(self):
        # Only an uncovered primitive needs the original work in its failure.
        return self.table.field(self.row, "cost")

    @property
    def predecessors(self):
        signals = self.table.field(self.row, "requires")
        return tuple(dict.fromkeys(s.instruction for s in signals))


class Services:
    def __init__(self, simulator, plan, sequence):
        self.simulator, self.plan, self.sequence = simulator, plan, sequence
        self.symbols = Symbols()
        self.services, self.errors = [], []
        self.capacity = dict(simulator.machine.capacities if simulator.machine else {})
        self.capacity.update(simulator.capacity)
        self.binder = RuntimeBinder(simulator.performance, catalog=simulator.catalog)
        self.resources = Resources(simulator.machine, self.capacity, self.binder)
        self.tags = ["compute", "comm", "copy", "wait", "launch", "tail", "record", "save", "restore"]
        self.columns = plan.base.columns
        self.table = self.columns.handle
        self.index = GeneratedKeys(plan.base.packed) if plan.base.packed else self.columns.index
        self.dynamic_templates = {}

    def problem(self, exc):
        self.errors.append(failure(exc))
        return len(self.errors) - 1

    def device_info(self, uid, device):
        return (self.symbols(uid), device["sm_count"], device["warp_width"],
                device["register_unit"], device["shared_unit"], device["register_scope"] == "warp",
                [device["sm_limits"][k] for k in USAGE],
                [device["block_limits"].get(k, NONE) for k in USAGE])

    def pool_info(self, pool, devices):
        policies = [(self.symbols(name), p.align, p.split, p.growth, p.minimum, optional(p.quota),
                     p.blocking, p.return_empty, p.transferable, p.pinned, p.ideal)
                    for name, p in sorted(pool.pools.items())]
        limit = pool.capacity
        if self.simulator.machine and pool.domain == "device":
            physical = devices[pool.device].get("memory")
            if physical is not None:
                limit = min(limit, max(0, physical - self.simulator.reserve_bytes))
        return (pool.device, self.symbols(pool.domain), pool.capacity, pool.fixed,
                optional(pool.pinned), pool.fixed_pinned, policies, limit)

    def slots(self, table):
        return [(self.symbols(key), value) for key, value in table.items()]

    def window(self, stop_at):
        from ..evaluation.steady import WindowTracker
        tracker = getattr(stop_at, "__self__", None)
        if (type(tracker) is WindowTracker and stop_at.__func__ is WindowTracker.observe
                and not tracker.count):
            return tracker.period, tracker.stable, tracker.timed, tracker.cap, tracker.spread

    def cache_line(self, line):
        aid, version, offset = line
        return (aid.device, self.symbols(aid.domain), self.symbols(aid.pool), aid.segment,
                aid.block, aid.generation, self.symbols(version), self.symbols(offset))

    def calibrations(self):
        model = self.simulator.performance
        result = []
        for spec in (model.combinations or {}).values() if model else ():
            signature = combo_members(spec)
            if not signature:
                continue
            disabled = model.disabled.get(spec["id"], "")
            members = []
            if not disabled:
                try:
                    correction = _calibrate_combo(spec, [model.measured[k] for k in spec["points"]])
                except (ValueError, TypeError, ArithmeticError, KeyError) as error:
                    disabled = _reason(error)
            for i, (point, priority, channels) in enumerate(signature):
                rates, weight, cap = (), 1, 1
                if not disabled:
                    device = model.points[point]["key"]["device"]
                    rates = self.slots(self.resources.rates(correction["demands"][i], device))
                    weight, cap = correction["weights"][i], correction["caps"][i]
                members.append((self.symbols(point), priority, channels, rates, weight, cap))
            result.append((self.symbols(spec["domain"]), self.symbols(spec["id"]),
                           *spec["load"], members, disabled))
        return result

    def grid(self, state):
        launch = state.grid
        spec = self.simulator.machine.devices[launch.device]
        usage = launch.residency.usage
        declaration = next((s["discrete"] for s in state.bound.stages
                            if not s.get("packet") and "blocks" in s.get("discrete", {})),
                           state.options.get("discrete", {}))
        exclusive = usage is spec["sm_limits"]
        threads = declaration.get("threads", usage["threads"])
        lanes = (ceil(threads/spec["warp_width"]) * spec["warp_width"]
                 if spec["register_scope"] == "warp" else threads)
        registers = declaration.get("registers", usage["registers"] // lanes)
        shared = (declaration.get("shared", declaration.get("static", 0)) +
                  declaration.get("dynamic", 0) + declaration.get("reserved", 0)
                  if declaration else usage["shared"])
        # A duration-only control, or a calibrated wave, already names the
        # cost of one admission. Only whole-grid counters are divisible.
        stages = state.bound.stages
        whole = bool(stages) and all("totals" in stage for stage in stages)
        return (self.symbols(launch.device), launch.remaining, threads, registers, shared, launch.first,
                optional(launch.sm_count), optional(launch.grid_peak), launch.cooperative, exclusive,
                [declaration.get("limits", {}).get(k, NONE) for k in USAGE], launch.calibrated,
                whole, whole and declaration.get("uniform_cta", False))

    def fixed_steps(self, stages):
        """Compile constant theoretical work without allocating transient Stage objects."""
        steps = []
        for stage in stages:
            work = stage["totals"]
            lower = primitive_duration(work, stage["peaks"])
            launch, duration, tail = theoretical_step(stage)
            demands = [(self.symbols(key), ratio(value)/duration) for key, value in work.items() if value]
            if launch:
                steps.append((1, launch, (), 1, 1, 1, NONE, NONE, NONE, 0, 1, False, 0))
            steps.append((2, duration, demands, 1, 1, 1, NONE, NONE, NONE, 0,
                          channel_count(stage["key"].get("channels", 1)), True, lower))
            if tail:
                steps.append((3, tail, (), 1, 1, 1, NONE, NONE, NONE, 0, 1, False, 0))
        return steps

    def variants(self, state, data):
        readings = 0
        cache = state.options.get("cache")
        if cache:
            self.symbols((state.key.rank, cache.get("partition", 0)))
            for action, _, version, offset in cache["accesses"]:
                if action not in ("read", "write"):
                    raise ValueError(f"invalid cache action: {action}")
                self.symbols(version)
                self.symbols(offset)
                readings += action == "read"
        waves = {0}
        if (grid := state.grid) and any("totals" not in s for s in state.bound.stages):
            if grid.grid_peak is not None:
                waves = {grid.grid_peak}
            elif isinstance(candidates := grid.candidates(), tuple):
                waves = set(candidates)
                remaining = [grid.remaining] if len(candidates) > 1 else []
                if not remaining and (tail := grid.remaining % candidates[0]):
                    waves.add(tail)
                seen = set(remaining)
                while remaining:
                    n = remaining.pop()
                    for size in replace(grid, remaining=n).candidates():
                        waves.add(size)
                        if n > size and n-size not in seen:
                            seen.add(n-size)
                            remaining.append(n-size)
        variants = []
        for issued in sorted(waves):
            for hits in range(readings + 1):
                lookup = dict(state.options.get("lookup", {}), isolated=self.isolated)
                if issued:
                    lookup.update(wave="grid" if grid.grid_peak is not None else issued, residency=issued)
                if cache:
                    lookup.update(lines=range(readings), ordered=range(hits), bins=cache["bins"])
                profiles = []
                steps = []
                error = NONE
                try:
                    for kind, stage in self.resources.stages(state, lookup, profiles):
                        profile = stage.profile
                        basis = profile.basis if profile else None
                        variable = NONE
                        if stage.domain is not None and basis and basis.method == "exact":
                            variable = self.symbols(self.resources.resource("HBM", profile.key["device"]))
                        steps.append((PARTS.index(kind), stage.duration, self.slots(stage.demands), stage.weight,
                                      stage.cap, 1, 0 if stage.packet else NONE,
                                      self.symbols(stage.domain) if stage.domain is not None else NONE,
                                      self.symbols(basis.id) if basis else NONE,
                                      0, stage.channels, bool(profile and profile.source in ("theory", "isolated")),
                                      profile.lower if profile else 0, variable))
                except ERRORS as exc:
                    error = self.problem(exc)
                variants.append((issued, hits, len(self.services), steps, error))
                self.services.append(tuple(profiles))
        data["variants"] = variants


    def template(self, row):
        if self.plan.base.packed:
            return self.plan.base.packed.prototypes[self.columns.profile[row]]
        return ServiceTemplate(self.table, row)

    def dynamic_template(self, row):
        if row not in self.dynamic_templates:
            self.dynamic_templates[row] = self.template(row)
        return self.dynamic_templates[row]

    def key(self, row):
        if self.plan.base.packed:
            return self.plan.base.packed.key(row)
        return self.dynamic_template(row).id

    def sample(self, row, attempt, template=None):
        if self.plan.base.packed:
            wave, key = self.columns.wave[row], self.key(row)
        else:
            template = template or self.dynamic_template(row)
            wave, key = template.wave, template.id
        return ExecutionId(self.plan.fingerprint, self.sequence.index, 0, attempt, wave, key)

    def service(self, row, template, options, attempt=0, bindings=None, condition=None):
        key = self.key(row) if self.plan.base.packed else template.id
        state = SimpleNamespace(template=template, key=key, options=options, grid=None)
        tags = []
        for tag in activity_tags(template, "body"):
            if tag not in self.tags:
                self.tags.append(tag)
            tags.append(self.tags.index(tag))
        settings = dict(activity=tags, joint=self.slots(options.get("joint_slots", {})))
        if (self.constants and not options and not condition and not bindings and
                not template.expression and
                template.stages and all("totals" in stage and not stage.get("packet")
                                        for stage in template.stages)):
            state.bound = template
            try:
                declaration = (key.rank, tuple(s.get("discrete") for s in template.stages))
                if declaration not in self.placements:
                    slots, state.grid = self.resources.demand(state)
                    demand = {"slots": self.slots(slots)}
                    if state.grid:
                        demand["grid"] = self.grid(state)
                    self.placements[declaration] = demand
                settings.update(self.placements[declaration])
            except ERRORS as exc:
                settings["request_error"] = self.problem(exc)
                return settings, {}
            try:
                steps = self.fixed_steps(template.stages)
                settings["variants"] = [(0, 0, 0, steps, NONE)]
            except ERRORS as exc:
                settings["variants"] = [(0, 0, 0, (), self.problem(exc))]
            return settings, {}
        state.instance = self.sample(row, attempt, template)
        values = dict(options=options, kind=template.kind)
        if self.plan.base.packed:
            values.update(attributes=template.attrs, phase=template.phase,
                          stage=template.stage, accesses=template.cost.accesses)
        try:
            if key.purpose == "send":
                message = self.plan.messages[template.attrs["message"]]
                if "payload_expr" in options:
                    options["payload"] = options.pop("payload_expr").evaluate(bindings)
                payload = count(options.setdefault("payload", message.payload), "payload")
                if "wire" in options:
                    count(options["wire"], "wire")
                elif payload != message.payload:
                    call = self.plan.base.exchanges.calls[template.attrs["index"]]
                    options["wire"] = packet_bytes(payload, call.request, call.rule, message.key.kind)
            state.bound = self.binder.resolve(template, bindings or {}, instance=state.instance,
                                              condition=condition, options=options, profile=True)
            values["bound"] = state.bound
        except ERRORS as exc:
            settings["bind_error"] = self.problem(exc)
            return settings, values
        try:
            if self.simulator.performance and state.bound.stages:
                settings["extra"] = self.resources.host_cost(state.bound, options, self.isolated)
            slots, state.grid = self.resources.demand(state)
            settings["slots"] = self.slots(slots)
            if state.grid:
                settings["grid"] = self.grid(state)
                values["grid"] = state.grid
            self.variants(state, settings)
        except ERRORS as exc:
            settings["request_error"] = self.problem(exc)
        return settings, values

    def dynamic(self, rows, attempt, update):
        """Specialize finite alternatives. Native binding requires matching publications."""
        specs = {}
        for row in rows:
            template = self.dynamic_template(row)
            opts = dict(template.attrs.get("runtime", {}))
            override = update.get("bindings", {}).get(self.key(row))
            if override is not None:
                if not isinstance(override, Mapping):
                    raise ValueError("binding must be a mapping")
                opts.update(override)
            specs[row] = opts
        decisions, groups = {}, {}
        publications, errors = {}, {}
        for row, options in specs.items():
            template = self.dynamic_templates[row]
            values = dict(options.get("publish", {}))
            for ref, route in options.get("route_counts", {}).items():
                if route not in update.get("routes", {}):
                    eid = self.sample(row, attempt)
                    errors[row] = self.problem(StopRun(Failure(
                        "PENDING", "route", str(eid), required=route, causes=(eid,))))
                    break
                values[ref] = len(update["routes"][route])
            for ref, value in values.items():
                decisions[self.key(row).rank, template.wave, ref] = row
                publications[row, ref] = value
            if "bitmap" in options:
                token = template.attrs["group"], template.attrs["serial"]
                groups.setdefault(token, []).extend(options["bitmap"].items())

        def resolve(row, ref):
            seen = set()
            while (row, ref) in publications and row not in seen:
                seen.add(row)
                value = publications[row, ref]
                if not isinstance(value, SignalId):
                    return count(value)
                row = self.index[value.instruction]
            raise KeyError(ref)

        payloads = {}
        for row in sorted(rows, key=lambda i: self.key(i).purpose == "receive"):
            key = self.key(row)
            template = self.dynamic_templates[row]
            options = specs[row]
            condition = self.plan.ranks[key.rank].conditions.get(key)
            refs = condition.symbols if condition else ()
            if "payload_expr" in options:
                refs = (*refs, *options["payload_expr"].symbols)
            needed, missing, checked = {}, [], []
            values = {}
            for emitted in ("publish", "route_counts"):
                for ref in options.get(emitted, {}):
                    try:
                        values[ref] = resolve(row, ref)
                    except ERRORS as exc:
                        if row not in errors:
                            errors[row] = self.problem(exc)
            for ref in refs:
                producer = options.get("counts", {}).get(ref)
                source = (self.index[producer] if producer is not None
                          else decisions.get((key.rank, template.wave, ref)))
                if source is None and hasattr(ref, "value_id"):
                    parents = map(self.index.__getitem__, template.predecessors)
                    source = next((p for p in parents
                                   if (self.table.attribute(p, "local") or (None,))[0]
                                   == ref.value_id.node.index), None)
                if source is None or (source, ref) not in publications:
                    missing.append(("scalar", ref) if source is None else self.sample(source, attempt))
                    continue
                try:
                    needed[ref] = resolve(source, ref)
                    checked.append((source, ref, needed[ref]))
                except ERRORS:
                    missing.append(self.sample(source, attempt))
            if "bitmap" in options:
                flags = []
                for ref, producer in groups[template.attrs["group"], template.attrs["serial"]]:
                    source = self.index[producer]
                    try:
                        value = resolve(source, ref)
                        flags.append(bool(value))
                        checked.append((source, ref, value))
                    except ERRORS:
                        missing.append(self.sample(source, attempt))
                options = dict(options, union=any(flags))
            if key.purpose == "receive":
                message = self.plan.messages[template.attrs["message"]]
                options.setdefault("payload", payloads.get(message.key, message.payload))
            settings, info = self.service(row, template, options, attempt, needed, condition)
            if not self.plan.base.packed and "bound" in info and info["bound"].cost:
                self.allocation_sizes(key, info)
            if key.purpose == "send" and "bound" in info:
                payloads[template.attrs["message"]] = info["bound"].payload
            if row in errors:
                settings["publish_error"] = errors[row]
            forwarded = {ref: self.index[v.instruction]
                         for ref, v in options.get("publish", {}).items()
                         if isinstance(v, SignalId) and ref not in options.get("route_counts", {})}
            info.update(missing=tuple(missing), inputs=checked, publications=values, forwarded=forwarded)
            if condition and "bound" in info:
                info["unretain"] = tuple(sid for sid in condition.reserved
                                         if sid not in info["bound"].retained
                                         and key not in self.plan.base.storage.objects[sid].release)
            for ref, producer in options.get("host_counts", {}).items():
                parent = self.index[producer]
                source = self.dynamic_template(parent)
                if getattr(ref, "memory", None) == "device" and not (
                        source.kind == "copy" and source.attrs.get("protocol") == "D2H"):
                    settings["host_error"] = self.problem(StopRun(Failure(
                        "REJECTED", "host_copy", str(key), actual=producer, required=ref,
                        causes=(self.sample(parent, attempt), self.sample(row, attempt)))))
            yield row, settings, info

    def allocation_sizes(self, key, info):
        storage = self.plan.storage
        sizes = {}
        for sid in storage.acquire.get(key, ()):
            obj = storage.objects[sid]
            if not obj.expression:
                continue
            traits = obj.expression.traits
            if traits.get("grouped") and "work_key" not in traits:
                dims = info["bound"].cost.emitted.dims
                sizes[sid] = byte_size((sum(dims["rows"]), dims["n"]), obj.dtype)
        if sizes:
            info["sizes"] = sizes

    def compile(self, stop_at, config, options):
        sim, plan, seq = self.simulator, self.plan, self.sequence
        devices = sim.machine.devices if sim.machine else {}
        by_rank = tuple(devices.values())
        limits, pools = hardware(sim, plan, by_rank)
        self.isolated = len(plan.schedule.streams) == 1
        if plan.base.packed and not options["empty_boundary"]:
            # Compact schedules omit the derived stream map. An expanded view
            # has one stream exactly when all launches share one rank and lane.
            lanes = plan.schedule.lanes
            self.isolated = len(plan.ranks) == 1 and all(lane == lanes[0] for lane in lanes)
        templates = 0
        if seq.limits.host_bytes is not None:
            # The legacy logical footprint includes the public D01 expanded plan.
            reference = plan
            if plan.base.packed and any(u.get("bindings") for u in seq.updates):
                reference = plan._account_view()
                if isinstance(reference, Failure):
                    return reference
            templates = template_bytes(reference, seq)
            del reference
        model = sim.performance
        self.constants = (not options["detail"] and seq.limits.host_bytes is None
                          and model and model.mode == "theory" and not model.combinations)
        self.placements = {}
        settings, profiles, sparse = [], [], []
        if not options["window"]:
            bindings = {key for update in seq.updates for key in update.get("bindings", {})}
            examples = memoryview(self.table.representatives()).cast("I")
            for profile, row in enumerate(examples):
                if profile % 256 == 0:
                    admit("simulation.services", 256 * 4096)
                if row == (1 << 32) - 1:
                    settings.append({})
                    profiles.append({})
                    continue
                template = self.template(row)
                runtime = template.attrs.get("runtime", {})
                key = self.key(row) if plan.base.packed else template.id
                if (key in plan.ranks[key.rank].conditions or key.purpose in ("send", "receive")
                        or runtime.keys() & {"publish", "route_counts", "payload_expr", "bitmap",
                                             "host_counts", "draw"}):
                    self.dynamic_templates[row] = template
                    sparse.append(profile)
                    settings.append({})
                    profiles.append({})
                else:
                    if key in bindings:
                        self.dynamic_templates[row] = template
                    data, values = self.service(row, template, runtime)
                    settings.append(data)
                    profiles.append(values)
        selected = set(memoryview(self.table.select_profiles(sparse)).cast("I")) if sparse else set()
        overrides, updates = [], []
        for attempt, update in enumerate(seq.updates):
            if not options["window"]:
                rows = selected.union(map(self.index.__getitem__, update.get("bindings", {})))
                for row, data, values in self.dynamic(rows, attempt, update):
                    overrides.append((attempt, row, len(settings)))
                    settings.append(data)
                    profiles.append(values)
            mesh = None if options["window"] else self.binder.grouping(plan.base.training, update.get("visible"))
            timers = []
            for name, spec in update.get("timers", {}).items():
                ns = count(spec["ns"] if isinstance(spec, Mapping) else spec)
                trim = ()
                if isinstance(spec, Mapping) and "trim" in spec:
                    device, domain, pool = spec["trim"]
                    trim = device, self.symbols(domain), self.symbols(pool)
                timers.append((name, ns, trim))
            updates.append(dict(mesh=mesh, timers=timers))
        used = {p.basis.id for _, p in self.binder.primitives.values() if p.source == "isolated"}
        source = plan.source if sim.machine and getattr(model, "source", "synthetic") != "synthetic" else "synthetic"
        costs = [(rank, dev.host_record_ns, dev.host_wait_ns, dev.record_ns, dev.wait_ns)
                 for rank, dev in plan.schedule.devices.items()]
        data = dict(rows=plan.native, options=options, templates=templates, costs=costs,
                    fixed=plan.schedule.fixed_submit, multi=plan.multiqueue, local=bool(plan.schedule.order),
                    slots=self.slots(limits), capacity=self.slots(self.capacity),
                    machines=[self.device_info(k, d) for k, d in devices.items()],
                    pools=[self.pool_info(pool, by_rank) for pool in pools],
                    initial_cache=[(self.symbols(k), [self.cache_line(line) for line in lines])
                                   for k, lines in sim.initial_cache.items()],
                    staging=optional(plan.schedule.policy.get("staging_bytes")), loads=self.slots(sim.loads),
                    calibrations=self.calibrations(), strict=not model or model.mode == "strict",
                    window=self.window(stop_at), settings=settings, overrides=overrides, tags=self.tags,
                    period=len(seq.updates), cycles=seq.cycles, index=seq.index, drain=seq.drain,
                    limits=[optional(x) for x in (seq.limits.resident, seq.limits.events, seq.limits.time)],
                    cancel=optional(seq.cancel_ns), isolated=self.isolated)
        data["documents"] = dict(plan=config, source=source, sequence=seq, sequence_key=digest(seq),
                                 work=plan.base.work, limits=limits, ranks=tuple(plan.ranks),
                                 capacities=self.capacity, machines=devices, domains=sim.domains,
                                 unmatched=sorted(set(model.isolated)-used) if model and model.isolated else (),
                                 profiles=profiles, services=self.services, symbols=self.symbols.keys,
                                 errors=self.errors, updates=updates, terminals=plan.terminals,
                                 initial=tuple(s.ordinal for s in plan.base.packed.states.values())
                                 if plan.base.packed else ())
        connections = [d["capabilities"].get("submission_connections", 1) for d in by_rank]
        if any(n > 1 for n in connections):
            data["documents"]["submission_connections"] = connections
        return data
