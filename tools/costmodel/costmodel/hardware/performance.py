"""Immutable, versioned stage services and resource rates. No runtime clocks here."""
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from itertools import chain
from statistics import median

from ..common.contracts import (Failure, Incompatible, InputError, FrozenRecord, count, digest, dumps, freeze,
                                validate, validate_count, check, uint64)
from ..common.units import ratio
from .hardware import service_status
from .specification import hardware as specification, traffic, _observations, fields, positive
from .calibration import Basis, estimate, Disabled, derive, measurement, require, validate_key, verify, without_axis


def lower_bound(serial, peaks):
    """Mandatory work only. One mapping per serial part, parallel within a part."""
    total = Fraction(0)
    for part in serial:
        work = ((k, count(v, k)) for k, v in part.items())
        total += max((v / rate for k, v in work
                      if k in peaks and (rate := ratio(peaks[k])) > 0), default=0)
    return total


def primitive_duration(totals, rates, *, estimate=False):
    duration = 0
    for key, amount in totals.items():
        rate = ratio(rates.get(key, 0))
        if type(amount) is float:
            amount = ratio(amount)
        validate(type(amount) in (int, Fraction) and rate > 0 and (estimate or amount >= 0),
                 "invalid_work", "primitive", totals, rates)
        duration = max(duration, amount / rate)
    return duration


def theoretical_step(stage):
    totals, rates = stage["totals"], stage.get("effective", {})
    duration = primitive_duration(totals, rates)
    launch, tail = stage.get("launch_ns", 0), getattr(stage.get("hop"), "latency", 0)
    validate(launch >= 0 and tail >= 0 and
             all(ratio(rates[k]) <= ratio(stage["peaks"][k]) for k in totals if totals[k]),
             "invalid_work", "primitive", totals, rates)
    return launch, duration, tail


def cache_state(lines, ordered, bins):
    """Pre-launch cache classification. 'ordered' is a snapshot of one visible partition."""
    if lines is None or ordered is None:
        return None
    if (isinstance(lines, range) and isinstance(ordered, range)
            and lines.start == ordered.start == 0 and lines.step == ordered.step == 1):
        hits = min(len(lines), len(ordered))
    else:
        visible = set(ordered)
        hits = sum(k in visible for k in lines)
    share = Fraction(hits, len(lines)) if lines else Fraction(0)
    labels = [label for lo, hi, label in bins if ratio(lo) <= share < ratio(hi)
              or share == ratio(hi) == 1 and ratio(lo) <= share]
    return labels[0] if len(labels) == 1 else None


def reserve_engines(rank, declarations, slots):
    """Sum explicit counts and distinct local engines per stage, then take the serial peak."""
    peak = Counter()
    for spec in declarations:
        demand = Counter()
        local = {}
        for field in ("engines", "control", "nic", "reduction"):
            resource = spec.get(field)
            if isinstance(resource, str):
                local[rank, resource] = 1
            elif resource is not None:
                if isinstance(resource, Mapping):
                    check(all(map(uint64, resource.values())), "invalid engine count")
                demand.update(resource)
        demand.update(local)
        peak |= demand
    slots.update(peak)


def transfer_resources(key, discrete, totals, wire="wire"):
    """Verify transport-specific declarations, retaining actual binding ids as values."""
    required = {"dma": ("engines",), "kernel": ("blocks", "registers", "sm"),
                "offload": ("control", "nic", "reduction")}
    mode = key["transport"]
    require(mode in required, "transport")
    require(all(k in discrete for k in required[mode]), "missing_resource")
    require(wire in totals and totals[wire] == key["size"], "wire")
    require("src" in totals and "dst" in totals, "missing_resource")
    if mode == "kernel":
        require("HBM" in totals, "missing_resource")
    return required[mode]


def _basis_field(name):
    """A pending service has no duration or fixed charges yet."""
    return property(lambda profile: None if profile.basis is None else getattr(profile.basis, name))


class ServiceProfile(FrozenRecord):
    key: Mapping
    version: str
    source: str
    lower: object
    discrete: Mapping
    workspace: int
    basis: object = None
    rates: object = None
    failure: object = None
    disabled: object = None
    weight: object = 1
    cap: object = 1
    combination: object = None

    status = property(service_status)
    duration = _basis_field("duration")
    body = _basis_field("body")
    fixed = _basis_field("fixed")


def weighted_rates(demands, capacity, weights, caps):
    """Exact progressive filling. All unfrozen participants advance at x[i] / weight[i] = height."""
    require(len(weights) == len(caps) == len(demands), "participants")
    weights, caps = tuple(map(ratio, weights)), tuple(map(ratio, caps))
    unit = all(v == 1 for v in (*weights, *caps))
    require(unit or all(w > 0 for w in weights) and all(0 <= c <= 1 for c in caps), "limits")
    consumers = defaultdict(dict)
    for i, row in enumerate(demands):
        for key, amount in row.items():
            require(key in capacity, "capacity")
            amount = ratio(amount)
            require(amount >= 0, "demand")
            if amount:
                consumers[key][i] = amount
    # A resource fitting every cap can never constrain a filling step.
    result = list(caps)
    residual, slope, height = {}, {}, {}
    for key, row in consumers.items():
        limit = ratio(capacity[key])
        peak = sum(row.values()) if unit else sum(v * caps[i] for i, v in row.items())
        if peak > limit:
            residual[key] = Fraction(limit)
            slope[key] = peak if unit else sum(v * weights[i] for i, v in row.items())
            height[key] = residual[key] / slope[key]
    while height:
        level = min(height.values())
        require(level >= 0, "capacity")
        # Resolve earlier caps before jointly freezing tied bottlenecks.
        tied = [k for k, h in height.items() if h == level]
        users = {i for k in tied for i in consumers[k]}
        capped = () if unit else [i for i in users if caps[i] < level * weights[i]]
        if not capped:
            for key in tied:
                del height[key]
        for i in capped or users:
            if not capped:
                result[i] = level if unit else level * weights[i]
            for link in demands[i]:
                if link not in height or i not in consumers[link]:
                    continue
                amount = consumers[link].pop(i)
                residual[link] -= amount * result[i]
                slope[link] -= amount if unit else amount * weights[i]
                if not slope[link] or unit and residual[link] >= slope[link]:
                    del height[link]
                else:
                    height[link] = residual[link] / slope[link]
    return tuple(result)


class Combination(FrozenRecord):
    profiles: tuple
    fractions: tuple
    id: object = None
    failure: object = None

    status = property(service_status)


def combo_members(spec):
    points, priorities, channels = (spec.get(k, ()) for k in ("points", "priorities", "channels"))
    load = spec.get("load", ())
    if not (all(isinstance(v, (list, tuple)) for v in (points, priorities, channels, load))
            and 2 <= len(points) == len(priorities) == len(channels) and spec.get("domain") is not None
            and len(load) == 2 and all(type(v) in (int, float, Fraction) for v in load) and load[0] < load[1]
            and all(type(p) is int and -2**63 <= p < 2**63 for p in priorities)
            and all(uint64(c) and c for c in channels)):
        return ()
    return tuple(zip(points, priorities, channels))


def _calibrate_combo(spec, bases):
    n = len(bases)
    require(spec.get("independent") is True and len(spec["checks"]) == n and n > 1, "checks")
    require(len({c["id"] for c in spec["checks"]}) == n, "checks")
    windows = spec["windows"]
    width = ratio(spec["window_ns"])
    require(width > 0 and windows and all(len(row) == n for row in windows), "windows")
    controls = spec.get("controls", {})
    ratios, totals, caps, demands = [], [], [], []
    for i, base in enumerate(bases):
        require(base.totals is not None, "missing_resource")
        event = [tuple(map(ratio, row[i])) for row in windows]
        require(all(0 < p <= 1 and b >= 0 for p, b in event), "zero_progress")
        ratios.append(median(p * base.body / width for p, _ in event))
        volume = dict(base.totals)
        # p is the observed completed fraction. bytes / p is the total at unit
        # work, including the cold-traffic case where the solo counter was zero.
        hbm = median(b / p for p, b in event)
        cap = Fraction(1)
        if str(i) in controls:
            control = controls[str(i)]
            require(control.get("non_bandwidth") and control.get("spare"), "control")
            require(hbm == volume.get("HBM", 0), "duplicate_loss")
            cap = min(cap, median([ratio(p) for p in control["ratios"]]))
            require(cap > 0, "zero_progress")
        if "HBM" in volume or hbm:
            volume["HBM"] = hbm
        totals.append(volume)
        demands.append({k: v / base.body for k, v in volume.items()})
        caps.append(cap)
    mean = sum(ratios) / n
    weights = [x/mean for x in ratios]
    capacity = spec["capacity"]
    fractions = weighted_rates(demands, capacity, weights, caps)
    for k, limit in capacity.items():
        measured = sum(d.get(k, 0)*v for d, v in zip(demands, ratios))
        require(measured <= ratio(limit), "capacity")
    for i, base in enumerate(bases):
        x = fractions[i]
        require(x > 0, "zero_progress")
        check = spec["checks"][i]
        require(check["id"] not in spec["points"] and check["x"] == i, "checks")
        progress = min(1, x*ratio(check["window_ns"])/base.body)
        verify(check, sum(base.fixed)+base.body/x, totals[i], progress)
    return freeze(dict(weights=weights, caps=caps, demands=demands, fractions=fractions))


def _reason(error):
    return str(error) if isinstance(error, Disabled) else "metadata"


def _scope(spec, state):
    """Whole-record applicability and isolation are caller-proved properties."""
    evidence = spec.evidence
    require(spec.totals is not None or state.get("isolated"), "timing_only")
    require(not evidence.get("inseparable") or state.get("serial"), "serial_only")
    if evidence.get("collective"):
        require(state.get("isolated") and state.get("indivisible"), "whole_only")
    if evidence.get("covers"):
        require(tuple(state.get("covers", ())) == evidence["covers"], "covered_stages")


class PerformanceModel(FrozenRecord):
    version: str
    source: str
    points: Mapping
    fits: Mapping
    interpolation: Mapping
    combinations: Mapping
    measured: Mapping
    disabled: Mapping
    dependencies: Mapping
    mode: str = "strict"
    isolated: object = None

    @classmethod
    def build(cls, table):
        if isinstance(table, cls):
            return table
        version = table.get("version")
        validate(version is not None, "version", "performance")
        sections = {name: {} for name in ("points", "fits", "interpolation", "combinations")}
        points = sections["points"]
        measured, disabled, dependencies = {}, {}, {}
        for name, index in sections.items():
            for spec in table.get(name, ()):
                k = spec["id"]
                validate(k not in dependencies, "duplicate", "performance", k)
                index[k] = freeze(spec)
                dependencies[k] = (*spec.get("points", ()), *(c["id"] for c in spec.get("checks", ())))
        for k, point in points.items():
            try:
                measured[k] = measurement(point, version)
            except (ValueError, TypeError, KeyError, ArithmeticError) as error:
                disabled[k] = _reason(error)
        for k, spec in chain.from_iterable(index.items() for index in sections.values()):
            deps = dependencies[k]
            if spec.get("revoked") or k in table.get("revoked", ()):
                disabled[k] = "revoked"
            elif spec.get("version") != version:
                disabled[k] = "version"
            elif any(d in table.get("revoked", ()) for d in deps):
                disabled[k] = "revoked"
            elif reason := next((disabled[d] for d in deps if d in disabled), None):
                disabled[k] = reason
            elif any(d not in points for d in spec.get("points", ())):
                disabled[k] = "dependency"
        for k in disabled:
            measured.pop(k, None)
        mode = table.get("mode", "strict")
        validate(mode in ("theory", "mixed", "strict"), "evidence", "performance", mode)
        return cls(version, table.get("source", "synthetic"), **sections, measured=measured, disabled=disabled,
                   dependencies=dependencies, mode=mode, isolated=table.get("isolated"))

    fingerprint = property(digest)

    def _candidates(self, key, disabled):
        encoded = dumps(key)
        exact = [k for k, p in self.points.items()
                 if k in self.measured and p.get("key") == key and dumps(p["key"]) == encoded]
        if len(exact) == 1:
            yield self.measured[exact[0]]
        elif exact:
            disabled.update({k: "point_conflict" for k in exact})
        fits = []
        if self.fits and key.get("kind") == "transfer":
            scope = without_axis(key, "size")
            for k, spec in self.fits.items():
                if k in disabled or without_axis(spec["key"], "size") != scope:
                    continue
                lo, hi = spec["interval"]
                if lo <= key["size"] < hi:
                    fits.append(spec)
                else:
                    disabled[k] = "range"
        interps = [spec for k, spec in self.interpolation.items()
                   if k not in disabled and spec["key"] == key and dumps(spec["key"]) == encoded]
        for method, records in (("fit", fits), ("interpolation", interps)):
            if len(records) > 1:
                reason = "fit_overlap" if method == "fit" else "axis_conflict"
                disabled.update({r["id"]: reason for r in records})
            elif records:
                spec = records[0]
                try:
                    yield derive(spec, key, method, self.points, self.measured, disabled)
                except (ValueError, TypeError, ArithmeticError, KeyError) as error:
                    disabled[spec["id"]] = _reason(error)

    def lookup(self, stage, state=None):
        """Query with the bound shape and a snapshot of startup cache and residency."""
        if "totals" in stage:
            return self._primitive(stage)
        state = state or {}
        key = dict(stage["key"])
        key.update((field, state[field]) for field in ("cache", "residency", "wave") if field in state)
        if "lines" in state:
            key["cache"] = cache_state(state["lines"], state.get("ordered"), state["bins"])
            if key["cache"] is None and state.get("pattern") is not None:
                key["cache"] = ("pattern", state["pattern"])
        key = freeze(key)
        peaks = stage.get("peaks", {})
        work = stage.get("essential", ())
        lower = lower_bound(work, peaks)
        discrete = stage.get("discrete", {})
        workspace = count(stage.get("workspace", 0), "workspace")
        disabled = dict(self.disabled)

        reason = "uncovered"
        try:
            validate_key(key)
            for basis in self._candidates(key, disabled):
                try:
                    _scope(basis, state)
                    require(basis.body >= lower, "lower_bound")
                    require(basis.workspace >= workspace, "workspace")
                    totals = basis.totals
                    rates = None
                    if totals is not None:
                        require(bool(totals) or state.get("isolated"), "missing_resource")
                        require(set(stage.get("required_resources", ())) <= totals.keys(), "missing_resource")
                        if key["kind"] == "transfer":
                            transfer_resources(key, discrete, totals, stage.get("wire", "wire"))
                        rates = {r: amount/basis.body for r, amount in totals.items()}
                        require(all(r not in peaks or v <= ratio(peaks[r]) for r, v in rates.items()), "capacity")
                    return ServiceProfile(key, self.version, self.source, lower, discrete, basis.workspace,
                                          basis, rates, disabled=disabled)
                except Disabled as error:
                    disabled[basis.id] = str(error)
        except (ValueError, TypeError, ArithmeticError, KeyError) as error:
            reason = _reason(error)
        location = stage["location"] if "location" in stage else digest(key)
        failure = Failure("PENDING", reason, location, work=work, lower=lower, causes=tuple(disabled.items()))
        return ServiceProfile(key, self.version, self.source, lower, discrete, workspace,
                              failure=failure, disabled=disabled)

    def _primitive(self, stage):
        key, totals, peaks = stage["key"], stage["totals"], stage["peaks"]
        lower = primitive_duration(totals, peaks)
        identifier = digest(key)
        sample = (self.isolated or {}).get(identifier) if self.mode != "theory" else None
        launch = latency = 0
        if sample:
            point = dict(key=key, version=self.version, groups=sample["groups_ns"],
                         meta=dict(sample, independent=True))
            try:
                body, _, _ = estimate(point, self.version)
                require(body >= lower, "lower_bound")
            except Disabled as exc:
                raise InputError("microbenchmark", identifier, str(exc)) from exc
        elif self.mode == "strict":
            return ServiceProfile(key, self.version, "strict", lower, stage["discrete"], 0,
                                  failure=Failure("PENDING", "uncovered", identifier, work=totals))
        else:
            launch, body, latency = theoretical_step(stage)
        source = "isolated" if sample else "theory"
        basis = Basis(identifier, source, (0, launch, latency), body, totals, 0, (), {})
        rates = {k: ratio(v)/body for k, v in totals.items() if v}
        return ServiceProfile(key, self.version, source, lower, stage["discrete"], 0, basis, rates)

    def concurrent(self, profiles, domain, priorities, channels, load):
        """Always pass launch profiles. Recompute corrections from solo measurements."""
        profiles = tuple(profiles)
        ids = tuple(p.basis.id if p.basis else None for p in profiles)
        try:
            require(len(ids) == len(priorities) == len(channels), "uncovered_combo")
            participants = tuple(zip(ids, priorities, channels))
            matched = []
            for s in self.combinations.values():
                signature = combo_members(s)
                if not signature or s["domain"] != domain or not s["load"][0] <= load < s["load"][1]:
                    continue
                if Counter(signature) == Counter(participants):
                    matched.append((s, signature))
            require(len(matched) == 1, "uncovered_combo")
            spec, signature = matched[0]
            key = spec["id"]
            require(key not in self.disabled, self.disabled.get(key))
            require(all(p.version == self.version and p.basis == self.measured.get(k)
                        and dumps(p.key) == dumps(self.points[k]["key"]) for p, k in zip(profiles, ids)), "uncovered_combo")
            correction = _calibrate_combo(spec, [self.measured[k] for k in spec["points"]])
            slots = defaultdict(deque)
            for i, member in enumerate(signature):
                slots[member].append(i)
            indices = [slots[member].popleft() for member in participants]
            corrected = tuple(replace(p, rates=correction["demands"][i], weight=correction["weights"][i],
                                      cap=correction["caps"][i], combination=key)
                              for p, i in zip(profiles, indices))
            return Combination(corrected, tuple(correction["fractions"][i] for i in indices), key)
        except (ValueError, TypeError, ArithmeticError, KeyError) as error:
            return Combination(profiles, (), failure=Failure("PENDING", _reason(error), str(domain),
                               work=tuple(p.key for p in profiles), lower=tuple(p.lower for p in profiles)))


def _peaks(device, training):
    compute = {k[:-7]: ratio(v) * 1000 for k, v in device.items()
               if k.endswith("_tflops") and k != "dense_tflops"}
    compute.update({k: ratio(v) * 1000 for k, v in device.get("dense_tflops", {}).items()})
    occupancy = min(training["world_size"], device["gpus_per_node"])
    nic = ratio(device["nic_gbps"])
    if device.get("shared_node_nic"):
        check(training.get("expand_replicas") or training["world_size"] == training["pp"],
              "shared_node_nic requires explicit ranks (training.expand_replicas)")
    else:
        nic = min(nic, ratio(device["node_nic_gbps"])/occupancy)
    links = dict(nvlink=device["nvlink_GBps"], pcie=device["pcie_GBps"], nic=nic/8)
    host = {f"host.{k}": ratio(v) / occupancy for k, v in device.get("host_service", {}).items()}
    return compute, links, host


DMA = {"H2D": 1, "D2H": 1, "transfer": 2}
_SYNC_COSTS = ("record_ns", "wait_ns", "host_record_ns", "host_wait_ns")


def _catalog(hw, training):
    """Validate the row-block resource envelope before deriving rates or combining latencies."""
    fields(hw, "hardware", ("device", "topology"), ("service",))
    device, net = hw["device"], hw["topology"]
    limits = ("count", "physical_bytes", "sm", "sm_threads", "sm_registers", "sm_shared_bytes",
              "sm_ctas", "concurrent_kernels", "copy_tx", "copy_rx", "queue_depth", "host_queues")
    rates = ("bandwidth_hbm_B_ns", "compute_FP32_FLOP_ns")
    fields(device, "hardware.device", ("id", *limits, *rates, "efficiency", "streams", "priority",
                                       "host_issue_ns"), (*_SYNC_COSTS, "reserve_bytes"))
    validate(isinstance(device["id"], str) and device["id"].strip(), "identifier", "hardware.device.id")
    for key in limits:
        validate_count(device[key], "hardware.device."+key, 1)
    for key in (*_SYNC_COSTS, "host_issue_ns", "reserve_bytes"):
        validate_count(device.get(key, 0), "hardware.device."+key)
    for key in rates:
        positive(device[key], "hardware.device."+key)
    positive(device["efficiency"], "hardware.device.efficiency", maximum=1)
    priority = device["priority"]
    validate(isinstance(priority, (list,tuple)) and priority and all(type(p) is int for p in priority),
             "priority", "hardware.device.priority")
    if isinstance(device["streams"], Mapping):
        for kind, size in device["streams"].items():
            validate_count(size, f"hardware.device.streams.{kind}", 1)
    validate(device["streams"], "streams", "hardware.device.streams")
    ports = ("intra_device_port_B_ns", "inter_node_shared_port_B_ns")
    latencies = ("latency_intra_ns", "latency_inter_ns")
    supported = dict(intra_node="full_duplex_crossbar", inter_node="nonblocking",
                     protocol_header_bytes=0, path_weight=1)
    fields(net, "hardware.topology", ("devices_per_node", *ports, *latencies), (*supported, "rank"))
    validate_count(net["devices_per_node"], "hardware.topology.devices_per_node", 1)
    for key in ports:
        positive(net[key], "hardware.topology."+key)
    for key in latencies:
        validate_count(net[key], "hardware.topology."+key)
    for key, expected in supported.items():
        value = net.get(key, expected)
        validate(type(value) is type(expected) and value == expected, "topology", "hardware.topology."+key,
                 value, expected)
    if "rank" in net:
        rank = f'{training["world_size"]//training["pp"]}*pp + {training["cp"]}*dp + cp'
        validate(net["rank"] == rank, "topology", "hardware.topology.rank", net["rank"], rank)
    return device, net


def theoretical_environment(raw, training):
    """Expand a homogeneous resource declaration once per represented rank."""
    count_gpu = training["world_size"] if training.get("expand_replicas") else training["pp"]
    hosts, devices, resources = {}, [], {}
    caps = dict(priorities=[0], scope="launch", record_ns=0, wait_ns=0, switch_ns=0, capture=False,
                preemption=False, kernels=(), protocols=(), channels=1)
    limits = dict(threads=1024, warps=32, registers=65536, shared=65536)
    hw = raw["hardware"]
    if "device" in hw:
        device, net = _catalog(hw, training)
        check(count_gpu <= device["count"], "hardware.device.count")
        node_size = net["devices_per_node"]
        memory, bandwidth = device["physical_bytes"], device["bandwidth_hbm_B_ns"]
        peaks = {"FP32": device["compute_FP32_FLOP_ns"]}
        dma = dict(tx=device["copy_tx"], rx=device["copy_rx"])
        sms = device["sm"]
        sm_limits = dict(threads=device["sm_threads"], warps=device["sm_threads"]//32,
                         registers=device["sm_registers"], shared=device["sm_shared_bytes"], blocks=device["sm_ctas"])
        ports = dict.fromkeys(("send", "recv"), net["intra_device_port_B_ns"])
        host_rate = net["inter_node_shared_port_B_ns"]
        kinds = dict(compute=("compute", "control"), dma=("p2p", "control"))
        check(set(device["streams"]) <= kinds.keys(), "hardware.device.streams")
        caps.update(streams=device["streams"], stream_kinds=kinds,
                    concurrency=device["concurrent_kernels"], priorities=device["priority"],
                    queue_depth=device["queue_depth"], **{k:device.get(k,0) for k in _SYNC_COSTS})
    else:
        device = specification(hw)
        peaks, links, host = _peaks(device, training)
        peaks["BF16"] = peaks["bf16"]
        ports = {f"{link}.{direction}": rate for link, rate in links.items() for direction in ("tx", "rx")}
        ports.update(host)
        memory, bandwidth = int(ratio(device["memory_gb"]) * 10**9), device["hbm_GBps"]
        node_size, host_rate, sms = device["gpus_per_node"], device["pcie_GBps"], device["sm_count"]
        dma = device.get("dma", DMA.copy())
        sm_limits = dict(limits, blocks=32, threads=2048, warps=64)
        sm_limits.update(device.get("sm_limits", {}))
        limits.update(device.get("block_limits", {}))
        streams = {"generic": 2}
        if training.get("overlap_grad_reduce"):
            streams["gradient"] = 1
        caps.update(streams=device.get("streams", streams), concurrency=device["concurrency"],
                    queue_depth=device["queue_depth"])
    caps["types"] = tuple(peaks)
    for r in range(count_gpu):
        uid, node = f"g{r}", r // node_size
        cpu = f"cpu{node}"
        width = device.get("host_queues", 1)
        threads = (0,)
        info = caps
        if width > 1:
            assigned = tuple(range(r, count_gpu * width, count_gpu))
            threads = hosts.get(cpu, {}).get("threads", ()) + assigned
            info = dict(caps, host_queues=width, host_threads=assigned)
        hosts[cpu] = dict(id=cpu, host=node, numa=node, cores=len(threads), threads=threads,
                          memory=2**63-1, pinned=2**63-1, bandwidth=host_rate)
        devices.append(dict(id=uid, bus=r, host=node, numa=cpu, memory=memory, peaks=peaks,
                            hbm=dict(read=bandwidth, write=bandwidth, shared=True),
                            cache=dict(bytes=0, line=1, partitions=(), read=bandwidth, write=bandwidth, shared=False),
                            sm_count=sms, warp_width=32, register_scope="warp", register_unit=1, shared_unit=1,
                            sm_limits=sm_limits.copy(), block_limits=limits, dma=dma, capabilities=info))
        resources.update({f"{uid}.{name}": rate for name, rate in ports.items()})
        if "device" in hw:
            resources.update({f"{node}.{kind}node":host_rate for kind in ports})
        elif device.get("shared_node_nic"):
            for direction in ("send", "recv"):
                resources[f"n{node}.uplink.{direction}"] = ratio(device["node_nic_gbps"])/8
    meta = dict(source="synthetic", time="static", version="envelope.v2", units={"rate":"B/ns"})
    hardware = dict(devices=devices, hosts=tuple(hosts.values()), meta=meta, resources=resources, complete=True)
    samples = _observations(raw.get("microbenchmarks"), device)
    mode = raw.get("evidence", "mixed" if samples else "theory")
    performance = dict(version="primitive.v1", isolated=samples, mode=mode)
    return dict(hardware=hardware, catalogs=dict(rules=dict(version="regions.v1"), performance=performance))


def _implementation(hw, op, engine=None):
    """Implementation names override family defaults. DMA never occupies an SM."""
    catalog = hw.get("implementations", {})
    kind = op.get("collective", "compute")
    family = "compute" if not engine else "p2p" if kind in ("p2p", "Send") else "collective"
    rule = op.get("discrete", catalog.get(op["name"], catalog.get(kind, catalog.get(family, {}))))
    slots = hw["concurrency"] if op.get("slots") else 0
    mode = rule.get("transport", "dma" if family == "p2p" else "kernel")
    if mode == "dma" and engine:
        fields(rule, "DMA", (), ("transport", "engines"))
        selected = rule.get("engines", engine)
        if "discrete" not in op and (not isinstance(selected, str) or not hw.get("dma", DMA).get(selected)):
            raise Incompatible("missing_service", (op["name"], selected), pending=True)
        return dict(transport=mode, engines=selected, slots=slots)
    check(mode == "kernel", f"invalid transport {mode}")
    sms = rule.get("sm", 1 if engine else hw["sm_count"])
    grid = dict(transport=mode, sm=sms, blocks=sms, threads=128, registers=32, shared=4096,
                cooperative=True, exclusive_sm=False)
    fields(rule, "kernel", (), grid, flags=("exclusive_sm", "cooperative"))
    grid.update(rule)
    positive(sms, "sm", integer=True, maximum=hw["sm_count"])
    for name in ("blocks", "threads"):
        positive(grid[name], name, integer=True)
    for name in ("registers", "shared"):
        count(grid[name], name)
    return dict(grid, slots=slots or 1)


def _primitive_op(hw, rank, op):
    """Resolve catalog entries to the same operator and transfer declarations."""
    name, peer = op["name"], op["destination"]
    table, net = hw.get("service", {}), hw["topology"]
    spec = table.get(name, {})

    def field(key, source=spec, expected=None):
        value = source.get(key)
        if type(value) is not int or value < 0 or expected is not None and value != expected:
            raise Incompatible("missing_service", (name, key), value, expected, pending=True)
        return value

    if name == "control":
        fields(spec, name, optional=("sm","ns"))
        field("sm", expected=0)
        field("ns", expected=0)
        return None
    launch = field("launch_ns", table)
    if name == "dma":
        fields(spec, name, optional=("sm","bytes","hbm_reads","hbm_writes"))
        for key in ("sm", "hbm_reads", "hbm_writes"):
            field(key, expected=int(key != "sm"))
        sizes = spec.get("bytes", ())
        if op["bytes"] not in sizes or any(type(value) is not int or value <= 0 for value in sizes):
            raise Incompatible("missing_service", (name, "bytes"), op["bytes"], pending=True)
        width = net["devices_per_node"]
        delay = net["latency_intra_ns" if rank // width == peer // width else "latency_inter_ns"]
        return dict(op, launch_ns=launch + delay, collective="p2p", group_size=2, domain="device",
                    discrete=dict(transport="dma", engines={(rank, "tx"):1, (peer, "rx"):1}))
    cta = table.get("cta", {})
    fields(cta, "cta", optional=("threads","registers_per_thread","shared_bytes",
                                  "exclusive_sm","ctas_per_requested_sm"))
    fields(spec, name, optional=("sm","flops","hbm_bytes","dtype","precision","accumulate"))
    for source in (op, spec):
        for key in ("dtype", "precision", "accumulate"):
            if source.get(key, "FP32") != "FP32":
                raise Incompatible("missing_service", (name,key), source[key], "FP32", pending=True)
    sm, hbm = field("sm"), field("hbm_bytes")
    if not sm or not hbm or cta.get("exclusive_sm") is not True:
        raise Incompatible("missing_service", (name, "occupancy"), (sm, hbm, cta), pending=True)
    grid = dict(sm=sm, threads=field("threads", cta), registers=field("registers_per_thread", cta),
                shared=field("shared_bytes", cta), exclusive_sm=True, blocks=sm * field("ctas_per_requested_sm", cta, 1))
    return dict(op, launch_ns=launch, discrete=grid, flops=field("flops"), bytes=hbm, dtype="FP32")


def stages(device, operations, training, hardware, phase="body", *, participants=None):
    """Emit primitive work with directed physical resource names. No elapsed times."""
    catalog = "device" in hardware
    if catalog:
        dev, net = _catalog(hardware, training)
        hw = dict(gpu=dev["id"], sm_count=dev["sm"], gpus_per_node=net["devices_per_node"],
                  hbm_GBps=dev["bandwidth_hbm_B_ns"], compute_efficiency=dev["efficiency"],
                  memory_efficiency=dev["efficiency"], network_efficiency=dev["efficiency"])
        compute = {"fp32": ratio(dev["compute_FP32_FLOP_ns"])}
        links = dict(nvlink=net["intra_device_port_B_ns"], nic=net["inter_node_shared_port_B_ns"])
        operations = filter(None, (_primitive_op(hardware, device, op) for op in operations))
        width = 1
    else:
        hw = specification(hardware)
        compute, links, host = _peaks(hw, training)
        width = training["world_size"] // training["pp"]
    uid = f"g{device}"
    condition = hw.get("condition_id", "static")
    common = dict(device=uid, hardware=hw["gpu"], software=hw.get("software_id", "static"),
                  physical_device=hw.get("device_id", "static"), kernel_version="primitive.v1",
                  cache=condition, residency=condition, layout=condition, clock=condition, power=condition,
                  stream="isolated", stage=phase, distribution=training.get("framework", "uniform"))
    result = []
    for i, op in enumerate(operations):
        members = participants.get(i, ()) if participants else ()
        totals, peaks, effective = {}, {}, {}

        def add(rank, resource, amount, rate, efficiency):
            name = f"g{rank}.{resource}"
            if catalog and efficiency == "network":
                port = "send" if resource.endswith("tx") else "recv"
                node = rank // hw["gpus_per_node"]
                name = f"g{rank}.{port}"
                if resource.startswith("nic"):
                    add(rank, "nvlink." + resource[-2:], amount, links["nvlink"], efficiency)
                    name = f"{node}.{port}node"
            efficiency_ratio = ratio(hw[efficiency + "_efficiency"])
            totals[name] = amount
            peaks[name] = rate
            effective[name] = ratio(rate) * efficiency_ratio
            if hw.get("shared_node_nic") and resource.startswith("nic."):
                # The same bytes traverse the endpoint and shared link concurrently.
                # The two directions have independent, full-duplex budgets.
                direction = "send" if resource == "nic.tx" else "recv"
                uplink = f"n{rank // hw['gpus_per_node']}.uplink.{direction}"
                totals[uplink] = amount
                peaks[uplink] = ratio(hw["node_nic_gbps"])/8
                effective[uplink] = peaks[uplink] * efficiency_ratio

        key = dict(common, kernel=op["name"], primitive=op, precision=op.get("dtype", "bytes"))
        if op.get("host"):
            if not op["bytes"] and not op["flops"]:
                continue
            if catalog or not host:
                raise Incompatible("missing_service", op["name"], required="hardware.host_service", pending=True)
            rates = {f"{uid}.{name}": rate for name, rate in host.items()}
            totals = {f"{uid}.host.fp32_Gflops":op["flops"], f"{uid}.host.memory_GBps":op["bytes"]}
            key.update(kind="operator", topology="host", accumulate="fp32")
            result.append(dict(key=key, totals=totals, peaks=rates, effective=rates, discrete={}))
            continue
        if "collective" in op:
            expanded = training.get("expand_replicas")
            cp = op.get("cp_size", training.get("cp", 1))
            traffic_by_link = traffic(op, device, 1 if expanded else width, hw["gpus_per_node"], cp,
                                      members=members if expanded else ())
            endpoints = op.get("endpoint_bytes")
            if endpoints:
                local_tx, local_rx, remote_tx, remote_rx, copied = endpoints
                validate(op["collective"] == "all_to_all" and min(endpoints) >= 0,
                         "invalid variable-split exchange", op["name"])
                traffic_by_link = {link: (tx, rx) for link, tx, rx in (
                    ("nvlink", local_tx, local_rx), ("nic", remote_tx, remote_rx)) if tx or rx}
            if not traffic_by_link and not endpoints:
                continue
            key.update(kind="communication", links=tuple(traffic_by_link),
                       topology=(width, hw["gpus_per_node"], cp))
            if len(members)>1:
                key.update(participants=members)
            destination = op.get("destination", op.get("target_pp_rank", device))
            duplex = op["collective"] not in ("p2p", "Send") or (
                op["domain"] == "cp" and "destination" not in op and cp > 2)
            engine = op.get("direction", "").upper() if op["domain"] == "host" else "transfer"
            for link, load in traffic_by_link.items():
                tx, rx = load if endpoints else (load, load)
                if engine != "H2D" and tx:
                    add(device, link + ".tx", tx, links[link], "network")
                if (duplex or destination != device or engine == "H2D") and rx:
                    add(destination, link + ".rx", rx, links[link], "network")
            if endpoints:
                amount = local_tx + local_rx + remote_tx + remote_rx + 2*copied
            else:
                amount = sum(traffic_by_link.values())
                if destination != device:
                    add(destination, "hbm", amount, hw["hbm_GBps"], "memory")
                amount = op.get("hbm_bytes", amount * (2 if duplex else 1))
            discrete = _implementation(hw, op, engine)
        else:
            dtype, accumulator = op["dtype"].lower(), op.get("accumulate", "fp32").lower()
            pair = f"{dtype}+{accumulator}"
            resource = pair if pair in compute or accumulator != "fp32" else dtype
            validate(resource in compute, "dense_tflops", op["name"], pair)
            key.update(kind="operator", topology="local", accumulate=accumulator)
            discrete = _implementation(hw, op)
            rate = compute[resource] * discrete["sm"] / hw["sm_count"]
            add(device, resource.upper() if catalog else resource, op["flops"], rate, "compute")
            # Fused matrix kernels may also issue independent scalar work
            # (e.g. per-head activation, weighting and reductions).
            if vector := op.get("vector_flops"):
                validate(resource != "fp32", "vector_flops", op["name"])
                add(device, "fp32", vector, compute["fp32"] * discrete["sm"] / hw["sm_count"], "compute")
            amount = op["bytes"]
        key.update(implementation=discrete, sm_count=hw["sm_count"])
        add(device, "hbm", amount, hw["hbm_GBps"], "memory")
        result.append(dict(key=key, totals=totals, peaks=peaks, effective=effective, discrete=discrete,
                           launch_ns=op["launch_ns"] if catalog else 0))
    return tuple(result)
