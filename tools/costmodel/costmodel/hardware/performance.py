"""Immutable, versioned stage services and resource rates. No runtime clocks here."""
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from statistics import median

from ..common.contracts import Failure, Incompatible, InputError, Record, count, digest, freeze
from ..common.units import ratio
from .hardware import service_status
from .specification import hardware as specification, traffic, _observations
from .calibration import Basis, estimate, Disabled, derive, measurement, require, validate_key, verify, without_axis


def lower_bound(serial, peaks):
    """Mandatory work only. One mapping per serial part, parallel within a part."""
    total = Fraction(0)
    for part in serial:
        terms = []
        for name, quantity in part.items():
            count(quantity, name)
            if name in peaks and ratio(peaks[name]) > 0:
                terms.append(quantity / ratio(peaks[name]))
        total += max(terms, default=0)
    return total


def cache_state(lines, ordered, bins):
    """Pre-launch cache classification. 'ordered' is a snapshot of one visible partition."""
    if lines is None or ordered is None:
        return None
    visible = set(ordered)
    share = Fraction(sum(k in visible for k in lines), len(lines)) if lines else Fraction(0)
    labels = [label for lo, hi, label in bins if ratio(lo) <= share < ratio(hi)
              or share == ratio(hi) == 1 and ratio(lo) <= share]
    return labels[0] if len(labels) == 1 else None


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


@dataclass(frozen=True)
class ServiceProfile(Record):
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
    """Reconstruct the fixed-window progress with exact fractions."""
    n = len(demands)
    require(len(weights) == len(caps) == n, "participants")
    require(all(w > 0 for w in weights) and all(0 <= u <= 1 for u in caps), "limits")
    # If even the sum of the caps fits, this resource cannot constrain any
    # progressive-filling step. Independent consumers can then run at their caps.
    consumers = defaultdict(dict)
    for i, row in enumerate(demands):
        for key, amount in row.items():
            require(key in capacity, "capacity")
            if amount:
                consumers[key][i] = amount
    constrained = {}
    for key, row in consumers.items():
        limit = ratio(capacity[key])
        if sum(v * caps[i] for i, v in row.items()) > limit:
            constrained[key] = row, limit
    active = {i for row, _ in constrained.values() for i in row}
    x = [Fraction(0) if i in active else caps[i] for i in range(n)]
    while active:
        delta = min((caps[i]-x[i])/weights[i] for i in active)
        steps = {}
        for key, (row, limit) in constrained.items():
            slope = sum(v * weights[i] for i, v in row.items() if i in active)
            if slope:
                used = sum(v * x[i] for i, v in row.items())
                steps[key] = (limit-used)/slope
                delta = min(delta, steps[key])
        require(delta >= 0, "capacity")
        for i in active:
            x[i] += delta * weights[i]
        active = {i for i in active if x[i] < caps[i]}
        for key, step in steps.items():
            if step == delta:
                active.difference_update(constrained[key][0])
    return tuple(x)


@dataclass(frozen=True)
class Combination(Record):
    profiles: tuple
    fractions: tuple
    id: object = None
    failure: object = None

    status = property(service_status)


def _calibrate_combo(spec, bases):
    n = len(bases)
    require(spec.get("independent") and len(spec["checks"]) == n and n > 1, "checks")
    require(len({c["id"] for c in spec["checks"]}) == n, "checks")
    windows = spec["windows"]
    width = ratio(spec["window_ns"])
    require(width > 0 and windows and all(len(row) == n for row in windows), "windows")
    controls = spec.get("controls", {})
    ratios, totals, caps = [], [], []
    for i, base in enumerate(bases):
        require(base.totals is not None, "missing_resource")
        event = [row[i] for row in windows]
        require(all(0 < ratio(p) <= 1 and ratio(b) >= 0 for p, b in event), "zero_progress")
        ratios.append(median([ratio(p)*base.body/width for p, _ in event]))
        volume = dict(base.totals)
        # p is the observed completed fraction. bytes / p is the total at unit
        # work, including the cold-traffic case where the solo counter was zero.
        hbm = median([ratio(b)/ratio(p) for p, b in event])
        require(hbm >= 0, "demand")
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
        caps.append(cap)
    mean = sum(ratios) / n
    weights = [x/mean for x in ratios]
    demands = [{k: v/b.body for k, v in total.items()} for total, b in zip(totals, bases)]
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


def _index(rows):
    index = {}
    for row in rows:
        if row["id"] in index:
            raise InputError("duplicate", "performance", row["id"])
        index[row["id"]] = freeze(row)
    return freeze(index)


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


@dataclass(frozen=True)
class PerformanceModel(Record):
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
        if version is None:
            raise InputError("version", "performance")
        points, fits, interpolation, combinations = (
            _index(table.get(name, ())) for name in ("points", "fits", "interpolation", "combinations"))
        all_specs = (*points.values(), *fits.values(), *interpolation.values(), *combinations.values())
        _index(all_specs)
        measured, disabled, dependencies = {}, {}, {}
        for k, point in points.items():
            try:
                measured[k] = measurement(point, version)
            except (ValueError, TypeError, KeyError, ArithmeticError) as error:
                disabled[k] = _reason(error)
        for spec in all_specs:
            deps = tuple(spec.get("points", ())) + tuple(c["id"] for c in spec.get("checks", ()))
            k = spec["id"]
            dependencies[k] = deps
            if spec.get("revoked") or k in table.get("revoked", ()):
                disabled[k] = "revoked"
            elif spec.get("version") != version:
                disabled[k] = "version"
            elif any(d in table.get("revoked", ()) for d in deps):
                disabled[k] = "revoked"
            elif any(d in disabled for d in deps):
                disabled[k] = next(disabled[d] for d in deps if d in disabled)
            elif any(d not in points for d in spec.get("points", ())):
                disabled[k] = "dependency"
        for k in disabled:
            measured.pop(k, None)
        mode = table.get("mode", "strict")
        if mode not in ("theory", "mixed", "strict"):
            raise InputError("evidence", "performance", mode)
        return cls(version, table.get("source", "synthetic"), points, fits, interpolation,
                   combinations, measured, disabled, dependencies, mode, table.get("isolated"))

    fingerprint = property(digest)

    def _candidates(self, key, disabled):
        exact = [k for k, p in self.points.items() if p.get("key") == key and k in self.measured]
        if len(exact) == 1:
            yield self.measured[exact[0]]
        elif exact:
            disabled.update({k: "point_conflict" for k in exact})
        fits = []
        if key.get("kind") == "transfer":
            for k, spec in self.fits.items():
                if k in disabled or without_axis(spec["key"], "size") != without_axis(key, "size"):
                    continue
                lo, hi = spec["interval"]
                if lo <= key["size"] < hi:
                    fits.append(spec)
                else:
                    disabled[k] = "range"
        interps = [spec for k, spec in self.interpolation.items()
                   if k not in disabled and spec["key"] == key]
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
        for field in ("cache", "residency", "wave"):
            if field in state:
                key[field] = state[field]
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
        location = stage.get("location", digest(key))

        def pending(reason):
            failure = Failure("PENDING", reason, location, work=work, lower=lower, causes=tuple(disabled.items()))
            return ServiceProfile(key, self.version, self.source, lower, discrete, workspace,
                                  failure=failure, disabled=disabled)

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
                        for resource in stage.get("required_resources", ()):
                            require(resource in totals, "missing_resource")
                        if key["kind"] == "transfer":
                            transfer_resources(key, discrete, totals, stage.get("wire", "wire"))
                        rates = {r: amount/basis.body for r, amount in totals.items()}
                        require(all(r not in peaks or v <= ratio(peaks[r]) for r, v in rates.items()), "capacity")
                    return ServiceProfile(key, self.version, self.source, lower, discrete, basis.workspace,
                                          basis, rates, disabled=disabled)
                except Disabled as error:
                    disabled[basis.id] = str(error)
        except (ValueError, TypeError, ArithmeticError, KeyError) as error:
            return pending(_reason(error))
        return pending("uncovered")

    def _primitive(self, stage):
        key, totals, peaks = stage["key"], stage["totals"], stage["peaks"]
        def duration(rates):
            if any(v < 0 or k not in rates or ratio(rates[k]) <= 0 for k, v in totals.items()):
                raise InputError("invalid_work", "primitive", totals, rates)
            return max((v / ratio(rates[k]) for k, v in totals.items()), default=0)

        lower = duration(peaks)
        identifier = digest(key)
        sample = (self.isolated or {}).get(identifier) if self.mode != "theory" else None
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
            body = duration(stage.get("effective", {}))
        source = "isolated" if sample else "theory"
        latency = 0 if sample else getattr(stage.get("hop"), "latency", 0)
        basis = Basis(identifier, source, (0, 0, latency), body, totals, 0, (), {})
        rates = {k: v/body for k, v in totals.items() if v}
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
                if s["domain"] != domain or not s["load"][0] <= load < s["load"][1]:
                    continue
                signature = tuple(zip(s["points"], s["priorities"], s["channels"]))
                if len(signature) == len(s["points"]) and Counter(signature) == Counter(participants):
                    matched.append((s, signature))
            require(len(matched) == 1, "uncovered_combo")
            spec, signature = matched[0]
            key = spec["id"]
            require(key not in self.disabled, self.disabled.get(key))
            require(all(p.version == self.version and p.basis == self.measured.get(k)
                        and p.key == self.points[k]["key"] for p, k in zip(profiles, ids)), "uncovered_combo")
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
    links = dict(nvlink=device["nvlink_GBps"], pcie=device["pcie_GBps"],
                 nic=min(device["nic_gbps"], ratio(device["node_nic_gbps"])/occupancy)/8)
    return compute, links


def _host_rates(device, training, uid):
    # Homogeneous nodes reserve equal shares for the participating ranks.
    sharing = min(training["world_size"], device["gpus_per_node"])
    return {f"{uid}.host.{k}": ratio(v)/sharing for k,v in device.get("host_service", {}).items()}


def theoretical_environment(raw, training):
    """A symmetric group has one representative per stage unless fully expanded."""
    device = specification(raw["hardware"])
    compute, links = _peaks(device, training)
    count_gpu = training["world_size"] if training.get("expand_replicas") else training["pp"]
    hosts, devices, resources = {}, [], {}
    bandwidth = device["hbm_GBps"]
    # Synthetic envelopes model exclusive compute plus asynchronous DMA. Detailed
    # CTA declarations, when available, use the device's actual occupancy table.
    limits = dict(threads=1024, warps=32, registers=65536, shared=65536)
    for r in range(count_gpu):
        uid = f"g{r}"
        node = r // device["gpus_per_node"]
        cpu = f"cpu{node}"
        hosts[cpu] = dict(id=cpu, host=node, numa=node, cores=1, threads=(0,),
                          memory=2**63-1, pinned=2**63-1, bandwidth=device["pcie_GBps"])
        devices.append(dict(id=uid, bus=r, host=node, numa=cpu,
                            memory=int(device["memory_gb"] * 10**9),
                            peaks=dict(compute, BF16=compute["bf16"]),
                            hbm=dict(read=bandwidth, write=bandwidth, shared=True),
                            cache=dict(bytes=0, line=1, partitions=(), read=bandwidth,
                                       write=bandwidth, shared=False),
                            sm_count=1, warp_width=32, register_scope="warp", register_unit=1,
                            shared_unit=1, sm_limits=dict(limits, blocks=1), block_limits=limits,
                            dma={"H2D": 1, "D2H": 1, "transfer": 2},
                            capabilities=dict(streams={"generic": 2}, priorities=[0], scope="launch",
                                              record_ns=0, wait_ns=0, switch_ns=0, capture=False,
                                              preemption=False, concurrency=1, queue_depth=2,
                                              types=tuple(compute), kernels=(), protocols=(), channels=1)))
        for link, rate in links.items():
            for direction in ("tx", "rx"):
                resources[f"{uid}.{link}.{direction}"] = rate
        resources.update(_host_rates(device, training, uid))
    meta = dict(source="synthetic", time="static", version="envelope.v1", units={"rate":"B/ns"})
    hardware = dict(devices=devices, hosts=tuple(hosts.values()), meta=meta,
                    resources=resources, complete=True)
    samples = _observations(raw.get("microbenchmarks"), device)
    mode = raw.get("evidence", "mixed" if samples else "theory")
    performance = dict(version="primitive.v1", isolated=samples, mode=mode)
    return dict(hardware=hardware, catalogs=dict(rules=dict(version="regions.v1"), performance=performance))


def stages(device, operations, training, hardware, phase="body"):
    """Emit primitive work with directed physical resource names. No elapsed times."""
    hw = specification(hardware)
    compute, links = _peaks(hw, training)
    width = training["world_size"] // training["pp"]
    uid = f"g{device}"
    condition = hw.get("condition_id", "static")
    common = dict(device=uid, hardware=hw["gpu"], software=hw.get("software_id", "static"),
                  physical_device=hw.get("device_id", "static"), kernel_version="primitive.v1",
                  cache=condition, residency=condition, layout=condition, clock=condition, power=condition,
                  stream="isolated", stage=phase, distribution=training.get("framework", "uniform"))
    result = []
    for op in operations:
        totals, peaks, effective = {}, {}, {}

        def add(rank, resource, amount, rate, efficiency):
            name = f"g{rank}.{resource}"
            totals[name] = amount
            peaks[name] = rate
            effective[name] = ratio(rate) * ratio(hw[efficiency + "_efficiency"])

        key = dict(common, kernel=op["name"], primitive=op, precision=op.get("dtype", "bytes"))
        if op.get("host"):
            if not op["bytes"] and not op["flops"]:
                continue
            rates = _host_rates(hw, training, uid)
            if not rates:
                raise Incompatible("missing_service", op["name"], required="hardware.host_service", pending=True)
            totals = {f"{uid}.host.fp32_Gflops":op["flops"], f"{uid}.host.memory_GBps":op["bytes"]}
            key.update(kind="operator", topology="host", accumulate="fp32")
            result.append(dict(key=key, totals=totals, peaks=rates, effective=rates, discrete={}))
            continue
        if "collective" in op:
            expanded = training.get("expand_replicas")
            cp = op.get("cp_size", training.get("cp", 1))
            traffic_by_link = traffic(op, device, 1 if expanded else width, hw["gpus_per_node"], cp)
            if not traffic_by_link:
                continue
            key.update(kind="communication", links=tuple(traffic_by_link),
                       topology=(width, hw["gpus_per_node"], cp))
            destination = op.get("destination", device)
            duplex = op["collective"] not in ("p2p", "Send") or (op["domain"] == "cp" and cp > 2)
            engine = op.get("direction", "").upper() if op["domain"] == "host" else "transfer"
            for link, amount in traffic_by_link.items():
                if engine != "H2D":
                    add(device, link + ".tx", amount, links[link], "network")
                if duplex or destination != device or engine == "H2D":
                    add(destination, link + ".rx", amount, links[link], "network")
            amount = sum(traffic_by_link.values())
            if destination != device:
                add(destination, "hbm", amount, hw["hbm_GBps"], "memory")
            amount *= 2 if duplex else 1
            discrete = dict(transport="dma", engines=engine)
        else:
            dtype, accumulator = op["dtype"].lower(), op.get("accumulate", "fp32").lower()
            pair = f"{dtype}+{accumulator}"
            resource = pair if pair in compute or accumulator != "fp32" else dtype
            if resource not in compute:
                raise InputError("dense_tflops", op["name"], pair)
            key.update(kind="operator", topology="local", accumulate=accumulator)
            add(device, resource, op["flops"], compute[resource], "compute")
            amount = op["bytes"]
            discrete = dict(slots=1)
        add(device, "hbm", amount, hw["hbm_GBps"], "memory")
        result.append(dict(key=key, totals=totals, peaks=peaks, effective=effective, discrete=discrete))
    return tuple(result)
