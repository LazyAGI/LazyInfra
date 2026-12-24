"""Symbolic hardware from offline descriptions, in B, ns, B/ns and FLOP/ns."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from functools import reduce

from ..common.contracts import Failure, InputError, Record, count, digest, freeze, normalize, sort_key
from ..common.units import ratio


def _units(data, path="hardware"):
    if isinstance(data, Mapping):
        if data.keys() == {"unit", "value"}:
            field = path.rsplit(".", 1)[-1]
            if field in ("memory", "pinned", "bytes", "line", "shared", "shared_unit"):
                expected = "B"
            elif field == "latency" or field.endswith("_ns"):
                expected = "ns"
            else:
                expected = "B/ns"
            if data["unit"] != expected:
                raise InputError("unit", path, data["unit"], expected)
            return data["value"]
        return {k: _units(v, f"{path}.{k}") for k, v in data.items()}
    if isinstance(data, tuple):
        return tuple(_units(v, path) for v in data)
    return data


def _positive(x, path):
    if isinstance(x, bool) or not isinstance(x, (int, Fraction, float)) or x <= 0:
        raise InputError("range", path, x, ">0")
    return ratio(x)


def _aligned(n, unit):
    return (n + unit - 1) // unit * unit


@dataclass(frozen=True)
class Residency(Record):
    per_sm: int
    wave_capacity: int
    usage: Mapping
    full_waves: int
    tail: int
    failure: object = None

    @property
    def status(self):
        return self.failure.status if self.failure else "READY"

    def waves(self, timing, peak=None):
        """Compressed (blocks concurrently resident, repetitions) for one launch."""
        if self.failure:
            return self.failure
        total = self.full_waves * self.wave_capacity + self.tail
        if timing == "grid":
            if peak is None:
                return Failure("PENDING", "grid_peak", "residency", work=total)
            if not 0 < peak <= min(total, self.wave_capacity):
                return Failure("REJECTED", "grid_peak", "residency", work=total, actual=peak)
            return ((peak, 1),)
        if timing != "wave":
            return Failure("PENDING", "timing", "residency", work=total)
        return tuple(pair for pair in ((self.wave_capacity, self.full_waves), (self.tail, 1))
                     if pair[0] and pair[1])


def residency(device, kernel, grid):
    """A block consumes a register allocation per warp or one per block."""
    count(grid, "grid")
    width = device["warp_width"]
    threads = count(kernel["threads"], "threads")
    if not threads:
        raise InputError("threads", "kernel", threads, "positive")
    warps = (threads + width - 1) // width
    regs = count(kernel.get("registers", 0), "registers")
    if device["register_scope"] == "warp":
        registers = warps * _aligned(regs * width, device["register_unit"])
    else:
        registers = _aligned(regs * threads, device["register_unit"])
    shared = sum(count(kernel.get(k, 0), k) for k in ("static", "dynamic", "reserved"))
    usage = dict(threads=threads, warps=warps, registers=registers,
                 shared=_aligned(shared, device["shared_unit"]), blocks=1)
    per_sm = min(device["sm_limits"][k] // v for k, v in usage.items() if v)
    for limits in (device["block_limits"], kernel.get("limits", {})):
        if any(usage[k] > v for k, v in limits.items()):
            per_sm = 0
    capacity = per_sm * device["sm_count"]
    failure = None
    if not capacity:
        failure = Failure("REJECTED", "nonresident", str(device["id"]), work=grid, actual=usage)
    elif kernel.get("cooperative") and grid > capacity:
        failure = Failure("REJECTED", "cooperative", str(device["id"]), work=grid,
                          actual=grid, required=capacity)
    full, tail = divmod(grid, capacity) if capacity else (0, grid)
    return Residency(per_sm, capacity, usage, full, tail, failure)


@dataclass(frozen=True)
class Hop(Record):
    edges: tuple
    resources: Mapping
    latency: object
    buffer: int
    after: object = None


@dataclass(frozen=True)
class Route(Record):
    id: object
    mode: str
    score: object
    hops: tuple

    @property
    def totals(self):
        usage = Counter()
        for hop in self.hops:
            usage.update(hop.resources)
        return freeze(usage)


def stripe(size, quantum, ratios):
    """Integer rail weights. Complete cycles by ratio, leftovers in rail order."""
    count(size, "size")
    if not ratios or not count(quantum, "quantum") or not all(count(x) for x in ratios):
        raise InputError("striping", "routes", ratios)
    unit = reduce(gcd, ratios)
    weights = [w // unit for w in ratios]
    cycles, tail = divmod(size, quantum * sum(weights))
    parts = [cycles * w * quantum for w in weights]
    while tail:
        for i, weight in enumerate(weights):
            if parts[i] == (cycles + 1) * weight * quantum:
                continue
            extra = min(quantum, tail)
            parts[i] += extra
            tail -= extra
            if not tail:
                break
    return tuple(parts)


@dataclass(frozen=True)
class MachineSpec(Record):
    devices: Mapping
    hosts: Mapping
    nics: Mapping
    links: Mapping
    routes: Mapping
    capacities: Mapping
    meta: Mapping
    complete: bool
    gaps: tuple
    schema: str = "D03.v1"

    @property
    def status(self):
        return "PENDING" if self.gaps else "READY"

    @property
    def version(self):
        return digest(self)

    def occupancy(self, device, kernel, grid):
        return residency(self.devices[device], kernel, grid)

    def paths(self, src, dst, size, fixed=None):
        """Sorted legal paths or a located failure. No routing inference through unknown switches."""
        count(size, "size")
        if self.gaps:
            return self.gaps[0]
        options = []
        for route_id, spec in self.routes.items():
            if fixed is not None and route_id != fixed:
                continue
            edges = tuple(self.links[e] for e in spec["edges"])
            if (edges[0]["src"], edges[-1]["dst"]) != (src, dst):
                continue
            mode = spec.get("mode", "cut")
            groups = (edges,) if mode == "cut" else tuple((edge,) for edge in edges)
            hops = []
            for i, group in enumerate(groups):
                usage = Counter()
                for link in group:
                    for resource in link["resources"]:
                        usage[resource] += size
                latency = sum(e["latency"] for e in group)
                hops.append(Hop(tuple(e["id"] for e in group), usage, latency,
                                size if i + 1 < len(groups) else 0, i - 1 if i else None))
            bandwidth = min(self.capacities[r] for hop in hops for r in hop.resources)
            score = sum(hop.latency for hop in hops) + size / bandwidth
            options.append(Route(route_id, mode, score, hops))
        if options:
            return tuple(sorted(options, key=lambda x: (x.score, sort_key(x.id))))
        reason = "unreachable" if self.complete else "topology"
        return Failure("REJECTED" if self.complete else "PENDING", reason, f"{src}->{dst}",
                       work={"bytes": size}, actual=fixed)


_DEVICE_FIELDS = ("host bus numa memory sm_count warp_width block_limits sm_limits "
                  "register_unit register_scope shared_unit peaks dma cache hbm capabilities")
_REQUIRED = dict(devices=_DEVICE_FIELDS, hosts="host numa cores threads memory pinned bandwidth",
                 nics="host bus rail affinity inject receive oversubscription uplink routing",
                 links="src dst kind width bandwidth latency duplex port peer", routes="edges")


def _device_limits(d, path, gaps):
    mandatory = dict(block_limits="threads warps registers shared",
                     sm_limits="threads warps registers shared blocks",
                     cache="bytes partitions line read write shared", hbm="read write shared",
                     capabilities="types kernels protocols streams priorities scope record_ns wait_ns "
                                  "concurrency capture preemption switch_ns queue_depth channels")
    for key, fields in mandatory.items():
        for field in fields.split():
            if d[key].get(field) is None:
                gaps.append(Failure("PENDING", "missing", f"{path}.{key}.{field}"))
    for field in ("warp_width", "sm_count", "register_unit", "shared_unit", "memory"):
        if not count(d[field], field):
            raise InputError("range", f"{path}.{field}", d[field])
    if d["register_scope"] not in ("warp", "block"):
        raise InputError("scope", path, d["register_scope"])
    for name in ("sm_limits", "block_limits", "dma"):
        for field, value in d[name].items():
            count(value, f"{path}.{name}.{field}")
    for dtype, peak in d["peaks"].items():
        _positive(peak, f"{path}.peaks.{dtype}")


class HardwareModel:
    @staticmethod
    def build(source):
        if isinstance(source, MachineSpec):
            return source
        try:
            return HardwareModel._build(_units(normalize(source)))
        except InputError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise InputError("hardware", "hardware", str(error)) from error

    @staticmethod
    def _build(source):
        selected = source.get("select")
        snapshots = {k: source[k] for k in ("description", "probe") if k in source}
        if not snapshots:
            snapshots = {"description": source}
        if selected is not None:
            if selected not in snapshots:
                raise InputError("selection", "hardware", selected, tuple(snapshots))
            snapshots = {selected: snapshots[selected]}
        meta, capacities, gaps = {}, {}, []
        tables = {k: {} for k in _REQUIRED}
        complete = False
        for label, snapshot in snapshots.items():
            meta[label] = dict(snapshot.get("meta", {}))
            provenance = {}
            meta[label]["fields"] = provenance
            for k in ("time", "version", "source", "units"):
                if not meta[label].get(k):
                    gaps.append(Failure("PENDING", "missing", f"{label}.meta.{k}"))
            complete |= bool(snapshot.get("complete", False))
            for rid, rate in snapshot.get("resources", {}).items():
                provenance[f"resources.{rid}"] = ("rate",)
                rate = _positive(rate, rid)
                if rid in capacities and capacities[rid] != rate:
                    gaps.append(Failure("PENDING", "conflict", "resources." + rid,
                                        actual=capacities[rid], required=rate))
                capacities[rid] = rate
            for name, table in tables.items():
                for record in snapshot.get(name, ()):
                    uid = (f"{record['port']}>{record['peer']}" if name == "links" else record["id"])
                    entry = table.setdefault(uid, {})
                    origin = f"{name}.{uid}"
                    provenance[origin] = tuple(sorted(set(provenance.get(origin, ())) | record.keys()))
                    for k, value in record.items():
                        if k in entry and entry[k] != value:
                            gaps.append(Failure("PENDING", "conflict", f"{name}.{uid}.{k}",
                                                actual=entry[k], required=value))
                        else:
                            entry[k] = value
        devices, hosts, nics = tables["devices"], tables["hosts"], tables["nics"]
        links, routes = {}, tables["routes"]
        for name, fields in _REQUIRED.items():
            for uid, item in tables[name].items():
                for field in fields.split():
                    if item.get(field) is None:
                        gaps.append(Failure("PENDING", "missing", f"{name}.{uid}.{field}"))
        if not devices:
            gaps.append(Failure("PENDING", "missing", "devices"))
        if not gaps:
            buses = {}
            if devices.keys() & hosts.keys() or devices.keys() & nics.keys() or nics.keys() & hosts.keys():
                raise InputError("duplicate_endpoint", "hardware", required="globally unique endpoint ids")
            for uid, device in devices.items():
                _device_limits(device, f"devices.{uid}", gaps)
                if device["numa"] not in hosts or hosts[device["numa"]]["host"] != device["host"]:
                    gaps.append(Failure("PENDING", "numa", f"devices.{uid}.numa"))
            for uid, obj in list(devices.items()) + list(nics.items()):
                bus = obj["host"], obj["bus"]
                if bus in buses and buses[bus] != uid:
                    gaps.append(Failure("PENDING", "conflict", str(bus), actual=buses[bus], required=uid))
                buses[bus] = uid
        if gaps:
            return MachineSpec(devices, hosts, nics, links, routes, capacities, meta, complete, gaps)

        def add(key, rate):
            rate = _positive(rate, key)
            if key in capacities and capacities[key] != rate:
                gaps.append(Failure("PENDING", "conflict", key, actual=capacities[key], required=rate))
            capacities[key] = rate

        for uid, device in devices.items():
            for level in ("hbm", "cache"):
                obj = device[level]
                for direction in ("read", "write"):
                    add(f"{uid}.{level}.{direction}", obj[direction])
                if obj["shared"]:
                    add(f"{uid}.{level}", obj.get("capacity", max(obj["read"], obj["write"])))
            for dtype, peak in device["peaks"].items():
                add(f"{uid}.{dtype}", peak)
        for uid, obj in hosts.items():
            count(obj["memory"], "memory")
            count(obj["pinned"], "pinned")
            add(f"{uid}.bandwidth", obj["bandwidth"])
        for uid, obj in nics.items():
            for target in obj["affinity"]:
                if target not in devices or devices[target]["host"] != obj["host"]:
                    gaps.append(Failure("PENDING", "affinity", f"nics.{uid}", actual=target))
            add(f"{uid}.inject", obj["inject"])
            add(f"{uid}.receive", obj["receive"])

        def endpoint(uid, send):
            if uid in devices:
                side = "read" if send else "write"
                result = [f"{uid}.hbm.{side}"]
                if devices[uid]["hbm"]["shared"]:
                    result.append(f"{uid}.hbm")
                return result
            if uid in hosts:
                return [f"{uid}.bandwidth"]
            if uid in nics:
                return [f"{uid}.inject" if send else f"{uid}.receive"]
            return []  # Explicit switch resources are carried by the link.

        for record in tables["links"].values():
            duplex = record["duplex"]
            if duplex not in ("full", "half", "simplex"):
                raise InputError("duplex", "links", duplex)
            if record["latency"] < 0 or not count(record["width"], "width"):
                raise InputError("link", "links", record)
            for reverse in range(1 if duplex == "simplex" else 2):
                src, dst = record["src"], record["dst"]
                port, peer = record["port"], record["peer"]
                if reverse:
                    src, dst, port, peer = dst, src, peer, port
                edge = f"{port}>{peer}"
                limit = "link." + ("=".join(sorted([str(port), str(peer)])) if duplex == "half" else edge)
                add(limit, record["bandwidth"])
                usage = [limit, *endpoint(src, True), *record.get("resources", ()), *endpoint(dst, False)]
                for resource in usage:
                    if resource not in capacities:
                        gaps.append(Failure("PENDING", "capacity", edge, actual=resource))
                entry = dict(id=edge, src=src, dst=dst, kind=record["kind"], width=record["width"],
                             latency=record["latency"], limit=limit, resources=usage)
                if edge in links and links[edge] != entry:
                    gaps.append(Failure("PENDING", "conflict", edge, actual=links[edge], required=entry))
                links[edge] = entry
        if not routes:
            routes = {e: {"id": e, "edges": (e,)} for e in links}
        for uid, route in routes.items():
            path = route["edges"]
            if not path or route.get("mode", "cut") not in ("cut", "store"):
                raise InputError("route", f"routes.{uid}", route)
            if any(e not in links for e in path):
                gaps.append(Failure("PENDING", "edge", f"routes.{uid}", actual=path))
            elif any(links[a]["dst"] != links[b]["src"] for a, b in zip(path, path[1:])):
                raise InputError("disconnected", f"routes.{uid}", path)
        return MachineSpec(devices, hosts, nics, links, routes, capacities, meta, complete, gaps)
