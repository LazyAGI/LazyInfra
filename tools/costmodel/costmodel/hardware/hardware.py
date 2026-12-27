"""Symbolic hardware from offline descriptions, in B, ns, B/ns and FLOP/ns."""
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
from functools import cached_property
from math import gcd

from ..common.contracts import Failure, InputError, FrozenRecord, count, digest, freeze, normalize, readiness, sort_key, validate
from ..common.encoding import align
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
            validate(data["unit"] == expected, "unit", path, data["unit"], expected)
            return data["value"]
        return {k: _units(v, f"{path}.{k}") for k, v in data.items()}
    if isinstance(data, tuple):
        return tuple(_units(v, path) for v in data)
    return data


def _positive(x, path):
    validate(type(x) in (int, Fraction, float) and x > 0, "range", path, x, ">0")
    return ratio(x)


def service_status(result):
    return result.failure.status if result.failure else "READY"


class Residency(FrozenRecord):
    per_sm: int
    wave_capacity: int
    usage: Mapping
    full_waves: int
    tail: int
    failure: object = None

    status = property(service_status)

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
    validate(threads, "threads", "kernel", threads, "positive")
    warps = (threads + width - 1) // width
    regs = count(kernel.get("registers", 0), "registers")
    units, lanes = (warps, width) if device["register_scope"] == "warp" else (1, threads)
    registers = units * align(regs * lanes, device["register_unit"])
    shared = sum(count(kernel.get(k, 0), k) for k in ("static", "dynamic", "reserved"))
    usage = dict(threads=threads, warps=warps, registers=registers,
                 shared=align(shared, device["shared_unit"]), blocks=1)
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


class Hop(FrozenRecord):
    edges: tuple
    resources: Mapping
    latency: object
    buffer: int
    after: object = None


class Route(FrozenRecord):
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


def round_robin(quotas):
    """Visit each eligible physical lane once per round in stable index order."""
    for turn in range(max(quotas, default=0)):
        yield from (i for i, limit in enumerate(quotas) if turn < limit)


def stripe(size, quantum, ratios):
    """Integer rail weights. Complete cycles by ratio, leftovers in rail order."""
    count(size, "size")
    if not ratios or not count(quantum, "quantum") or not all(count(x) for x in ratios):
        raise InputError("striping", "routes", ratios)
    unit = gcd(*ratios)
    weights = [w // unit for w in ratios]
    cycles, tail = divmod(size, quantum * sum(weights))
    parts = [cycles * w * quantum for w in weights]
    for i in round_robin(weights):
        if not tail:
            break
        amount = min(quantum, tail)
        parts[i] += amount
        tail -= amount
    return tuple(parts)


class MachineSpec(FrozenRecord):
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

    status = property(readiness)
    version = property(digest)

    @cached_property
    def thread_ids(self):
        """Map NUMA-local names to distinct, stable scheduler queue IDs."""
        used = set()
        names = {}
        next_id = 1 + max((t for host in self.hosts.values() for t in host["threads"]), default=-1)
        for uid, host in self.hosts.items():
            for local in host["threads"]:
                global_id = local
                if local in used:
                    global_id = next_id
                    next_id += 1
                used.add(global_id)
                names[uid, local] = global_id
        return freeze(names)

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
                counts = Counter(r for link in group for r in link["resources"])
                usage = {r: n*size for r, n in counts.items()}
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


def _missing(data, fields, path):
    return (Failure("PENDING", "missing", f"{path}.{k}") for k in fields.split() if data.get(k) is None)


def _device_limits(d, path, gaps):
    mandatory = dict(block_limits="threads warps registers shared",
                     sm_limits="threads warps registers shared blocks",
                     cache="bytes partitions line read write shared", hbm="read write shared",
                     capabilities="types kernels protocols streams priorities scope record_ns wait_ns "
                                  "concurrency capture preemption switch_ns queue_depth channels")
    for key, fields in mandatory.items():
        gaps.extend(_missing(d[key], fields, f"{path}.{key}"))
    for name in ("warp_width", "sm_count", "register_unit", "shared_unit", "memory"):
        validate(count(d[name], name), "range", f"{path}.{name}", d[name])
    validate(d["register_scope"] in ("warp", "block"), "scope", path, d["register_scope"])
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
        snapshots = {k: source[k] for k in ("description", "probe") if k in source} or {"description": source}
        if selected is not None:
            validate(selected in snapshots, "selection", "hardware", selected, tuple(snapshots))
            snapshots = {selected: snapshots[selected]}
        meta, capacities, gaps = {}, {}, []

        def merge(table, key, value, path, *, preserve=False):
            if key in table and table[key] != value:
                gaps.append(Failure("PENDING", "conflict", path, actual=table[key], required=value))
                if preserve:
                    return
            table[key] = value

        def add(key, rate, prefix=""):
            merge(capacities, key, _positive(rate, key), f"{prefix}{key}")

        tables = {k: {} for k in _REQUIRED}
        complete = False
        for label, snapshot in snapshots.items():
            provenance = {}
            meta[label] = dict(snapshot.get("meta", {}), fields=provenance)
            for k in ("time", "version", "source", "units"):
                if not meta[label].get(k):
                    gaps.append(Failure("PENDING", "missing", f"{label}.meta.{k}"))
            complete |= bool(snapshot.get("complete", False))
            for rid, rate in snapshot.get("resources", {}).items():
                provenance[f"resources.{rid}"] = ("rate",)
                add(rid, rate, "resources.")
            for name, table in tables.items():
                for record in snapshot.get(name, ()):
                    uid = (f"{record['port']}>{record['peer']}" if name == "links" else record["id"])
                    entry = table.setdefault(uid, {})
                    origin = f"{name}.{uid}"
                    provenance[origin] = tuple(sorted(set(provenance.get(origin, ())) | record.keys()))
                    for k,value in record.items():
                        merge(entry, k, value, f"{origin}.{k}", preserve=True)
        devices, hosts, nics = tables["devices"], tables["hosts"], tables["nics"]
        links, routes = {}, tables["routes"]
        for name, fields in _REQUIRED.items():
            for uid, item in tables[name].items():
                gaps.extend(_missing(item, fields, f"{name}.{uid}"))
        if not devices:
            gaps.append(Failure("PENDING", "missing", "devices"))
        if not gaps:
            buses = {}
            if devices.keys() & hosts.keys() or devices.keys() & nics.keys() or nics.keys() & hosts.keys():
                raise InputError("duplicate_endpoint", "hardware", required="globally unique endpoint ids")
            for uid, host in hosts.items():
                threads = host["threads"]
                validate(isinstance(threads, tuple) and threads and all(type(t) is int and t >= 0 for t in threads)
                         and len(set(threads)) == len(threads), "host_queues", uid, threads)
            for uid, device in devices.items():
                _device_limits(device, f"devices.{uid}", gaps)
                if device["numa"] not in hosts or hosts[device["numa"]]["host"] != device["host"]:
                    gaps.append(Failure("PENDING", "numa", f"devices.{uid}.numa"))
                else:
                    caps = device["capabilities"]
                    host = hosts[device["numa"]]
                    width = count(caps.get("host_queues", 1), "host_queues")
                    validate(width, "range", f"devices.{uid}.host_queues", width)
                    threads = host["threads"]
                    selected = caps.get("host_threads", threads[:width])
                    valid = (isinstance(selected, tuple) and len(selected) == width <= count(host["cores"], "cores")
                             and all(type(t) is int for t in selected) and len(set(selected)) == width
                             and set(selected) <= set(threads))
                    validate(valid, "host_queues", uid, selected, threads)
            for uid, obj in {**devices, **nics}.items():
                bus = obj["host"], obj["bus"]
                merge(buses, bus, uid, str(bus))
        if gaps:
            return MachineSpec(devices, hosts, nics, links, routes, capacities, meta, complete, gaps)

        # Explicit switch resources are carried by the link.
        transmit, receive = {}, {}
        for uid, device in devices.items():
            shared = (f"{uid}.hbm",) if device["hbm"]["shared"] else ()
            transmit[uid], receive[uid] = (f"{uid}.hbm.read", *shared), (f"{uid}.hbm.write", *shared)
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
            transmit[uid] = receive[uid] = (f"{uid}.bandwidth",)
        for uid, obj in nics.items():
            for target in obj["affinity"]:
                if target not in devices or devices[target]["host"] != obj["host"]:
                    gaps.append(Failure("PENDING", "affinity", f"nics.{uid}", actual=target))
            add(f"{uid}.inject", obj["inject"])
            add(f"{uid}.receive", obj["receive"])
            transmit[uid], receive[uid] = (f"{uid}.inject",), (f"{uid}.receive",)

        for record in tables["links"].values():
            duplex = record["duplex"]
            validate(duplex in ("full", "half", "simplex"), "duplex", "links", duplex)
            validate(record["latency"] >= 0 and count(record["width"], "width"), "link", "links", record)
            source, target = (record["src"],record["port"]), (record["dst"],record["peer"])
            directions = [(source,target)] if duplex=="simplex" else [(source,target),(target,source)]
            for (src,port),(dst,peer) in directions:
                edge = f"{port}>{peer}"
                limit = "link." + ("=".join(sorted([str(port), str(peer)])) if duplex == "half" else edge)
                add(limit, record["bandwidth"])
                usage = [limit, *transmit.get(src,()), *record.get("resources", ()), *receive.get(dst,())]
                for resource in usage:
                    if resource not in capacities:
                        gaps.append(Failure("PENDING", "capacity", edge, actual=resource))
                entry = dict(id=edge, src=src, dst=dst, kind=record["kind"], width=record["width"],
                             latency=record["latency"], limit=limit, resources=usage)
                merge(links, edge, entry, edge)
        if not routes:
            routes = {e: {"id": e, "edges": (e,)} for e in links}
        for uid, route in routes.items():
            path = route["edges"]
            validate(path and route.get("mode", "cut") in ("cut", "store"), "route", f"routes.{uid}", route)
            if any(e not in links for e in path):
                gaps.append(Failure("PENDING", "edge", f"routes.{uid}", actual=path))
            elif any(links[a]["dst"] != links[b]["src"] for a, b in zip(path, path[1:])):
                raise InputError("disconnected", f"routes.{uid}", path)
        return MachineSpec(devices, hosts, nics, links, routes, capacities, meta, complete, gaps)
