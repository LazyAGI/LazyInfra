"""Build paired stage graphs. Fit every residual once on the baseline clock."""

from collections import defaultdict

from .calibration import ratio
from .stage_engine import full_times, graph
from .stage_services import MS, bind

_FIXED = object()


def fields(record, required, optional=""):
    if not isinstance(record, dict):
        raise ValueError(f"expected an object with {required}")
    missing = set(required.split()) - record.keys()
    extra = record.keys() - set((required + " " + optional).split())
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    if extra:
        raise ValueError(f"unsupported fields: {sorted(extra)}")


def sequence(items, name):
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError(f"{name}: expected a nonempty sequence")
    return items


def ns(milliseconds):
    value = ratio(milliseconds)
    if value < 0:
        raise ValueError("negative time")
    return round(value * MS)


def _groups(size, spec, changed):
    fields(spec, "width", "after_width layout")
    width = spec["width"]
    if changed:
        width = spec.get("after_width", width)
    if type(width) is not int or width <= 0 or size % width:
        raise ValueError("group width must divide the rank count")
    layout = spec.get("layout", "contiguous")
    if layout == "contiguous":
        return [range(i, i + width) for i in range(0, size, width)]
    if layout == "strided":
        stride = size // width
        return [range(i, size, stride) for i in range(stride)]
    raise ValueError("unknown group layout")


class _Block:
    """One phase or microbatch. Lane 0 issues work, 1 overlaps, 2 runs owner teams."""

    def __init__(self, name, changed, size=None):
        self.name = name
        self.changed = changed
        self.size = size
        self.tasks = []

    def add(self, label, rank, parents=(), lane=0, duration=0, term=_FIXED):
        key = f"{self.name}.{label}"
        if type(rank) is not int or rank < 0 or (self.size is not None and rank >= self.size):
            raise ValueError(f"{key}: invalid rank {rank}")
        task = dict(id=key, rank=rank, lane=lane, parents=list(parents))
        if term is _FIXED:
            if duration < 0:
                raise ValueError(f"{key}: service or waiting exceeds the baseline window")
            task["duration_ms"] = duration / MS
        else:
            fields(term, "service work", "after_service after_work")
            service, work = term["service"], term["work"]
            if self.changed:
                service = term.get("after_service", service)
                work = term.get("after_work", work)
            task.update(service=service, work=work)
        self.tasks.append(task)
        return key

    def sync(self, tails, groups, label):
        if self.size is None:
            raise ValueError("barrier requires a rank phase")
        # Independent domains read the same readiness cut. Their waits overlap.
        gates = defaultdict(list)
        for axis, spec in enumerate(groups):
            for peers in _groups(len(tails), spec, self.changed):
                owner = peers[0]
                gate = self.add(f"{label}.{axis}.{owner}", owner,
                                [tails[r] for r in peers], lane=4 + axis)
                for r in peers:
                    gates[r].append(gate)
        return {r: self.add(f"{label}.release.{r}", r, gates[r]) for r in tails}

    def parallel(self, tails, spec, label):
        fields(spec, "parallel", "after_parallel")
        branches = spec["parallel"]
        if self.changed:
            branches = spec.get("after_parallel", branches)
        owner = next(iter(tails))
        ready = self.add(label + ".ready", owner, tails.values())
        ends = []
        for i, branch in enumerate(sequence(branches, "parallel")):
            fields(branch, "ranks terms", "broadcast")
            ranks = sequence(branch["ranks"], "ranks")
            if len(set(ranks)) != len(ranks):
                raise ValueError("duplicate rank within team")
            prefix = f"{label}.team{i}"
            start = ready
            if "broadcast" in branch:
                start = self.add(prefix + ".broadcast", ranks[0], [ready], 2,
                                 term=branch["broadcast"])
            for rank in ranks:
                parent = start
                for j, service in enumerate(sequence(branch["terms"], "team terms")):
                    parent = self.add(f"{prefix}.{rank}.{j}", rank, [parent], 2, term=service)
                ends.append(parent)
        done = self.add(label + ".done", owner, ends)
        return {r: self.add(f"{label}.return.{r}", r, [done]) for r in tails}

    def terms(self, tails, terms):
        if not isinstance(terms, (list, tuple)):
            raise ValueError("expected a sequence of terms")
        for index, term in enumerate(terms):
            label = f"op{index}"
            if "parallel" in term:
                tails = self.parallel(tails, term, label)
            elif "barrier" in term:
                fields(term, "barrier")
                tails = self.sync(tails, [term["barrier"]], label)
            else:
                service = dict(term)
                cover = ns(service.pop("cover_ms", 0))
                for rank, parent in tails.items():
                    key = f"{label}.{rank}"
                    end = self.add(key, rank, [parent], term=service)
                    if cover:
                        other = self.add(key + ".cover", rank, [parent], 1, cover)
                        end = self.add(key + ".join", rank, [end, other])
                    tails[rank] = end
        return tails


def _ends(tasks, platform, model):
    durations, requests, _, _ = bind(tasks, platform, model)
    nodes, terminals = graph(tasks, durations, requests)
    return full_times(nodes, terminals)[1]


def phases(items, platform, model):
    """Split uncovered baseline work in half. Subtract peer waits from the tail."""
    size = len(sequence(items[0]["rank_ms"], "rank_ms"))
    elapsed = [0] * size
    before, after = [], []
    anchors = {}
    for i, phase in enumerate(items):
        fields(phase, "name rank_ms", "groups terms")
        if not isinstance(phase["name"], str) or not phase["name"]:
            raise ValueError("expected a phase name")
        if not isinstance(phase.get("groups", []), (list, tuple)):
            raise ValueError("expected a sequence of groups")
        measured = [ns(x) for x in sequence(phase["rank_ms"], "rank_ms")]
        if len(measured) != size:
            raise ValueError("inconsistent rank count")

        def block(changed):
            part = _Block(f"{i}.{phase['name']}", changed, size)
            heads = {r: part.add(f"ready.{r}", r) for r in range(size)}
            if phase.get("groups"):
                heads = part.sync(heads, phase["groups"], "group")
            return part, part.terms(heads, phase.get("terms", []))

        base, tails = block(False)
        candidate, _ = block(True)
        # Solve once with simultaneous arrivals, then with actual baseline skew.
        costs = _ends(base.tasks, platform, model)
        for r in range(size):
            head = (measured[r] - costs[tails[r]]) // 2
            if head < 0:
                raise ValueError(f"{base.name}: service exceeds rank {r} baseline")
            base.tasks[r]["duration_ms"] = (elapsed[r] + head) / MS
            candidate.tasks[r]["duration_ms"] = head / MS
        settled = _ends(base.tasks, platform, model)
        for r in range(size):
            base.tasks[r]["duration_ms"] = candidate.tasks[r]["duration_ms"]
            elapsed[r] += measured[r]
            tail = elapsed[r] - settled[tails[r]]
            key = base.add(f"tail.{r}", r, duration=tail)
            candidate.add(f"tail.{r}", r, duration=tail)
            anchors[key] = elapsed[r]
        before.extend(base.tasks)
        after.extend(candidate.tasks)
    return before, after, anchors


def pipeline(items, platform, model):
    """Replay ordered microbatches with explicit sender lanes and receiver waits."""
    origin = min(ns(item["start_ms"]) for item in items)
    local_end = defaultdict(int)
    link_end = defaultdict(int)
    completed = {}
    before, after = [], []
    anchors = {}
    for i, item in enumerate(items):
        fields(item, "id rank start_ms end_ms", "parent transfer transfer_lane terms")
        if "transfer_lane" in item and "transfer" not in item:
            raise ValueError("transfer_lane requires a transfer")
        name, rank = item["id"], item["rank"]
        if not isinstance(name, str) or not name or name in completed:
            raise ValueError("expected a unique pipeline id")
        start, end = ns(item["start_ms"]) - origin, ns(item["end_ms"]) - origin
        base = _Block(f"{i}.{name}", False)
        candidate = _Block(base.name, True)
        parents = []
        earliest = local_end[rank]
        if "parent" in item:
            if item["parent"] not in completed:
                raise ValueError(f"{name}: parent must precede receiver")
            sender, dep, arrival = completed[item["parent"]]
            if sender != rank:
                if "transfer" not in item:
                    raise ValueError("a remote parent requires a transfer")
                lane = item.get("transfer_lane", 3)
                if type(lane) is not int or lane < 3:
                    raise ValueError("transfer_lane must be an integer >= 3")
                for part in (base, candidate):
                    gate = part.add("send", sender, [dep], lane, term=item["transfer"])
                duration = bind(base.tasks, platform, model)[0][gate]
                arrival = max(arrival, link_end[sender, lane]) + duration
                link_end[sender, lane] = arrival
                dep = gate
            elif "transfer" in item:
                raise ValueError("transfer requires a remote parent")
            parents.append(dep)
            earliest = max(earliest, arrival)
        elif "transfer" in item:
            raise ValueError("transfer requires a parent")

        # Fit only the uncovered body. The issue delay begins after both the
        # previous local operation and the incoming transfer have completed.
        for part in (base, candidate):
            offset = len(part.tasks)
            ready = part.add("issue", rank, parents, duration=start - earliest)
            last = part.terms({rank: ready}, item.get("terms", []))[rank]
            if not part.changed:
                isolated = [dict(part.tasks[offset], parents=[], duration_ms=0),
                            *part.tasks[offset + 1:]]
                residual = end - start - _ends(isolated, platform, model)[last]
            key = part.add("finish", rank, duration=residual)
        before.extend(base.tasks)
        after.extend(candidate.tasks)
        local_end[rank] = end
        completed[name] = rank, key, end
        anchors[key] = end
    return before, after, anchors
