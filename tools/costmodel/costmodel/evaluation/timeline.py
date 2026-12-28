"""Reconstruct semantic event, stream, CPU and allocation tracks from run journals."""
from collections import Counter, defaultdict
from functools import cached_property
from hashlib import sha256
import json

from ..common.contracts import FrozenRecord, digest, dumps, sort_key
from .exposure import activity_tags, attribution, intensities, union_ns
from .steady import Window
from ..planning.columns import native
from ..simulation.native_records import is_native
from .facts import physical_stages, projected, template


def semantic(template):
    k = template.id
    if k.purpose == "replay":
        return "recompute"
    traits = template.attrs.get("traits", {})
    if traits.get("publish") or traits.get("skip"):
        return "publish"
    if traits.get("aggregate") or traits.get("synchronize") or k.purpose == "gradient":
        return "gradient_sync"
    backward = {"dw": "backward_weight", "dx": "backward_input"}
    if traits.get("direction") in backward:
        return backward[traits["direction"]]
    return {"source":"input", "update":"optimizer"}.get(template.phase, template.phase)


def default_ranks(stages, slow, memory, experts, exits, requested=()):
    result = set(requested)
    if stages:
        first, last = min(stages.values()), max(stages.values())
        result.update(k for k,stage in stages.items() if stage in (first,last))
    for table in (slow, memory, experts, exits):
        if table:
            maximum = max(table.values())
            result.update(k for k, value in table.items() if value == maximum)
    return tuple(sorted(result))


class Span(FrozenRecord):
    instance: object
    ordinal: int
    track: str
    name: str
    start_ns: int
    end_ns: int
    tags: tuple = ()
    related: tuple = ()


class View(FrozenRecord):
    sequence: int
    start_ns: int
    end_ns: int
    memory: object
    events: tuple


class TraceBundle(FrozenRecord):
    summary: str
    index: tuple
    parts: tuple
    memory: tuple


def _traffic(message, nodes):
    a, b = message.key.source, message.key.destination
    if nodes.get(a) is None or nodes.get(b) is None:
        return "unknown"
    return "intra" if nodes[a] == nodes[b] else "inter"


def _memory_actions(record):
    allocations = {c.detail["allocation"]:c.instance for c in projected(record, allocate=("allocation",))}
    before = {}
    for c in projected(record, memory=("snapshot",)):
        for aid in sorted(c.detail["snapshot"].retired(before), key=sort_key):
            if aid in allocations:
                yield Span(allocations[aid],c.ordinal,"memory","release",c.time_ns,c.time_ns,
                           related=(aid,))


def _tracks(record, base, path):
    lanes = {}
    starts = {}
    dependencies = ("publish", "wake", "transfer", "receive", "pause", "restore", "finish",
                    "reserve", "fallback", "bind", "blocked", "ready", "cancel", "post", "scalar")
    for c in projected(record, register=("stream",), interval=("part", "phase"), submit=(),
                       submitted=("thread",), start=(), allocate=("allocation",),
                       **dict.fromkeys(dependencies, ("receive", "signal"))):
        eid = c.instance
        if eid is None:
            continue
        d = c.detail
        ns = c.time_ns
        if c.kind == "register":
            lanes[eid] = "stream " + str(d["stream"])
        lane = lanes.get(eid,"dependency")
        if c.kind == "interval":
            part = d["part"]
            phase = d["phase"]
            if part.speed:
                t = template(base, eid.instruction)
                tags = activity_tags(t,phase)
                name = t.id.operation if phase == "body" else phase
                yield Span(eid,c.ordinal,lane,name,part.start_ns,part.end_ns,tags)
        elif c.kind == "submit":
            starts[eid] = c
        elif c.kind == "submitted":
            origin = starts[eid]
            yield Span(eid,origin.ordinal,"cpu "+str(d["thread"]),"submit",origin.time_ns,ns,("cpu",))
        elif c.kind == "start":
            a,b = path.waits.get(eid,(0,0))
            if b > a:
                yield Span(eid,c.ordinal,"wait","blocked",a,b,related=path.latest[eid])
            yield Span(eid,c.ordinal,lane,"start",ns,ns,related=path.latest.get(eid,()))
        elif c.kind == "allocate":
            yield Span(eid,c.ordinal,"memory","allocate",ns,ns,related=(d["allocation"],))
        elif c.kind in dependencies:
            other = d.get("receive") or d.get("signal")
            yield Span(eid,c.ordinal,"dependency",c.kind,ns,ns,related=(other,) if other else ())
    yield from _memory_actions(record)


def _event_cost(t, history, nodes):
    executed = t.cost.executedWork
    traffic, durations, demand = Counter(), Counter(), Counter()
    active, rates, bandwidth = [], [], []
    for c in history:
        if c.kind == "bind" and c.detail["bound_cost"]:
            executed = c.detail["bound_cost"].executed
        elif c.kind == "transfer":
            msg = c.detail["message"]
            traffic[_traffic(msg,nodes)] += msg.wire
        elif c.kind == "phase":
            duration = c.detail["duration"]
            durations[c.detail["name"]] += duration
            demand.update({resource:duration for resource, rate in c.detail["demands"].items() if rate})
        elif c.kind == "interval":
            p = c.detail["part"]
            if p.speed and c.detail["phase"] not in ("save","restore"):
                active.append((p.start_ns,p.end_ns))
            rates.append((c.ordinal,p))
            bandwidth.extend(v for k, v in p.consumed.items() if "hbm" in str(k).lower().split("."))
    volumes = bandwidth or [a.actual for a in t.cost.accesses]
    actual = sum(volumes) if volumes and None not in volumes else None
    logical = t.cost.logical
    ratios = intensities(executed.flops, actual, logical, traffic["intra"], traffic["inter"])
    return dict(phase=semantic(t), activity=active, active_ns=union_ns(active),
                exclusive_ns=sum(durations.values()),
                demand_ns=demand, durations=durations, rates=rates, executed=executed.flops, counts=executed.counts,
                hbm=actual, logical=logical, sends=traffic, ratios=ratios)


class Timeline:
    def __init__(self, plan, evaluation):
        if plan.fingerprint != evaluation.plan:
            raise ValueError("timeline plan mismatch")
        self._plan = plan
        self.evaluation = evaluation
        self.records = {r.sequence:r for r in evaluation.records}
        if len(self.records) != len(evaluation.records) or any(r.plan != evaluation.plan for r in self.records.values()):
            raise ValueError("duplicate or foreign timeline record")
        self.paths = {}
        self.tracks = {}
        self.events = {}
        expert, exits = {}, Counter()
        for index, record in self.records.items():
            w = evaluation.windows.get(index)
            bounds = (w.start_ns,w.end_ns) if isinstance(w, Window) else ()
            path = self.paths[index] = attribution(record,*bounds)
            # Full tracks remain available for cold start and pressure drilldown.
            end = record.boundaries[-1].time_ns if record.boundaries else record.time_ns
            full = attribution(record) if bounds and bounds != (0, end) else path
            self.tracks[index] = tuple(_tracks(record,plan.base,full))
            histories = defaultdict(list)

            def complete(eid):
                t = template(plan.base, eid.instruction, cost=True)
                data = _event_cost(t,histories.pop(eid, ()),evaluation.reference.nodes)
                a,b = full.waits.get(eid,(0,0))
                self.events[eid] = dict(data,wait_ns=b-a,critical_ns=path.contributions.get(eid,0),
                                        latest=full.latest.get(eid,()),constraint=full.causes.get(eid,()),
                                        changes={i:full.rate_changes[i] for i,_ in data["rates"]
                                                 if i in full.rate_changes},
                                        slowdown=full.slowdown.get(eid,0),peers=full.peers.get(eid,()))

            # Preserve start order, retaining service rows only until completion.
            active = set()
            for row in projected(record, start=(), finish=(), bind=("bound_cost",),
                                 transfer=("message",), phase=("duration", "name", "demands"),
                                 interval=("phase", "part")):
                eid = row.instance
                if row.kind == "start":
                    active.add(eid)
                    self.events[eid] = None
                elif row.kind == "finish":
                    if eid in active:
                        complete(eid)
                        active.remove(eid)
                else:
                    histories[eid].append(row)
                    if row.kind == "transfer":
                        msg = row.detail["message"]
                        if _traffic(msg, evaluation.reference.nodes) == "inter":
                            exits[msg.key.source] += msg.wire
                    elif row.kind == "bind":
                        cost = row.detail["bound_cost"]
                        if cost and isinstance(cost.valid.dims.get("rows"), tuple):
                            rank = eid.instruction.rank
                            expert[rank] = max(expert.get(rank, 0), max(cost.valid.dims["rows"], default=0))
            for eid in active:
                complete(eid)
        self.ranks = self._select(expert, exits)

    @cached_property
    def plan(self):
        return self.evaluation.traced_plan(self._plan)

    @property
    def templates(self):
        return self.plan.base.instructions

    def dispatch(self):
        """Frozen schedule and counterpart links for individual timing records."""
        streams = {}
        base = self.plan.base
        for rank, program in self.plan.ranks.items():
            for stream, queue in program.streams.items():
                lane = rank, stream
                kinds = {base.columns.kind[k] if base.packed else self.templates[k].kind for k in queue}
                streams[lane] = dict(order=queue, priority=self.plan.schedule.priorities[lane],
                                     kinds=tuple(sorted(kinds)))
        return dict(streams=streams, host=self.plan.threads, messages=self.plan.channels,
                    waits={r:prog.waits for r,prog in self.plan.ranks.items()},
                    signals={r:prog.records for r,prog in self.plan.ranks.items()},
                    replay=tuple(k for k in self.templates if k.purpose=="replay"))

    def _select(self, expert, exits):
        ref = self.evaluation.reference
        physical = physical_stages(self._plan.base, bool(self.events))
        slow, peak = {}, {}
        for steps in self.evaluation.steps.values():
            for step in steps:
                for r in step.last:
                    slow[r] = max(slow.get(r,0), step.end_ns-step.start_ns)
        for record in self.records.values():
            for (device,domain), stats in record.peaks.items():
                if domain == "device":
                    peak[device] = max(peak.get(device,0),stats["total"])
        for key, counts in ref.expert_rows.items():
            rank = key[-1] if isinstance(key,tuple) else key
            expert[rank] = max(expert.get(rank,0),max(counts,default=0))
        return default_ranks(physical,slow,peak,expert,exits,ref.requested_ranks)

    def stages(self):
        """Full activity by update, rank, microbatch, layer and primary semantic phase."""
        groups = defaultdict(list)
        for eid, event in self.events.items():
            k = eid.instruction
            key = eid.sequence,eid.cycle,eid.attempt,k.rank,eid.microbatch,k.layer,event["phase"]
            groups[key].append(eid)
        results = {}
        for key, ids in groups.items():
            rows = [self.events[e] for e in ids]
            active = union_ns(period for row in rows for period in row["activity"])
            def total(field):
                if all(r[field] is not None for r in rows):
                    return sum(r[field] for r in rows)
            sent = sum((Counter(r["sends"]) for r in rows),Counter())
            fields = ("executed","logical","hbm","exclusive_ns","critical_ns","wait_ns","slowdown")
            totals = {f:total(f) for f in fields}
            ratios = intensities(totals["executed"],totals["hbm"],totals["logical"],
                                 sent["intra"],sent["inter"])
            results[key] = dict(totals, sends=sent,active_ns=active,ratios=ratios,instances=ids)
        return results

    def crop(self, sequence, start_ns=0, end_ns=None, ranks=None):
        record = self.records[sequence]
        end_ns = record.time_ns if end_ns is None else end_ns
        if start_ns < 0 or end_ns < start_ns or end_ns > record.time_ns:
            raise ValueError("window outside journal")
        ranks = self.ranks if ranks is None else ranks
        memory = {}
        for c in projected(record, memory=("snapshot",)):
            snap = c.detail["snapshot"]
            if c.time_ns < start_ns or (c.time_ns == start_ns and snap.location not in memory):
                memory[snap.location] = snap
        events = []
        for s in self.tracks[sequence]:
            if s.instance.instruction.rank not in ranks:
                continue
            a,b = max(s.start_ns,start_ns),min(s.end_ns,end_ns)
            if a < b or (s.start_ns == s.end_ns and start_ns <= a == b <= end_ns):
                events.append(Span(s.instance,s.ordinal,s.track,s.name,a,b,s.tags,s.related))
        return View(sequence,start_ns,end_ns,memory,events)

    def chrome(self, span):
        eid = span.instance
        key = eid.instruction
        args = dict(start_ns=span.start_ns,end_ns=span.end_ns,event=dumps(eid),ordinal=span.ordinal,
                    task=self._plan.base.task,candidate=eid.config,sequence=eid.sequence,
                    cycle=eid.cycle,attempt=eid.attempt,microbatch=eid.microbatch,layer=key.layer,
                    stage=semantic(template(self._plan.base, key)),operation=key.operation,
                    related=dumps(span.related),activity=span.tags)
        record = self.records[eid.sequence]
        if is_native(record):
            p = native.timeline_interval(record.changes.handle, span.ordinal)
        else:
            change = record.changes[span.ordinal]
            p = change.detail["part"] if change.kind == "interval" else None
        if p is not None:
            args.update(rates=dumps(p.rates),speed=str(p.speed),original_ns=(p.start_ns,p.end_ns))
        return dict(name=span.name,pid=key.rank,tid=span.track,ts=span.start_ns/1000,
                    dur=(span.end_ns-span.start_ns)/1000,ph="X",args=args)

    def export(self, views=None, max_bytes=None):
        """Return self-contained Chrome JSON shards and links back to the full journal."""
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
            raise ValueError("shard budget must be a positive integer")
        if views is None:
            views = [self.crop(i) for i in self.records]
        groups = defaultdict(list)
        memory = []
        for view in views:
            memory.append((view.sequence,view.start_ns,view.end_ns,view.memory))
            for event in view.events:
                eid = event.instance
                groups[eid.sequence,eid.cycle,eid.attempt,eid.instruction.rank].append(event)
        parts, index = [], []
        prefix, suffix = '{"traceEvents":[', ']}'
        for key, spans in sorted(groups.items()):
            def emit(rows):
                links = {}
                for span, _ in rows:
                    for related in span.related:
                        e = getattr(related, "execution", related)
                        if hasattr(e, "instruction") and hasattr(e, "cycle"):
                            links[digest(e)] = (e.sequence, e.cycle, e.attempt, e.instruction.rank)
                text = prefix + ",".join(t for _,t in rows) + suffix
                data = text.encode()
                index.append(dict(key=key,part=len(parts),start_ns=min(s.start_ns for s,_ in rows),
                                  end_ns=max(s.end_ns for s,_ in rows),links=links,
                                  events=tuple(dict.fromkeys(digest(s.instance) for s,_ in rows)),
                                  bytes=len(data),sha256=sha256(data).hexdigest()))
                parts.append(text)
            batch = []
            size = len(prefix)+len(suffix)
            for s in spans:
                row = json.dumps(self.chrome(s),ensure_ascii=False,separators=(",",":"))
                n = len(row.encode())
                if max_bytes is not None and n + len(prefix) + len(suffix) > max_bytes:
                    raise ValueError("one trace event exceeds shard budget")
                if max_bytes and size + n + bool(batch) > max_bytes:
                    emit(batch)
                    batch = []
                    size = len(prefix)+len(suffix)
                size += n + bool(batch)
                batch.append((s,row))
            if batch:
                emit(batch)
        return TraceBundle(self.evaluation.summary,index,parts,memory)
