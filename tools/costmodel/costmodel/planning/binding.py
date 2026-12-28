"""Additional launch columns assembled after the lock has been validated."""
from array import array

from ..common.contracts import sort_key
from .columns import column
from .extension import annotations


def launch_columns(domain, schedule, lanes, tail, programs, channels, received, storage, terminals):
    base = domain.base
    c = domain.columns
    indexed = bool(domain.index)
    roots = dict(devices=schedule.devices, policy=schedule.policy, priorities=schedule.priorities,
                 terminals=terminals, threads=tuple(schedule.queues), fixed=schedule.fixed_submit)
    levels = array("q")
    starts = array("I", [0])
    for rank in range(max(c.rank, default=-1)+1):
        if rank in schedule.devices:
            levels.extend(schedule.priorities.get((rank, lane), 0)
                          for lane in range(len(schedule.devices[rank].streams)))
        starts.append(len(levels))
    # Hardware levels can be negative. The wire carries their original bits.
    fields = dict(priority=column(levels, "Q"), level_start=column(starts, "I"))
    if indexed:
        roots.update(channels=channels, receives=received,
                     conditions={r: p.conditions for r, p in programs.items()},
                     fetches={r: p.fetches for r, p in programs.items()})
        if storage is not base.storage:
            roots.update(storage=storage, initial=storage.initial)
        fields["submit"] = column((spec.get("submit_ns", 0) for spec in domain.spec.values()), "Q")
        hosts = array("I")
        offsets = array("I", [0])
        for parents in domain.host.values():
            hosts.extend(domain.index[key] for key in sorted(parents, key=sort_key))
            offsets.append(len(hosts))
        if hosts:
            fields.update(host_parent=column(hosts, "I"), host_offset=column(offsets, "I"))
    elif schedule.multiqueue:
        pending = {}
        for a, b in schedule.policy.get("locks", {}).get("submit", ()):
            pending.setdefault(b, []).append(a)
        hosts = array("I")
        offsets = array("I", [0])
        for i, p in enumerate(tail):
            extra = pending.get(i, ())
            hosts.extend(extra)
            if p >= 0 and p not in extra:
                hosts.append(p)
            offsets.append(len(hosts))
        if hosts:
            fields.update(host_parent=column(hosts, "I"), host_offset=column(offsets, "I"))
    if schedule.multiqueue:
        owners = array("Q", [0]) * len(c.rank)
        for owner, queue in schedule.queues.items():
            ids = map(c.index.__getitem__, queue) if indexed else memoryview(queue).cast("I")
            for i in ids:
                owners[i] = owner
        fields["issuer"] = column(owners, "Q")
    elif c.rank:
        fields["rank_owner"] = column((domain.threads.get(r, 0) for r in range(max(c.rank)+1)), "Q")
    return fields, annotations(roots, ordinary=indexed)
