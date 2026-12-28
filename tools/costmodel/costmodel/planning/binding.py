"""Additional launch columns assembled after the lock has been validated."""
from array import array

from ..common.contracts import sort_key
from .columns import column
from .extension import annotations


def launch_columns(domain, schedule, tail, programs, channels, received, storage, terminals):
    base = domain.base
    c = domain.columns
    indexed = bool(domain.index)
    roots = dict(devices=schedule.devices, policy=schedule.policy, priorities=schedule.priorities,
                 terminals=terminals, threads=tuple(schedule.queues), fixed=schedule.fixed_submit)
    levels = array("q")
    starts = array("I", [0])
    ranks = range(max(c.rank, default=-1)+1)
    for rank in ranks:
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
    if indexed or schedule.multiqueue:
        hosts = array("I")
        offsets = array("I", [0])
        rows = domain.host.values() if indexed else tail
        for i, row in enumerate(rows):
            if indexed:
                hosts.extend(domain.index[key] for key in sorted(row, key=sort_key))
            else:
                extra = domain.submit.get(i, ())
                hosts.extend(extra)
                if row >= 0 and row not in extra:
                    hosts.append(row)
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
        fields["rank_owner"] = column((domain.threads.get(r, 0) for r in ranks), "Q")
    return fields, annotations(roots, ordinary=indexed)
