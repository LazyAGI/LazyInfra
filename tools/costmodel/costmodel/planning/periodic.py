"""Physical dispatch for a repeated, homogeneous placement.

Share the template's device topology, policies and price table. Readiness,
critical paths, occupancy of submission streams and memory pressure belong
to individual ranks, even when a CP group fits into a single template.
"""

from math import ceil

from ..common.contracts import validate
from .schedule import Domain


def dispatch(prepared, template, data):
    import _lazyinfra_costmodel as native

    validate(hasattr(native, "rank_dispatch"), "version", "native.rank_dispatch",
             required="rebuild native extension")
    domain = Domain(template.base, template.schedule.devices, {}, machine=prepared.machine)
    validate(not (domain.split or domain.by_id or domain.extra or domain.leases or domain.counts
                  or domain.priority or domain.multiqueue), "unsupported periodic dispatch", "repeat")
    columns = domain.columns
    totals = [0] * data["width"]
    descriptors = []
    for i, row in enumerate(data["rows"]):
        # The previous plan has already added same-stream predecessors.
        # Project the original DAG, then derive those edges from the new order.
        barriers = row[4]
        parents = [p for p in columns.deps(i) if p not in barriers]
        peer = columns.peer[i]
        totals[peer] += columns.slots[i]
        # Submission constraints affect dispatch priority and placement
        # but never become device waits just because the graph is shared.
        submit = domain.submit.get(i, ())
        descriptors.append((peer, columns.node[i], columns.duration[i], columns.released[i],
                            i in domain.eager_copies, i in domain.reductions, columns.kind[i] == "collective",
                            tuple(domain.choices(i)), parents, submit))

    prices = [sum(ceil(ns) for _, ns, _ in profile[2]) for profile in data["profiles"]]
    persistent = [obj.persistent for obj in template.storage.objects.values()]
    capacity = prepared.machine.devices["g0"]["memory"] - prepared.snapshot.constraints["reserve_bytes"]
    return native.rank_dispatch(data, descriptors, prices, persistent, max(0, capacity), totals)
