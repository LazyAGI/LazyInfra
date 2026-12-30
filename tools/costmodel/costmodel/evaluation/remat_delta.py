"""Compare complete keep/replay simulations, never estimates from a single IR."""

from ..common.contracts import FrozenRecord
from .timeline import semantic


class Footprint(FrozenRecord):
    executed: int
    sent: int
    retained: int
    temporary: int


def footprint(timeline, sequence, rank=None):
    record = timeline.records[sequence]
    if record.failure or not record.boundaries:
        raise ValueError("requires a completed replay")
    events = [info for eid,info in timeline.events.items() if eid.sequence == sequence and
              (rank is None or eid.instruction.rank == rank)]
    if not events:
        raise ValueError("requires a detailed replay for the selected rank")
    executed = sum(row["executed"] for row in events)
    sent = sum(sum(row["sends"].values()) for row in events)
    backward = {k for k,t in timeline.templates.items() if semantic(t).startswith(("backward", "recompute"))}
    classes = {}
    for c in record.select("allocate"):
        key = c.instance.instruction
        storage = timeline.plan.storage.objects[c.detail["storage"]]
        if storage.persistent or rank is not None and key.rank != rank:
            continue
        if key in backward:
            classes[c.detail["allocation"]] = "temporary"
        elif not backward.isdisjoint(storage.release):
            classes[c.detail["allocation"]] = "retained"
    peaks = {"temporary":0, "retained":0}
    live = {}
    for change in record.select("memory"):
        snap = change.detail["snapshot"]
        if snap.domain != "device":
            continue
        for kind in peaks:
            live[snap.device,kind] = sum(b.size for aid,b in snap.blocks.items()
                                         if classes.get(aid) == kind)
            peaks[kind] = max(peaks[kind],sum(v for (_,tag),v in live.items() if tag == kind))
    return Footprint(executed,sent,peaks["retained"],peaks["temporary"])


def rematerialization(keep, replay, sequence, rank=None):
    a,b = keep.evaluation, replay.evaluation
    if (a.reference.task != b.reference.task or a.reference.sequences != b.reference.sequences
            or a.source != b.source or a.reference.version != b.reference.version):
        raise ValueError("unmatched inputs or versions")
    original = footprint(keep,sequence,rank)
    changed = footprint(replay,sequence,rank)
    delta = {k: v - vars(original)[k] for k,v in vars(changed).items()}
    return original, changed, delta
