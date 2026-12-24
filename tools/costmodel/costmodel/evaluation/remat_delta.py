"""Compare complete keep/replay simulations, never estimates from a single IR."""
from dataclasses import dataclass

from ..common.contracts import Record
from .timeline import semantic


@dataclass(frozen=True)
class Footprint(Record):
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
    executed = sum(row["executed"] for row in events)
    sent = sum(sum(row["sends"].values()) for row in events)
    classes = {}
    for c in record.select("allocate"):
        if rank is not None and c.instance.instruction.rank != rank:
            continue
        template = timeline.templates[c.instance.instruction]
        storage = timeline.plan.storage.objects[c.detail["storage"]]
        if storage.persistent:
            continue
        def backward(t):
            stage = semantic(t)
            return stage.startswith("backward") or stage == "recompute"
        if backward(template):
            category = "temporary"
        elif any(backward(timeline.templates[k]) for k in storage.release):
            category = "retained"
        else:
            continue
        classes[c.detail["allocation"]] = category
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
