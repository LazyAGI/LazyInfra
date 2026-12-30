"""Build synthetic journals from public D08 values."""
from costmodel.common.contracts import Fields
from costmodel.simulation.run_record import Change, RunRecord


class TraceRecorder:
    def __init__(self, plan, sequence, source):
        self.plan = plan
        self.sequence = sequence
        self.source = source
        self.changes = []
        self.index = {}
        self.signals = {}
        self.boundaries = []

    def record(self, time_ns, kind, instance=None, **detail):
        change = Change(time_ns, len(self.changes), kind, instance, Fields(detail))
        self.changes.append(change)
        if instance is not None:
            self.index.setdefault(instance, []).append(change.ordinal)
        if kind == "publish":
            self.signals[detail["signal"]] = time_ns

    def seal(self, time_ns, peaks, stats):
        return RunRecord(self.plan, self.sequence, self.source, self.changes, self.index,
                         self.boundaries, self.signals, peaks, stats, time_ns)
