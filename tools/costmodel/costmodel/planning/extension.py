"""Translate policy decisions into base and bound extensions, in physical row order."""
from array import array

from ..common.contracts import freeze, require
from .columns import admit, budget_options, checked, column, native, view, Projection
from .projection import Items, RowIndex, RowMap, key_order, ordinals


def _service(row, size, duration, demand):
    attrs = row.attrs
    extra = {k: attrs[k] for k in ("estimate_ns", "runtime", "expr", "implementation", "semantic",
                                   "migration", "skipped", "bitmap", "traits") if k in attrs}
    return freeze(dict(rank=row.id.rank, phase=row.phase, purpose=row.id.purpose, kind=row.kind,
                       stages=row.stages, attrs=extra, expression=row.cost.expression,
                       schedule=attrs.get("schedule", {}),
                       size=size, duration=duration, demand=demand))


class Signals:
    """The signal label excludes the producer, which is already carried by the CSR."""
    def __init__(self):
        self.labels = {}
        self.inputs = array("I")
        self.outputs = array("I")
        self.starts = array("I", [0])

    def label(self, signal):
        key = signal.result, signal.block, signal.phase, signal.execution
        return self.labels.setdefault(key, len(self.labels))

    def append(self, template, producers, index, parents):
        self.outputs.extend(map(self.label, template.provides))
        self.starts.append(len(self.outputs))
        required = {s.instruction: s for s in reversed(template.requires)}
        reads = [required[producers[m]] for m in template.reads.values()]
        seen = set(reads)
        reads.extend(signal for signal in template.requires if signal not in seen)
        for signal in reads:
            parents.append(index[signal.instruction])
            self.inputs.append(self.label(signal))
        return len(template.reads)

    def columns(self, valid):
        from ..common.contracts import dumps
        offsets = array("I", [0])
        data = bytearray()
        for key in self.labels:
            data.extend(dumps(key).encode())
            offsets.append(len(data))
        return dict(key_version=column([1], "B"), key_type=column([1]*len(self.labels), "B"),
                    key_bytes=column(bytes(data), "B"), key_offset=column(offsets, "I"),
                    key_instruction=column([], "I"), key_row=column([], "I"),
                    key_wave_valid=column(valid, "B"), key_start=column(self.starts, "I"),
                    key_output=column(self.outputs, "I"), key_input=column(self.inputs, "I"))


def _masks(masks):
    bits = max(masks, default=0).bit_length()
    if not bits:
        return {}
    low = (1 << 64) - 1
    fields = dict(allowed=column((v & low for v in masks), "Q"))
    if bits > 64:
        fields["high_masks"] = column(((v >> b) & low for b in range(64, bits, 64) for v in masks), "Q")
    return fields


def seal_graph(base, c, *, consume=False):
    """Seal shared physical profiles and the exact logical input and output names."""
    keys = base.order
    n = len(keys)
    admit("graph.ordinary", 320 * n + 4 * len(c.parents), ordinary=True)
    options = budget_options(True)
    draft = native.PlanDraft(**options)
    ids = array("I")
    kinds, masks, allowed, groups = [], [], [], {}
    sizes, durations, demands = array("Q"), array("Q"), array("I")
    ranks, joint, released = array("I"), array("i"), array("Q")
    memory = base.storage.objects
    raw = {name: array("Q") for name in ("peer", "layer", "wave", "block", "node", "reads", "persistent")}
    parents, offsets, valid = array("I"), array("I", [0]), bytearray()
    signals = Signals()
    logical_rows, logical_ids = array("I"), array("I")
    ts = base.instructions
    producers = {m: t.id for t in ts.values() for m in t.writes.values()}
    c.conditional = set()
    c.publications = tuple(signal for t in ts.values() if t.attrs.get("traits", {}).get("publish")
                           for signal in t.provides)
    for start in range(0, n, 4096):
        stop = min(start+4096, n)
        lookup = ts.pop if consume else ts.__getitem__
        rows = tuple(lookup(keys[i]) for i in range(start, stop))
        services = []
        for i, t in enumerate(rows, start):
            k = t.id
            spec = t.attrs.get("schedule", {})
            runtime = t.attrs.get("runtime", {})
            if (t.expression or spec.get("condition")
                    or "migration" in t.attrs or k.purpose == "submit" and t.attrs.get("bitmap")):
                c.conditional.add(i)
            token = (t.attrs["group"], t.attrs["serial"]) if runtime.get("joint") else None
            joint.append(groups.setdefault(token, len(groups)) if token else -1)
            fixed = spec.get("fixed")
            if "fixed" in spec:
                require(type(fixed) is int and 0 <= fixed < 256, "stream", k, fixed)
            allowed.append(0 if fixed is None else 1 << fixed)
            c.optional.extend((c.index[parent], i) for parent in spec.get("optional", ()))
            ranks.append(k.rank)
            released.append(sum(memory[s].size for s in t.release))
            peer = t.attrs.get("direct", t.attrs.get("message"))
            raw["peer"].append(k.rank if peer is None else peer.destination)
            raw["layer"].append(k.layer or 0)
            raw["wave"].append(t.wave or 0)
            valid.append(t.wave is not None)
            raw["block"].append(k.block or 0)
            raw["node"].append(k.call)
            raw["persistent"].append(any(memory[s].persistent for s in t.allocate))
            raw["reads"].append(signals.append(t, producers, c.index, parents))
            ordered_deps = c.deps(i)
            if tuple(dict.fromkeys(parents[offsets[-1]:])) != tuple(ordered_deps):
                logical_rows.append(i)
                logical_ids.append(len(ordered_deps))
                logical_ids.extend(ordered_deps)
            offsets.append(len(parents))
            estimate = runtime.get("duration_ns", t.attrs.get("estimate_ns"))
            services.append(_service(t, sum(memory[s].size for s in t.allocate), *c.resources(t.stages, estimate)))
        for i, p in enumerate(checked(draft.extend(rows, tuple(services))), start):
            if p == len(kinds):
                service = services[i-start]
                kinds.append(service["kind"])
                masks.append(allowed[i])
                sizes.append(service["size"])
                durations.append(service["duration"])
                demands.append(service["demand"])
            ids.append(p)
        del rows, services
    ordered, inverse = key_order(keys)
    roots = freeze(dict(storage=base.storage, initial=base.storage.initial, messages=base.messages,
                        exchanges=base.exchanges, training=base.training, hardware=base.training.get("hardware", {})))
    details = checked(draft.seal(roots))
    fields = dict(rank=column(ranks, "I"), profile=column(ids, "I"),
                  offset=column(offsets, "I"), parents=column(parents, "I"),
                  ordered_ports=column([], "B"), sort_key=column(inverse, "I"),
                  logical_row=column(logical_rows, "I"), logical_ids=column(logical_ids, "I"),
                  profile_size=column(sizes, "Q"), profile_duration=column(durations, "Q"),
                  profile_demand=column(demands, "I"), group=column(joint, "I"),
                  released=column(released, "Q"), **_masks(allowed), **signals.columns(valid))
    fields.update({name: column(values, "Q") for name, values in raw.items()})
    handle = checked(native.seal_base(fields, details=details, **options))
    c.load_profiles(handle)
    c.keys = Items(handle, range(n))
    c.index = RowIndex(c.keys, keys)
    c.ordered = Items(handle, ordered)
    c.instructions = RowMap(c.ordered, c.index, handle.instruction)
    # Logical parents preserve signal order, unlike the repeated physical read ports.
    c.parents, c.offset = ordinals(c.parents), ordinals(c.offset)
    c.optional, c.conditional = tuple(c.optional), frozenset(c.conditional)
    c.released = view(handle, "released")
    c.kind = Projection(c.profile, tuple(kinds).__getitem__)
    c.allowed = Projection(c.profile, tuple(masks).__getitem__)
    c.group = Projection(view(handle, "group"), _signed)
    return c


def _signed(i):
    return i if i != 2**32-1 else -1


def annotations(roots, profiles=(), *, ordinary=False):
    draft = native.PlanDraft(**budget_options(ordinary))
    return checked(draft.seal(freeze(roots), freeze(profiles)))
