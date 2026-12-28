"""Small ABI vectors independent of simulation policy or model ingestion."""
from array import array
import gc
from unittest import TestCase

import _lazyinfra_costmodel as native
from tests.native import probes

MAX = 2**64 - 1


def columns(**values):
    return {k: native.Column(v if isinstance(v, bytearray) else array("Q", v), len(v))
            for k, v in values.items()}


def row_fields(keys, rows):
    kinds = ("instruction", "output", "storage", "domain", "value")
    tags, offsets, data = [], [0], bytearray()
    for kind, key in keys:
        tags.append(kinds.index(kind))
        data.extend(key.encode())
        offsets.append(len(data))
    parents, edges, signals = [], [0], []
    outputs, starts = [], [0]
    for _, _, out, reads in rows:
        outputs.extend(out)
        starts.append(len(outputs))
        for parent, signal in reads:
            parents.append(parent)
            signals.append(signal)
        edges.append(len(parents))
    zeros = [0] * len(rows)
    return columns(rank=zeros, peer=zeros, profile=zeros, persistent=zeros, layer=zeros,
                   wave=[wave or 0 for _, wave, *_ in rows], block=zeros, node=zeros,
                   profile_size=[1], profile_duration=[1], profile_demand=[1],
                   offset=edges, parents=parents, reads=[len(row[3]) for row in rows],
                   ordered_ports=[], key_version=[1], key_type=tags, key_offset=offsets,
                   key_bytes=data, key_instruction=[row[0] for row in rows],
                   key_wave_valid=[row[1] is not None for row in rows],
                   key_start=starts, key_output=outputs, key_input=signals)


def bind(base):
    n = len(base)
    return native.bind_view(base, columns(order=range(n), lane=range(n), tail=[MAX]*n))


class ExecutionInterfaceTests(TestCase):
    keys = [("instruction", "α"), ("instruction", "β"), ("output", ""),
            ("output", "\x00"), ("value", "α")]
    rows = [(0, None, [2, 3], []), (1, 0, [], [(0, 2), (0, 3), (0, 2)])]

    def test_ownership_and_identity(self):
        fields = row_fields(self.keys, self.rows)
        base = native.seal_base(fields)
        keys = memoryview(base.column("key_bytes"))
        plan = bind(base)
        del fields, base
        gc.collect()
        self.assertEqual(keys.tobytes(), "αβ\x00α".encode())
        self.assertTrue(keys.readonly)
        instance, outputs, signals = probes.row_ids(plan, "plan", 3, 4, 5, 1)
        self.assertEqual(instance, ("plan", 3, 4, 5, 0, 1))
        self.assertEqual(outputs, ())
        self.assertEqual(signals, tuple((("plan", 3, 4, 5, None, 0), i) for i in (2, 3, 2)))
        self.assertEqual(plan.predecessors(1), (0,))

    def test_key_validation(self):
        fields = row_fields(self.keys, self.rows)
        for reason, extra in (
            ("key version", dict(key_version=[2])),
            ("key offsets", dict(key_offset=[0])),
            ("key type", dict(key_instruction=[0, 2])),
            ("duplicate instruction", dict(key_instruction=[0, 0])),
            ("missing producer signal", dict(key_input=[2, 4, 2])),
            ("unknown key column", dict(key_required=[])),
            ("duplicate output", dict(key_output=[2, 2])),
            ("input coverage", dict(key_input=[])),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                native.seal_base(fields | columns(**extra))
        bad = self.keys + [self.keys[0]]
        with self.assertRaisesRegex(ValueError, "duplicate dictionary key"):
            native.seal_base(row_fields(bad, self.rows))

    def test_rules_and_sparse_exceptions(self):
        data = row_fields(self.keys, self.rows)
        sparse = data | columns(key_row=[0], key_instruction=[1])
        plan = bind(native.seal_base(sparse))
        row_ids = probes.row_ids
        self.assertEqual(row_ids(plan, "p", 0, 0, 0, 0)[0][-1], 1)
        self.assertEqual(row_ids(plan, "p", 0, 0, 0, 1)[0][-1], ("row", 1))
        with self.assertRaisesRegex(ValueError, "key row order"):
            native.seal_base(data | columns(key_row=[1, 0]))
        base = native.seal_base({k: v for k, v in data.items() if not k.startswith("key_")})
        self.assertNotIn("key_bytes", base.layout())
        instance, outputs, signals = row_ids(bind(base), "p", 0, 0, 1, 1)
        self.assertEqual(instance, ("p", 0, 0, 1, 0, ("row", 1)))
        self.assertIsNone(outputs)
        self.assertEqual(signals, ((("p", 0, 0, 1, 0, ("row", 0)), None),)*3)

    def test_frame_addressing(self):
        frame = probes.frame_key
        self.assertEqual(frame(2, 3, 5), (1, 2))
        with self.assertRaisesRegex(ValueError, "frame index"):
            frame(2, 3, 6)
        with self.assertRaisesRegex(OverflowError, "column bytes"):
            frame(MAX, 2, 0)

    def test_legacy_budget(self):
        def options(packed, compact, bindings, frames, drain, theory, guard=None):
            limits = dict(zip(("limit", "pending", "reserve"), guard)) if guard else {}
            return native.run_options(packed, compact, bindings, frames, drain, theory, limits)["budget"]

        self.assertEqual(options(False, True, False, 1, True, True, [MAX, 0, 1])["limit"], 8 << 30)
        self.assertEqual(options(True, False, True, 2, True, True)["limit"], 1_024_000_000)
        self.assertEqual(options(False, False, False, 1, True, True, [11, 0, 1])["limit"], 11)
        with self.assertRaisesRegex(ValueError, "empty sequence"):
            options(False, False, False, 0, True, False)

    def test_last_page_and_borrow(self):
        rows = [(MAX, i, "service", i, i) for i in range(256)]
        page = probes.fact_page(1, 0, 256, rows)
        self.assertEqual(page.at(255), rows[-1])
        self.assertEqual(memoryview(page.column("payload")).itemsize, 1)
        view = memoryview(page.column("instance"))
        del page
        gc.collect()
        self.assertTrue(view.readonly)
        self.assertEqual((view.itemsize, view[0], view[-1]), (2, 1, 256))
        last = (MAX, 256, "failure", None, 0)
        page = probes.fact_page(1, 256, 0, [last])
        self.assertEqual(page.at(0), last)
        self.assertEqual(memoryview(page.column("instance"))[0], 0)
        with self.assertRaises(IndexError):
            page.at(1)

    def test_malformed_events(self):
        first = (2, 0, "service", 0, 0)
        for reason, second in (
            ("kind", (2, 1, "unknown", 0, 0)),
            ("instance", (2, 1, "finish", 1, 0)),
            ("instance", (2, 1, "finish", None, 0)),
            ("instance", (2, 1, "failure", 0, 0)),
            ("payload", (2, 1, "service", 0, 0)),
            ("time", (1, 1, "finish", 0, 0)),
            ("ordinal", (2, 0, "finish", 0, 0)),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, "event " + reason):
                probes.fact_page(1, 0, 1, [first, second])
        with self.assertRaisesRegex(ValueError, "event version"):
            probes.fact_page(2, 0, 1, [first])
        with self.assertRaisesRegex(ValueError, "event page range"):
            probes.fact_page(1, 0, 1, [first]*257)
