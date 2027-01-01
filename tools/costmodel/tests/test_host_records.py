import gc
import unittest

from costmodel import native as n


class HostRecordsTest(unittest.TestCase):
    def test_workload_owns_lengths_until_its_last_view(self):
        lengths = [1] * 100_000
        batch = n.Microbatch(lengths, len(lengths))
        # Warm up the Python instance registry before checking exact balances.
        n.Workload("step", [batch]).microbatches[0]
        gc.collect()
        _, live, pending, _ = n._host_usage()
        workload = n.Workload("step", [batch])
        self.assertGreaterEqual(n._host_usage()[1] - live, len(lengths) * 8)
        view = workload.microbatches[0]
        del workload
        self.assertEqual(view.effective_tokens, len(lengths))
        self.assertGreaterEqual(n._host_usage()[1] - live, len(lengths) * 8)
        del view
        self.assertEqual(n._host_usage()[1:3], (live, pending))

    def test_standalone_construction_covers_first_and_later_arguments(self):
        text = "z" * 131_072
        lengths = [1] * 16_384
        batch = n.Microbatch(lengths, len(lengths))
        mesh = n.Mesh()
        costs = {str(index): 1 for index in range(2000)}
        for create in (
            lambda: n.Microbatch(lengths, len(lengths)),
            lambda: n.Workload("step", [batch]),
            lambda: n.SearchConstraints({"tp": lengths}, [], 1, 1),
            lambda: n.ParallelCandidate("trial", mesh, policy={"value": text}),
            lambda: n.Device("gpu", None, 1024, 1, costs, 1),
            lambda: n.Link(text, "gpu", "link", 1, 1),
            lambda: n.Submission(0, 0, lengths),
        ):
            with self.subTest(create=create):
                create()
                gc.collect()
                limit, live, pending, _ = n._host_usage()
                held = n._hold(limit - live - pending - 1024)
                with self.assertRaises(MemoryError):
                    create()
                del held
                self.assertEqual(n._host_usage()[1:3], (live, pending))
                create()
                self.assertEqual(n._host_usage()[1:3], (live, pending))

    def test_prepaid_constructor_keeps_integer_rules(self):
        with self.assertRaises(TypeError):
            n.Microbatch([True], 1)
        with self.assertRaises(TypeError):
            n.Submission(False, 0)
        # The constructor must draw from its caller's ticket even if no other
        # headroom remains. A new zero ticket would bypass this reservation.
        device = n.Device("gpu", None, 1024, 1, {}, 1)
        size = 64 * 1024
        limit, live, pending, _ = n._host_usage()
        held = n._hold(limit - live - pending - size)
        try:
            batch, hardware = n._convert_reserved(
                size,
                lambda: (n.Microbatch([2] * 1024, 2048), n.HardwareModel([device], [])),
            )
            self.assertEqual(batch.effective_tokens, 2048)
            self.assertEqual(hardware.devices[0], device)
        finally:
            del held
