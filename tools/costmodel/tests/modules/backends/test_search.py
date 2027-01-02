"""Searcher.screen on a BF16 projection with a constrained placement space."""

import unittest
from fractions import Fraction

from costmodel import native as n
from costmodel.compiler import partition
from costmodel.ir import Mesh
from tests.modules.backends import backend
from tests.modules.scenarios import GEMM, devices, tp_inputs


class SearchInputInterface(unittest.TestCase):
    def test_constraints_snapshot_mutable_inputs_and_preserve_fractional_costs(self):
        degrees = {"tp": [1, 2], "dp": [1]}
        axes = ["tp"]
        constraints = n.SearchConstraints(degrees, axes, Fraction(7, 2), 64)
        degrees["tp"].append(4)
        axes.clear()
        self.assertEqual(list(constraints.allowed_degrees["tp"]), [1, 2])
        self.assertEqual(list(constraints.domain_local_axes), ["tp"])
        self.assertEqual(constraints.state_bytes_per_parameter * 64, 224)


class SearchReferenceBehavior(unittest.TestCase):
    def test_two_tp_pairs_cover_the_data_replicas_without_sharding_weights_over_dp(
        self,
    ):
        machine = devices(domains=("a", "b", "a", "b"))
        models, _ = tp_inputs(machine, replica_local=True)
        mesh = Mesh(tp=2, dp=2)
        coords = mesh.groups()["coordinates"]
        self.assertEqual((coords["tp"]["stride"], coords["dp"]["stride"]), (1, 2))
        ir = partition(models.models[0], mesh)
        self.assertEqual(ir.summary["resident_weight_bytes"], 128)
        self.assertEqual(ir.summary["compute"][GEMM], 2 * 4 * 8 * 8)


class SearchReferenceBoundary(unittest.TestCase):
    def test_three_devices_still_cannot_divide_a_width_of_sixteen(self):
        models, _ = tp_inputs(devices(domains=("a",) * 3))
        with self.assertRaisesRegex(ValueError, "evenly partition"):
            partition(models.models[0], Mesh(tp=3))
        self.assertEqual(
            partition(models.models[0], Mesh(tp=2)).summary["send_bytes"], 64
        )


class SearchCase(unittest.TestCase):
    def setUp(self):
        self.backend = backend("SEARCH")

    def inputs(self, machine, tp=(2,), *, dp=1, state=0, reserve=64):
        lengths = (4, 4, 4, 4) if dp > 1 else (4,)
        models, workload = tp_inputs(machine, lengths, replica_local=dp > 1)
        constraints = n.SearchConstraints(
            {"tp": list(tp), "dp": [dp]}, ["tp"], state, reserve
        )
        return models.models[0], workload, machine, constraints

    def screen(self, machine, tp=(2,), *, dp=1, **options):
        model, workload, _, constraints = self.inputs(machine, tp, dp=dp, **options)
        rows = list(self.backend.screen(model, workload, machine, constraints))
        available = {device.device_id for device in machine.devices}
        for row in rows:
            self.assertIsInstance(row, n.ParallelCandidate)
            if row.rejection:
                self.assertTrue(row.rejection.strip())
                continue
            self.assertIn(row.mesh.tp, tp)
            self.assertEqual(row.mesh.dp, dp)
            self.assertEqual(len(row.device_by_rank), row.mesh.groups()["world_size"])
            self.assertEqual(len(set(row.device_by_rank)), len(row.device_by_rank))
            self.assertTrue(set(row.device_by_rank) <= available)
            self.assertEqual(len(row.replica_by_microbatch), len(workload.microbatches))
            self.assertTrue(all(i < row.mesh.dp for i in row.replica_by_microbatch))
        return rows

    def feasible(self, *args, **kwargs):
        return [row for row in self.screen(*args, **kwargs) if not row.rejection]


class SearchInterface(SearchCase):
    def test_candidate_ids_are_unique_and_map_every_rank_and_microbatch(self):
        rows = self.screen(devices(), tp=(1, 2))
        self.assertTrue(rows)
        ids = [row.candidate_id for row in rows]
        self.assertTrue(all(name.strip() for name in ids))
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual({row.mesh.tp for row in rows if not row.rejection}, {1, 2})

    def test_estimates_are_per_rank_and_ordered_by_step_time(self):
        rows = self.feasible(devices(), tp=(1, 2))
        self.assertEqual({row.mesh.tp for row in rows}, {1, 2})
        for row in rows:
            self.assertEqual(
                len(row.estimated_bytes_by_rank), row.mesh.groups()["world_size"]
            )
            for size in row.estimated_bytes_by_rank:
                self.assertGreaterEqual(size, 8 * 16 * 2 // row.mesh.tp)
                self.assertLessEqual(size, 4096)
            self.assertIsNotNone(row.estimated_step_ns)
            self.assertGreater(row.estimated_step_ns, 0)
        times = [row.estimated_step_ns for row in rows]
        self.assertEqual(times, sorted(times))


class SearchBehavior(SearchCase):
    def test_topology_and_one_small_device_can_each_eliminate_tp2(self):
        # Each card needs at least a 128 B weight shard and 64 B reserve.
        for machine, allowed in (
            (devices(), True),
            (devices(domains=("a", "b")), False),
            (devices(capacities=(4096, 128)), False),
        ):
            with self.subTest(devices=list(machine.devices)):
                feasible = self.feasible(machine)
                self.assertEqual(bool(feasible), allowed)
                for row in feasible:
                    self.assertEqual(row.mesh.tp, 2)
                    self.assertCountEqual(row.device_by_rank, ["gpu0", "gpu1"])
                    self.assertEqual(list(row.replica_by_microbatch), [0])

    def test_infeasible_tp2_does_not_hide_local_tp1(self):
        rows = self.feasible(devices(domains=("a", "b")), tp=(2, 1))
        self.assertEqual({row.mesh.tp for row in rows}, {1})

    def test_tp_stays_inside_each_domain_while_dp_spans_domains(self):
        machine = devices(domains=("a", "b", "a", "b"))
        domains = {d.device_id: d.nvlink_domain for d in machine.devices}
        rows = self.feasible(machine, dp=2)
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual((row.mesh.tp, row.mesh.dp), (2, 2))
            self.assertCountEqual(row.device_by_rank, list(domains))
            placement = [domains[key] for key in row.device_by_rank]
            self.assertIn(placement, [["a", "a", "b", "b"], ["b", "b", "a", "a"]])
            self.assertEqual(len(row.replica_by_microbatch), 4)
            self.assertEqual(set(row.replica_by_microbatch), {0, 1})

    def test_state_and_reserve_each_count_towards_capacity(self):
        machine = devices()
        self.assertTrue(self.feasible(machine))
        # 64 local parameters at 80 B each exceed 4096 B before activations.
        self.assertFalse(self.feasible(machine, state=80))
        self.assertFalse(self.feasible(machine, reserve=4096))
        self.assertTrue(self.feasible(machine))


class SearchBoundary(SearchCase):
    def test_fewer_devices_than_ranks_cannot_reuse_a_card(self):
        self.assertFalse(self.feasible(devices(domains=("a",))))

    def test_tp_must_divide_the_output_width_even_with_enough_devices(self):
        machine = devices(domains=("a",) * 3)
        rows = self.feasible(machine, tp=(3, 2))
        self.assertEqual({row.mesh.tp for row in rows}, {2})

    def test_zero_degree_is_rejected_before_ranking(self):
        args = self.inputs(devices(), tp=(0,))
        with self.assertRaises(ValueError):
            list(self.backend.screen(*args))

    def test_duplicate_device_ids_cannot_supply_two_distinct_ranks(self):
        card = devices().devices[0]
        hardware = n.HardwareModel([card, card], [])
        args = self.inputs(hardware)
        with self.assertRaises(ValueError):
            list(self.backend.screen(*args))
