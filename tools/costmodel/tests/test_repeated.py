"""Small hand-solvable multi-device drains for the repeated execution adapter."""
from fractions import Fraction
import gc
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
import sys
import unittest

from costmodel.common.deadline import _WATCH
from costmodel.hardware.hardware import HardwareModel
from costmodel.hardware.performance import stages, theoretical_environment
from costmodel.simulation.repeated import Profiles, execute, _groups


def fixture():
    # Two unequal endpoints per repeat. The first rank has two concurrent
    # clients of a common HBM port, followed by a four-way synchronization.
    def service(ns):
        return ([], None, [(2, ns, [(2, 1)])])

    return dict(width=2, repeat=2, depth=2, limit=8 << 30, slots=[2], capacity=[1],
                resources=["hbm"], device=(1, 32, 1, 1, True, [64]*5, [64]*5),
                profiles=[service(n) for n in (12, 4, 3, 1)],
                rows=[(0, 0, 0, [], []), (0, 1, 0, [], []), (1, 2, 0, [], []),
                      (0, 3, 1, [0, 1], []), (1, 3, 1, [2], [])],
                order=[0, 1, 2, 3, 4], groups=[(2, [3, 4, 8, 9])],
                storage=[(0, 17, None, []), (1, 5, 2, [2, 4]), (0, 7, 0, [0, 1])])


class RepeatTests(unittest.TestCase):
    def test_compiler_restores_collection_policy_on_success_and_failure(self):
        from costmodel.planning.repeated import compile_repeat
        original = gc.get_threshold()
        prepared = SimpleNamespace(graph=SimpleNamespace(calls=range(8192)))
        with patch("costmodel.planning.repeated._compile", return_value=42) as lower:
            self.assertEqual(compile_repeat(prepared, {"cp": 3}), 42)
            self.assertEqual(gc.get_threshold(), original)
            lower.side_effect = ValueError("bad plan")
            with self.assertRaisesRegex(ValueError, "bad plan"):
                compile_repeat(prepared, {})
            self.assertEqual(gc.get_threshold(), original)

    def test_async_reduction_keeps_main_lane_runnable_before_the_first_consumer(self):
        from costmodel.planning.schedule import Domain
        # pack, exchange, local reduce, cast, two independent rows, then an
        # atomic consumer whose second member reads the converted gradient.
        parents = [(), (0,), (1,), (2,), (), (4,), (), (3,), (5,)]
        columns = SimpleNamespace(kind=["compute", "collective"] + ["compute"]*7)
        domain = SimpleNamespace(reductions={0, 1, 2, 3}, columns=columns,
                                 parents=parents.__getitem__, group={6: (6, 7), 7: (6, 7)})
        order = Domain._defer_reduction_tails(domain, iter([0, 1, 2, 3, 4, 5, 6, 8]))
        self.assertEqual(list(order), [0, 1, 4, 5, 2, 3, 6, 8])

    def test_independent_queues_and_joint_completion(self):
        data = fixture()
        result = execute(data)
        times = list(memoryview(result["times"]).cast("Q"))
        self.assertEqual(times[3:20:4], [16, 8, 3, 17, 17])
        self.assertEqual(times[:20], times[20:])
        self.assertEqual(times[4*4+1:4*4+3], [3, 16])
        self.assertEqual(result["peaks"], [24, 5, 24, 5])
        storage = list(memoryview(result["memory"]).cast("Q"))[1::3]
        self.assertEqual(storage[:2], [0, len(data["storage"])])
        self.assertEqual(sorted(storage), [0, 1, 1, 2, 2, 3, 4, 4, 5, 5])
        self.assertEqual(result["consumed"], {"g0.hbm": 17, "g1.hbm": 4, "g2.hbm": 17, "g3.hbm": 4})
        self.assertIn(Fraction(1, 2), map(Fraction, result["speeds"]))

    def test_replica_prices_and_scratch_are_not_shared_state(self):
        data = fixture()
        data["profile_rows"] = [(0, (0, 1))]
        data["storage_bytes"] = [(2, (7, 29))]
        result = execute(data)
        times = list(memoryview(result["times"]).cast("Q"))
        # Copy 1 finishes its HBM work early but still joins the same fence.
        self.assertEqual(times[3::4], [16, 8, 3, 17, 17, 8, 8, 3, 17, 17])
        self.assertEqual(result["peaks"], [24, 5, 46, 5])
        self.assertEqual(result["consumed"]["g2.hbm"], 9)
        data["storage_bytes"] = [(2, (7,))]
        with self.assertRaisesRegex(ValueError, "replica storage"):
            execute(data)

    def test_variable_head_splits_use_directed_ports_and_local_copies(self):
        from costmodel.planning.vocabulary import balance_rows, endpoint_rows
        sources = [10, 2, 3, 5, 1, 8, 2, 3]
        targets, peers = balance_rows(sources, 4)
        self.assertEqual(targets, [5, 5, 5, 5, 4, 4, 3, 3])
        self.assertEqual(peers[0], [(1, 3), (2, 2)])
        self.assertEqual(peers[5], [(4, 3), (6, 1)])
        loads = endpoint_rows(sources, targets, peers, 2)
        self.assertEqual(loads[0], (3, 0, 2, 0, 5))
        totals = list(map(sum, zip(*loads)))
        self.assertEqual(totals[::2][:2], totals[1::2])
        self.assertEqual(sum(totals[::2]), sum(sources))
        train = dict(world_size=8, pp=1, expand_replicas=True)
        hw = dict(gpu="H200", gpus_per_node=2, node_nic_gbps=400, shared_node_nic=True,
                  nic_gbps=400, network_efficiency=1)
        op = dict(name="redistribute", collective="all_to_all", domain="dp", bytes=10,
                  stride=1, group_size=4, endpoint_bytes=loads[0])
        stage, = stages(0, [op], train, hw)
        self.assertEqual(stage["totals"], {"g0.nvlink.tx": 3, "g0.nic.tx": 2,
                                           "n0.uplink.send": 2, "g0.hbm": 15})

    def test_shared_duplex_ports_span_copies_and_release_unused_bandwidth(self):
        train = dict(world_size=4, pp=1, expand_replicas=True)
        hw = dict(gpu="H200", gpus_per_node=2, node_nic_gbps=400, shared_node_nic=True,
                  nic_gbps=400, network_efficiency=1)
        machine = HardwareModel.build(theoretical_environment({"hardware": hw}, train)["hardware"])
        profiles = Profiles(machine, width=1, node_size=2)
        def message(n):
            op = dict(name="scatter", collective="all_to_all", domain="ep", bytes=n, stride=2, group_size=2)
            stage, = stages(0, [op], train, hw)
            return profiles.price(0, stage)

        small, large = message(1000), message(3000)
        plan = dict(width=1, repeat=4, depth=1, limit=8 << 30, **profiles.hardware(),
                    profiles=profiles.items, rows=[(0, small, 1, [], [])], groups=[], order=[0], storage=[],
                    profile_rows=[(0, [small, large, small, 0])])
        result = execute(plan)
        # The first node splits 50 B/ns for 20 ns, then the long transfer gets
        # all 50 B/ns. The second node finishes its 500 bytes independently.
        self.assertEqual(list(memoryview(result["times"]).cast("Q"))[3::4], [20, 40, 10, 0])
        for port in ("send", "recv"):
            self.assertEqual(result["consumed"][f"n0.uplink.{port}"], 2000)
            self.assertEqual(result["consumed"][f"n1.uplink.{port}"], 500)
        self.assertEqual(result["consumed"]["g1.nic.tx"], 1500)
        self.assertEqual(result["consumed"]["g1.nic.rx"], 1500)

    def test_strided_participants_and_offsets(self):
        teams = {(3, 2, "all_gather"): {0: 4, 1: 7}}
        self.assertEqual(list(_groups(teams, 2, 10)), [(3, [4, 14, 24]), (3, [7, 17, 27])])

    def test_wall_limit_can_interrupt_native_wait(self):
        code = ("import time, subprocess, sys, os\n"
                "subprocess.Popen([sys.executable, '-c', sys.argv[1], str(os.getpid()), "
                "str(time.monotonic()+0.08)], stdin=subprocess.PIPE)\n"
                "time.sleep(3)")
        result = subprocess.run([sys.executable, "-c", code, _WATCH], timeout=4, capture_output=True)
        self.assertEqual(result.returncode, -9)
        self.assertIn(b"deadline exceeded", result.stderr)
