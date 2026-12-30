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

    def test_submission_credit_tracks_hardware_connection_and_rank(self):
        # Row 1 remains queued while row 0 runs. A separate connection
        # lets row 2 start immediately, a shared one waits for that credit.
        data = fixture()
        data.update(width=1, depth=1, storage=[], groups=[], order=[0, 1, 2],
                    rows=[(0, 0, 0, [], []), (0, 1, 0, [0], []), (0, 2, 0, [], [])],
                    profiles=[([], None, [(2, ns, [])]) for ns in (12, 4, 3)],
                    dispatch=[([0, 1, 2], [0, 0, 1], []), ([0, 1, 2], [0, 0, 2], [])])

        def submitted(result):
            return list(memoryview(result["times"]).cast("Q"))[8::12]

        self.assertEqual(submitted(execute(data)), [12, 12])
        data["submission_connections"] = 2
        self.assertEqual(submitted(execute(data)), [0, 12])
        del data["dispatch"]
        data["streams"] = [0, 0, 1]
        self.assertEqual(submitted(execute(data)), [0, 0])
        data["streams"].pop()
        with self.assertRaisesRegex(ValueError, "missing submission stream"):
            execute(data)

    def test_context_dispatch_projects_independent_stream_tails(self):
        # One immutable pair of launches. Even ranks submit A before B on
        # one stream. Odd ranks reverse them. Both join the same barrier.
        template = fixture()
        template.update(width=1, repeat=4, depth=1, profiles=[
            ([], None, [(2, duration, [(1, 1)])]) for duration in (3, 7, 1)],
            rows=[(0, 0, 0, [], []), (0, 1, 0, [0], []), (0, 2, 1, [0, 1], [])],
            groups=[(4, [2, 5, 8, 11])], order=[0, 1, 2], storage=[],
            dispatch=[([0, 1, 2], [0, 0, 0], []),
                      ([1, 0, 2], [0, 0, 0], [(1, []), (0, [1])])])
        result = execute(template)
        times = list(memoryview(result["times"]).cast("Q"))
        self.assertEqual(times[3::4], [3, 10, 11, 10, 7, 11]*2)
        self.assertEqual(times[::4], [0, 0, 3, 0, 0, 7]*2)
        self.assertEqual(times[2::4], [0, 3, 10, 7, 0, 10]*2)
        template.update(storage=[(0, 9, 2, [2])], storage_bytes=[(0, [0, 0, 9, 0])])
        variant = execute(template)
        self.assertEqual(variant["times"], result["times"])
        self.assertEqual(variant["peaks"], [0, 0, 9, 0])
        ids = list(memoryview(variant["memory"]).cast("Q"))[1::3]
        self.assertEqual(sorted(ids), [0, 0, 2, 2])
        template["dispatch"][1][0][0] = 0
        with self.assertRaisesRegex(ValueError, "repeat order"):
            execute(template)

    def test_asymmetric_templates_recompute_joint_order_and_local_stream_edges(self):
        import _lazyinfra_costmodel as native

        # The second DP copy swaps the long and short branches. Both
        # members of both templates still rendezvous in the same team.
        data = fixture()
        data["storage"] = []
        data["profile_rows"] = [(0, [0, 1]), (1, [1, 0])]
        data["rows"][1][3].append(0)  # A stream tail, not a model edge.
        prices = [12, 4, 3, 1]
        descriptors = []
        for i, (rank, price, kind, deps, _) in enumerate(data["rows"]):
            parents = [] if i == 1 else deps
            descriptors.append((rank, i, prices[price], 0, False, False, kind == 1, [0], parents, ()))
        data["dispatch"] = native.rank_dispatch(data, descriptors, prices, [], 100, [0, 0])
        first, second = data["dispatch"]
        self.assertEqual(first, ([0, 1, 2, 3, 4], [0]*5, []))
        self.assertEqual(second, ([1, 0, 2, 3, 4], [0]*5, [(1, []), (0, [1])]))
        clocks = list(memoryview(execute(data)["times"]).cast("Q"))
        self.assertEqual(clocks[3::4], [12, 16, 3, 17, 17, 16, 12, 3, 17, 17])

    def test_rank_dispatch_projects_real_storage_pressure_and_global_fences(self):
        import _lazyinfra_costmodel as native

        # Two branches with distinct lifetimes. Only the larger replica
        # needs to consume the first allocation before starting the next.
        data = dict(width=1, repeat=2, limit=8 << 30, groups=[],
                    rows=[(0, 0, 0, deps, []) for deps in ([], [], [0], [1])],
                    storage=[(0, 8, 0, [2]), (0, 8, 1, [3])],
                    storage_bytes=[(0, [8, 2]), (1, [8, 2])])
        data["rows"].append((0, 0, 0, [], [2, 3]))
        descriptors = [(0, i, ns, 8 if i in (2, 3) else 0, False, False, False, [0], row[3], ())
                       for i, (ns, row) in enumerate(zip((40, 30, 1, 1, 1), data["rows"], strict=True))]
        large, small = native.rank_dispatch(data, descriptors, [], [False, False], 14, [16])
        self.assertEqual(large[0], [0, 2, 1, 3, 4])
        self.assertEqual(small[0], [0, 1, 2, 3, 4])
        self.assertEqual(large[2], [(1, [2])])
        self.assertEqual(small[2], [(1, [0]), (2, [0, 1]), (3, [1, 2])])
        data["rows"][-1][4].append(4)
        with self.assertRaisesRegex(ValueError, "non-topological"):
            native.rank_dispatch(data, descriptors, [], [False, False], 14, [16])

    def test_only_regular_collectives_share_a_context_template(self):
        from costmodel.planning.repeated import _template_width
        move = dict(domain="cp", collective="all_gather", group_size=4, stride=1)
        graph = dict(replicas=16, transfers={0: [move]})
        self.assertEqual(_template_width(graph, 4, 8), 1)
        move["collective"] = "p2p"
        self.assertEqual(_template_width(graph, 4, 8), 4)
        move.update(collective="all_to_all", group_size=6)
        self.assertEqual(_template_width(graph, 4, 8), 4)
        move.update(group_size=4)
        graph["host_inputs"] = {0: ("x", [[1, 1, 0, 1]*4])}
        self.assertEqual(_template_width(graph, 4, 8), 4)

    def test_same_replica_bytes_with_distinct_serial_grids(self):
        from collections import namedtuple
        from costmodel.planning.layout import _replica_costs
        from costmodel.simulation.repeated import native_input

        # Equal bytes with one, three or no dependent passes. The fourth
        # rank may reuse the first price, but has an independent clock.
        def lane(passes):
            grid = ((("scan", 1, passes, 0, 0, 0), 1),) if passes else ()
            op = dict(name="sort", dtype="fp32", flops=0, bytes=100, loop_grids=grid)
            return dict(ops=[op], spans=[("workspace", 1, 0, 0)])

        lanes = [lane(n) for n in (1, 3, 0, 1)]
        op, = _replica_costs(lanes, 1)["ops"]
        train = dict(world_size=4, pp=1, cp=1, expand_replicas=True)
        hw = dict(gpu="H200", sm_count=1, hbm_GBps=100, memory_efficiency=1,
                  loop_limits=dict(clock_MHz=1000, dram_cycles=400, l2_cycles=200,
                                   kernels=dict(scan=dict(blocks_per_sm=1, dependent_cycles=100))))
        machine = HardwareModel.build(theoretical_environment({"hardware": hw}, train)["hardware"])
        prepared = SimpleNamespace(machine=machine, task=dict(placement=train, hardware=hw))
        template = SimpleNamespace(stages=stages(0, [op], train, hw), kind="compute", attrs={}, expression=None)
        key = namedtuple("Key", "rank stage")(0, "forward")
        columns = SimpleNamespace(keys=[key], handle=None)
        plan = SimpleNamespace(base=SimpleNamespace(training=train, columns=columns), ranks=[0],
                               schedule=SimpleNamespace(gate_parents=(), devices=[SimpleNamespace(depth=1)],
                                                        order=bytes(4), lanes=[0]),
                               multiqueue=False, predecessors={key: ()},
                               storage=SimpleNamespace(initial=(), objects={}))
        with patch("costmodel.simulation.repeated.ServiceTemplate", return_value=template):
            data = native_input(prepared, plan, train["world_size"])
        ids = data["profile_rows"][0][1]
        self.assertEqual(ids[0], ids[3])
        self.assertEqual(len(set(ids)), 3)
        run = execute(data)
        self.assertEqual(list(memoryview(run["times"]).cast("Q"))[3::4], [100, 300, 1, 100])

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

    def test_static_grid_charges_work_once_across_admissions(self):
        from costmodel.planning.streams import StreamPlan

        grid = dict(sm=2, blocks=5, threads=1024, registers=48, cooperative=False)
        device = dict(gpu="H800", sm_count=2, kernel_launch_ns=7, hbm_GBps=100, memory_efficiency=1,
                      implementations={"probe": grid})
        plan = StreamPlan(device, 1)
        plan.emit(0, dict(name="probe", dtype="bf16", flops=500, bytes=6000), "test")
        result = plan.execute()
        self.assertEqual(result["consumed"]["g0.hbm"], 6000)
        self.assertEqual(result["consumed"]["g0.bf16"], 500)
        self.assertEqual(result["step_ns"], 67)
        # One launch followed by three waves of 2, 2 and 1 CTAs.
        self.assertEqual(list(memoryview(result["prices"]).cast("Q"))[2::4], [7, 31, 55, 67])

    def test_sm_width_is_not_a_device_prefix(self):
        from costmodel.planning.streams import StreamPlan

        footprint = dict(sm=1, blocks=1, registers=64, threads=1024)
        device = dict(gpu="H200", sm_count=2, hbm_GBps=100, memory_efficiency=1,
                      bf16_tflops=1, compute_efficiency=1, implementations={"compute": footprint})
        plan = StreamPlan(device, 1)
        plan.emit(0, dict(name="reader", dtype="bf16", bytes=1000, flops=0), "A")
        plan.emit(0, dict(name="writer", dtype="bf16", bytes=0, flops=5000), "B", stream="B")
        self.assertEqual(plan.execute()["step_ns"], 10)

    def test_uniform_waves_recheck_free_lanes_and_conserve_port_work(self):
        from costmodel.planning.streams import StreamPlan

        # A reader reserves two of four SMs for 7 ns. A 9-block kernel
        # co-resides on the other two SMs for its first 10 ns wave. At
        # the next admission all four are free. The last three blocks
        # still take the full 10 ns. The reader uses HBM, the grid MMA.
        shared = dict(threads=1024, registers=64)
        grids = dict(reader=dict(sm=2, **shared),
                     tiles=dict(sm=4, blocks=9, uniform_cta=True, cooperative=False, **shared))
        hw = dict(gpu="H200", sm_count=4, hbm_GBps=100, memory_efficiency=1,
                  bf16_tflops=1, compute_efficiency=1, implementations=grids)
        plan = StreamPlan(hw, 1)
        plan.emit(0, dict(name="reader", dtype="bf16", bytes=700, flops=0), "A")
        plan.emit(0, dict(name="tiles", dtype="bf16", bytes=0, flops=22500), "B", stream="B")
        result = plan.execute()
        self.assertEqual(list(memoryview(result["times"]).cast("Q"))[2::4], [0, 0])
        self.assertEqual(list(memoryview(result["prices"]).cast("Q"))[2::4], [7, 10, 20, 30])
        self.assertEqual(result["consumed"]["g0.bf16"], 22500)
        self.assertEqual(result["consumed"]["g0.hbm"], 700)
        self.assertEqual(result["starts"], 2)
        self.assertEqual(result["finishes"], 2)

    def test_cuda_allocation_units_are_used_by_python_and_native(self):
        from costmodel.hardware.hardware import residency
        from costmodel.planning.streams import StreamPlan

        grid = dict(sm=1, blocks=1, threads=128, registers=121, shared=100001)
        plan = StreamPlan(dict(gpu="H200", sm_count=1, implementations={"probe": grid}), 1)
        machine = plan.machine.devices["g0"]
        self.assertEqual(machine["sm_limits"]["shared"], 228*1024)
        self.assertEqual(machine["block_limits"]["shared"], 227*1024)
        service = residency(machine, dict(threads=128, registers=121, dynamic=100001), 1)
        self.assertEqual(service.usage["registers"], 4*4096)
        self.assertEqual(service.usage["shared"], 782*128)
        self.assertEqual(service.per_sm, 2)
        self.assertEqual(plan.profiles.hardware()["device"][2:4], (256, 128))
        plan.emit(0, dict(name="probe", dtype="bf16", flops=100, bytes=120), "test")
        self.assertEqual(plan.execute()["starts"], 1)

    def test_kernel_caps_wave_weights_and_scalar_reductions(self):
        from costmodel.hardware.performance import _wave_utilization, theoretical_step
        self.assertEqual(_wave_utilization([(2, 5, 64, 10), (1, 1, 64, 1)], 2, 128),
                         Fraction(21, 36))
        train = dict(world_size=2, pp=1)
        hw = dict(gpu="H800", sm_count=4, gemm_tflops={"bf16": 700, "grouped.bf16.dw": 600},
                  compute_efficiency=.5, l2_bytes=1024, l2_GBps=5000, fp32_lanes_per_sm=128,
                  scalar_tops=32, cta_GBps=120, kernel_launch_ns=700)
        mm = dict(name="projection", dtype="bf16", bytes=400, flops=1200000, gemm="grouped.bf16.dw")
        reduction = dict(name="sum", dtype="fp32", flops=1000, bytes=2400, scalar_issue=True, parallel_ctas=1)
        first, second, third = stages(0, [mm, reduction, dict(mm, l2_bytes=50000)], train, hw)
        self.assertEqual(first["effective"]["g0.bf16"], 600000)
        self.assertEqual(second["effective"]["g0.fp32"], 8000)
        self.assertEqual(second["effective"]["g0.hbm"], 120)
        self.assertEqual(theoretical_step(third), (700, 10, 0))

    def test_ffma_issue_bound_is_not_charged_twice(self):
        from costmodel.planning.matrix import staged_simt_issue
        # Each thread computes 32 outputs. 256 FMA, at least 24 LDS.128
        # and at least three vector copies for 1280 floats / 128 threads.
        limit = staged_simt_issue((128, 32, 8), 128)
        self.assertEqual(limit, (256, 283))
        hw = dict(gpu="H800", fp32_tflops=64, gemm_tflops={"fp32": 52})
        op = dict(name="sgemm", dtype="fp32", bytes=1024, flops=4096, gemm="fp32")
        base, loop = stages(0, [dict(op, simt_issue=limit), dict(op, simt_issue=(256, 344))],
                            dict(world_size=1, pp=1), hw)
        self.assertEqual(base["effective"]["g0.fp32"], 52000)
        self.assertEqual(loop["effective"]["g0.fp32"], Fraction(64000*256, 344))

    def test_static_prefix_stops_before_the_first_control_transfer(self):
        from benchmarks.instructions import inspect

        entry = ["/*0000*/ IADD3 R0, R2, R3, R4;", "/*0010*/ NOP;"]
        self.assertEqual(inspect(entry)["prefix_issue"], 1)
        for transfer in ("@P0 EXIT", "@!P1 BRA 0x40", "RET.ABS.NODEC R20 0x0"):
            with self.subTest(transfer=transfer):
                result = inspect(entry + [f"/*0020*/ {transfer};", "/*0030*/ IMAD R3, R4, R1, R0;"])
                self.assertEqual(result["prefix_issue"], 1)
                self.assertEqual(result["static"]["issued"], 3)

    def test_staged_simt_matches_the_layout_and_counts_paired_fmas(self):
        from benchmarks.instructions import inspect

        block = inspect(["/*0000*/ FFMA2 R20, R2, R3, R1;",
                         "/*0010*/ LDS.64 R4, [R0];",
                         "/*0020*/ FFMA.FTZ R1, R2, R3, R4;",
                         "/*0030*/ BRA 0x0;"])["back_edges"][0]
        self.assertEqual((block["scalar_fmas"], block["issued"], block["shared_words"]), (3, 4, 2))
        loop = dict(direction="forward", tile=[32, 32, 16], threads=64, registers=78, shared=13312,
                    ffma=0, ffma2=128, issued=240, shared_wavefronts=80)
        hw = dict(gpu="B300", sm_count=2, fp32_tflops=64, fp32_lanes_per_sm=128,
                  compute_efficiency=1, implementations=dict(mm=dict(simt_loops=[loop])))
        op = dict(name="mm", dtype="fp32", flops=131072, bytes=400, simt_direction="forward",
                  gemm="fp32", simt_tile=(32, 32, 16), gemm_grid=((1, 4, 64, 131072),), simt_issue=(256, 512))
        train = dict(world_size=1, pp=1)
        main, other = stages(0, [op, dict(op, simt_direction="dx")], train, hw)
        self.assertEqual(main["effective"]["g0.fp32"], 51200)
        self.assertEqual(main["discrete"]["registers"], 78)
        self.assertEqual(other["effective"]["g0.fp32"], 32000)
        loop["shared_wavefronts"] = 48
        self.assertEqual(stages(0, [op], train, hw)[0]["effective"]["g0.fp32"], 64000)
        # One warp per scheduler exposes instruction spacing. The same
        # delay can be completely hidden with two independent warps.
        loop["warp_cycles"] = 384
        second = dict(op, gemm_grid=((1,8,64,262144),), flops=262144)
        few, many = stages(0, [op,second], train, hw)
        self.assertEqual(few["effective"]["g0.fp32"], Fraction(64000*256,384))
        self.assertEqual(many["effective"]["g0.fp32"], 64000)
        del loop["warp_cycles"]
        encoded = inspect(["/*0000*/ FFMA R1, R2, R3, R1;", "/* 0x0000080000000000 */",
                           "/*0010*/ BRA 0x0;", "/* 0x0000020000000000 */"])
        self.assertEqual(encoded["back_edges"][0]["warp_cycles"],5)
        # The main loop has 240 instructions per 256 scalar FMAs. A
        # 272-instruction prologue/epilogue matters most on the short tail.
        loop["outside_issue"] = 272
        self.assertEqual(stages(0, [op], train, hw)[0]["effective"]["g0.fp32"], 32000)
        tail = dict(op, gemm_grid=((2,4,64,262144), (1,4,64,131072)), flops=655360)
        expected = Fraction(64000*256*5,2*(240*2+272)+512)
        self.assertEqual(stages(0, [tail], train, hw)[0]["effective"]["g0.fp32"], expected)
        sample = inspect(["/*0000*/ MOV R0, R4;", "/*0010*/ FFMA R1, R2, R3, R4;",
                          "/*0020*/ @P0 BRA 0x10;", "/*0030*/ @P1 BRA 0x50;",
                          "/*0040*/ MOV R2, R1;", "/*0050*/ EXIT;"])
        self.assertEqual(sample["back_edges"][0]["outside_issue"], 3)
        loop["ffma2"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            stages(0, [op], train, hw)

    def test_isolated_limits_only_apply_to_matching_variants(self):
        train = dict(world_size=1, pp=1)
        hw = dict(gpu="H800", compute_efficiency=.4, memory_efficiency=.4, hbm_GBps=2000,
                  implementations={"kernel.128": dict(issued_tflops=500, payload_GBps=1200)})
        op = dict(name="kernel", dtype="bf16", flops=4096, bytes=4096)
        matched, other = stages(0,[dict(op,kernel_variant="kernel.128"),
                                   dict(op,kernel_variant="kernel.64")],train,hw)
        self.assertEqual(matched["totals"],other["totals"])
        self.assertEqual(matched["peaks"],other["peaks"])
        self.assertEqual(matched["effective"]["g0.bf16"],500000)
        self.assertEqual(matched["effective"]["g0.hbm"],1200)
        self.assertEqual(other["effective"]["g0.hbm"],800)
        self.assertEqual(other["effective"]["g0.bf16"],other["peaks"]["g0.bf16"]*Fraction(2,5))
        hw["implementations"]={"kernel":dict(payload_GBps=1200)}
        with self.assertRaisesRegex(ValueError,"variant"):
            stages(0,[op],train,hw)

    def test_mixed_mma_drains_the_same_tensor_units_without_blocking_simt(self):
        from costmodel.planning.streams import StreamPlan

        device = dict(gpu="H800", compute_efficiency=1, shared_tensor_cores=True,
                      bf16_tflops=1, fp8_tflops=2, fp32_tflops=1)

        def pair(dtype, flops):
            plan = StreamPlan(device, 1)
            plan.emit(0, dict(name="left", dtype="bf16", flops=24000, bytes=0), 0)
            plan.emit(0, dict(name="right", dtype=dtype, flops=flops, bytes=0), 1, stream="side")
            return plan.execute()

        mma = pair("fp8", 24000)
        self.assertEqual(mma["step_ns"], 36)
        self.assertEqual(mma["consumed"]["g0.tensor.ns"], 36)
        self.assertEqual(mma["consumed"]["g0.fp8"], 24000)
        self.assertEqual(mma["consumed"]["g0.bf16"], 24000)
        simt = pair("fp32", 12000)
        self.assertEqual(simt["step_ns"], 24)
        self.assertEqual(simt["consumed"]["g0.tensor.ns"], 24)

    def test_barrier_serializes_only_matching_full_tiles(self):
        from costmodel.hardware.performance import theoretical_step

        loop = dict(dtype="bf16", tile=[16, 8, 8], sm_cycles=64, clock_MHz=1000)
        hw = dict(gpu="H800", sm_count=2, bf16_tflops=.128, compute_efficiency=1,
                  implementations=dict(scan=dict(barrier_loop=loop)))
        train = dict(world_size=1, pp=1)
        scan = dict(name="scan", dtype="bf16", bytes=100, flops=4096, mma_tile=(16, 8, 8))
        other = dict(scan, mma_tile=(8, 8, 16))
        direct, unrestricted = stages(0, [scan, other], train, hw)
        self.assertEqual(theoretical_step(direct), (0, 96, 0))
        self.assertEqual(theoretical_step(unrestricted), (0, 32, 0))
        # A separate sustained ceiling already includes the dependency.
        hw["gemm_tflops"] = dict(bf16=.032)
        capped, = stages(0, [dict(scan, gemm="bf16")], train, hw)
        self.assertEqual(theoretical_step(capped), (0, 128, 0))

    def test_exponential_port_is_shared_across_streams(self):
        from costmodel.planning.streams import StreamPlan
        op = dict(name="exp", dtype="bf16", flops=3200, bytes=128, sfu_ops=100, sfu_flops_per_op=32)
        plan = StreamPlan(dict(gpu="H800", sfu_tops=.001), 1)
        for lane in ("a", "b"):
            plan.emit(0, op, lane, stream=lane)
        result = plan.execute()
        self.assertEqual(result["step_ns"], 400)
        self.assertEqual(result["consumed"]["g0.sfu"], 400)

    def test_contiguous_sum_can_split_a_single_output_over_multiple_waves(self):
        from costmodel.hardware.performance import reduction_grid

        self.assertEqual(reduction_grid(1,20480,132), (1,1,512))
        self.assertEqual(reduction_grid(1,2**24,132), (1,528,512))
        self.assertEqual(reduction_grid(64,2**18,132), (64,9,512))
        self.assertEqual(reduction_grid(4096,4096,132), (256,1,512))
        stage, = stages(0,[dict(name="sum",dtype="fp32",bytes=81924,flops=20479,reduce_shape=(1,20480))],
                        dict(world_size=1, pp=1),dict(gpu="H800",cta_GBps=32))
        self.assertEqual(stage["discrete"]["sm"], 1)
        self.assertEqual(stage["discrete"]["threads"],512)
        self.assertEqual(stage["effective"]["g0.hbm"], 32)

    def test_host_shared_direction_and_collective_ceiling(self):
        from costmodel.hardware.performance import theoretical_step
        hw = dict(gpu="H800", node_pcie_GBps=dict(H2D=300, D2H=160),
                  implementations={"weights": dict(bus_GBps=125, sm=4)})
        train = dict(world_size=2, pp=1, expand_replicas=True)
        host = dict(name="load", collective="p2p", group_size=2, bytes=512, domain="host", direction="h2d")
        ag = dict(name="weights", collective="all_gather", group_size=2, bytes=1000, domain="dp", stride=1)
        first, second, third = stages(0, [host, dict(host, direction="d2h"), ag], train, hw)
        self.assertEqual(first["effective"]["n0.pcie.H2D"], 300)
        self.assertEqual(second["effective"]["n0.pcie.D2H"], 160)
        self.assertEqual(third["totals"]["g0.nvlink.tx"], 500)
        self.assertEqual(theoretical_step(third), (0, 4, 0))

    def test_switch_reduction_and_scoped_startup(self):
        from costmodel.hardware.performance import theoretical_step
        hw = dict(gpu="H800", implementations=dict(sync=dict(group_size=8, algorithm="nvls", startup_ns=4000)))
        train = dict(world_size=8, pp=1, expand_replicas=True)
        op = dict(name="sync", collective="all_reduce", group_size=8, bytes=8000, domain="dp", stride=1)
        switch, ring = stages(0, [op, dict(op, group_size=4)], train, hw)
        self.assertEqual(switch["totals"]["g0.nvlink.tx"], 9000)
        self.assertEqual(switch["totals"]["g0.hbm"], 16000)
        self.assertEqual(theoretical_step(switch)[0], 4000)
        self.assertEqual(ring["totals"]["g0.nvlink.tx"], 12000)
        self.assertEqual(theoretical_step(ring)[0], 0)

    def test_directed_exchange_has_independent_send_receive_and_local_traffic(self):
        from costmodel.planning.streams import StreamPlan

        plan = StreamPlan(dict(gpu="H800", gpus_per_node=2, network_efficiency=1),4)
        plan.exchange([0,1,2],[[4,120,0],[0,5,1600],[0,0,0]],"direct")
        op = dict(name="sum", dtype="fp32", flops=8, bytes=64, discrete=dict(sm=1))
        for rank in (0,1):
            plan.emit(rank,op,"post")
        op["discrete"]["sm"] = 7
        self.assertEqual(plan.labels[-1][2]["discrete"]["sm"],1)
        self.assertGreaterEqual(plan.cache_info().hits,1)
        consumed=plan.execute()["consumed"]
        self.assertEqual(consumed["g0.nvlink.tx"],120)
        self.assertEqual(consumed["g1.nvlink.rx"],120)
        self.assertEqual(consumed["g1.nic.tx"],1600)
        self.assertEqual(consumed["g2.nic.rx"],1600)
        self.assertEqual(consumed["g2.nic.tx"],0)
        self.assertEqual(consumed["g1.hbm"],120+1600+10+64)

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
