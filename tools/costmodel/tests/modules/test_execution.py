import unittest
from fractions import Fraction

from costmodel import native as n
from costmodel.compiler import partition
from costmodel.ir import GradientTargets, Mesh, trace
from tests.modules.scenarios import (
    GEMM,
    bandwidth_pair,
    devices,
    tp_inputs,
    two_rank_step,
)


class HardwareInterface(unittest.TestCase):
    def test_directed_links_preserve_shared_resource_and_exact_rates(self):
        rate = Fraction(2**70 + 1, 17)
        devices = [
            n.Device(key, "node", 80, 1, {"fp32": rate}, 4) for key in ("a", "b", "c")
        ]
        links = [
            n.Link("a", dest, "uplink", rate, Fraction(1, 3)) for dest in ("b", "c")
        ]
        system = n.HardwareModel(devices, links)
        self.assertEqual([link.destination for link in system.links], ["b", "c"])
        self.assertEqual({link.resource_id for link in system.links}, {"uplink"})
        self.assertEqual(system.links[0].bytes_per_ns, rate)
        self.assertEqual(system.links[1].latency_ns, Fraction(1, 3))
        self.assertEqual(system.devices[2].ops_per_ns["fp32"], rate)
        with self.assertRaises(TypeError):
            n.Link("a", "b", "uplink", 1.5, 0)


class ExecutionInterface(unittest.TestCase):
    def test_one_state_per_rank_and_run_with_independent_exchange_queues(self):
        plan = two_rank_step()
        with self.assertRaisesRegex(ValueError, "one state per rank"):
            n.RunState(plan, ranks=[n.RankState()])
        first, second = n.RunState(plan), n.RunState(plan)
        self.assertIs(first.plan.graph, second.plan.graph)
        first.ranks[0].stream_cursors = [4, 0]
        first.ranks[1].live_bytes = 80
        endpoint = plan.graph.exchanges[0].endpoints[0]
        first.set_ready_endpoints(0, [endpoint])
        self.assertEqual(first.ranks[0].stream_cursors, (4, 0))
        self.assertEqual(first.ranks[1].live_bytes, 80)
        self.assertEqual(first.ready_endpoints, ((endpoint,),))
        self.assertFalse(first.ranks[1].stream_cursors)
        self.assertEqual(first.ranks[0].live_bytes, 0)
        self.assertEqual(second.ranks[1].live_bytes, 0)
        self.assertFalse(second.ranks[0].stream_cursors)
        self.assertEqual(second.ready_endpoints, ((),))
        self.assertEqual(len(second.active_phases), len(plan.graph.resources))

    def test_shared_profile_does_not_merge_runtime_progress(self):
        plan = bandwidth_pair(shared=True)
        first, _, second = plan.graph.phases
        self.assertEqual(first.profile, second.profile)
        self.assertNotEqual(first.predecessors, second.predecessors)
        state = n.RunState(plan)
        state.ranks[0].remaining_work = [16, 0, 16]
        state.ranks[0].set_remaining_work(0, Fraction(1, 7))
        self.assertEqual(state.ranks[0].remaining_work, (Fraction(1, 7), 0, 16))
        state.set_active_phases(1, [0, 2])
        with self.assertRaises(TypeError):
            state.active_phases[1][0] = 2
        with self.assertRaises(ValueError):
            state.ready_endpoints = [[0]]

    def test_event_order_and_fractional_timestamps_survive_result_views(self):
        plan = bandwidth_pair(shared=True)
        start = Fraction(2**70, 3)
        end = start + Fraction(1, 11)
        events = [
            n.TimelineEvent(start, 0, 0, "start", 1),
            n.TimelineEvent(end, 0, 0, "done", 1),
        ]
        result = n.SimulationResult(plan, n.Status.FEASIBLE, end, [0], events)
        self.assertIs(result.plan, plan)
        self.assertEqual(result.event_count, 2)
        self.assertEqual(
            result.event(1).at_ns - result.timeline[0].at_ns, Fraction(1, 11)
        )
        with self.assertRaises(IndexError):
            result.event(2)
        last = result.timeline[-1]
        del result
        self.assertEqual((last.kind, last.at_ns, last.resource), ("done", end, 1))


class ExecutionIntegration(unittest.TestCase):
    def test_tp2_projection_separates_local_reads_from_network_payload(self):
        models, workload = tp_inputs(devices())
        self.assertEqual(workload.tokens_per_step, 4)
        ir = partition(models.models[0], Mesh(tp=2))
        linear, gather = ir.phases
        self.assertEqual(linear.compute, {GEMM: 2 * 4 * 8 * 8})
        # BF16 X[4,8], W[8,8] and Y[4,8]. The gather writes Y[4,16].
        self.assertEqual((linear.read_bytes, linear.write_bytes), (192, 64))
        self.assertEqual((gather.read_bytes, gather.write_bytes), (64, 128))
        self.assertEqual(
            (gather.communication.kind, gather.send_bytes), ("AllGather", 64)
        )

    def test_asymmetric_plan_matches_independent_linear_partitions(self):
        graph = two_rank_step().graph
        flow = "flow Net [x] -> [y] { [x] -> Linear<out:2,weight_dtype:fp32> -> [y] }"
        for rank, rows in enumerate((1, 2)):
            inputs = {"x": {"shape": [rows, 2], "dtype": "fp32"}}
            model = trace(flow, inputs, goals=GradientTargets(inputs=["x"]))
            ir = partition(model, Mesh())
            for name, local in (("F", "Forward"), ("dX", "Dgrad"), ("dW", "Wgrad")):
                (phase,) = [
                    p for p in graph.phases if p.logical_id == f"r{rank}/{name}"
                ]
                expected = ir.phases["n0/" + local]
                demands = {
                    d.kind: d.amount for d in graph.profiles[phase.profile].demands
                }
                self.assertEqual(
                    demands[n.ResourceKind.COMPUTE], sum(expected.compute.values())
                )
                self.assertEqual(
                    demands[n.ResourceKind.HBM],
                    expected.read_bytes + expected.write_bytes,
                )
                self.assertEqual(sum(a.bytes for a in phase.reads), expected.read_bytes)
                self.assertEqual(
                    sum(a.bytes for a in phase.writes), expected.write_bytes
                )

    def test_two_rank_resource_demands_match_hand_calculated_bounds(self):
        graph = two_rank_step().graph
        (exchange,) = graph.exchanges
        arrivals = []
        tails = []
        for rank, expected in enumerate(
            ((8, 3, 2, 8, 8, 8, 12, 12), (12, 5, 4, 12, 12, 8, 12, 12))
        ):
            local = [p for p in graph.phases if p.rank == rank]
            times = []
            for phase in local:
                profile = graph.profiles[phase.profile]
                self.assertEqual(len(profile.demands), len(phase.resources))
                service = []
                for demand, index in zip(profile.demands, phase.resources):
                    resource = graph.resources[index]
                    self.assertEqual(resource.kind, demand.kind)
                    if resource.kind != n.ResourceKind.SM_SLOTS:
                        service.append(demand.amount / resource.capacity)
                times.append(profile.launch_ns + max(service))
            self.assertEqual(tuple(times), expected)
            self.assertEqual(
                graph.phases[exchange.endpoints[rank]].logical_id, f"r{rank}/E"
            )
            arrivals.append(sum(times[:5]))
            tails.append(sum(times[5:]))
            # At dW, W and the retained dX coexist with X, dY and the new gradient.
            grad = local[4]
            live = {a.allocation for a in (*grad.reads, *grad.writes)}
            live.update(
                i
                for i, a in enumerate(graph.allocations)
                if a.rank == rank and a.persistent
            )
            self.assertEqual(
                sum(graph.allocations[i].bytes for i in live), (56, 80)[rank]
            )
        self.assertEqual(arrivals, [29, 45])
        self.assertEqual(max(arrivals) + max(tails), 77)
