"""Hand-check directional service, CP wave layout and isolated key admission."""

from copy import deepcopy
import unittest

from costmodel.absolute import predict
from costmodel.hardware.calibration import Disabled, validate_key
from costmodel.hardware.roofline import Services, hardware, traffic
from costmodel.model.absolute_flash import build_flash_workload
from costmodel.simulation.absolute_pipeline import PipelineGraph, Service


def services():
    config = dict(hardware=hardware(dict(gpu="H200", device_id="test", software_id="test",
                                         condition_id="unit", node_nic_gbps=1440)),
                  training=dict(world_size=32, pp=2, cp=16, framework="megatron"),
                  model=dict(precision="bf16"))
    return Services(config, catalog=True)


class TrafficTests(unittest.TestCase):
    def test_zero_duration_reservation_releases_in_same_batch(self):
        def replay(capacity):
            dag = PipelineGraph(hbm_capacity=capacity)
            tx = (("nic", 0, "tx"),)
            compute = (("compute", 0),)
            dag.add("first", 0, 0, service=Service("send", 3, tx, hbm_bytes=30))
            dag.add("zero", 0, 1, service=Service("fused", 0, tx))
            dag.add("a", 0, 1, service=Service("work", 2, compute))
            dag.add("b", 0, 0, service=Service("work", 5, compute))
            dag.add("tail", 0, 1, service=Service("copy", 8, tx, hbm_bytes=80))
            return dag.replay()

        # Both kernels become ready at 3 ns. "a" wins the tie, so the
        # independent copy can start at 5 ns while "b" is still running.
        independent = replay(None)
        self.assertEqual(independent[0], 13)
        self.assertEqual(replay(10), independent)

    def test_hybrid_ep_agrees_on_slots_then_gathers_bool_map(self):
        train = dict(world_size=16, sequence_length=132, global_batch_size=4, micro_batch_size=1,
                     pp=1, vpp=1, tp=1, cp=4, dp=4, ep=16)
        model = dict(dynamic_ep=True, hybrid_ep_metadata=True, recompute="full")
        block = build_flash_workload(dict(training=train, model=model))["blocks"][1]
        for phase in ("forward", "recompute"):
            ep = [c for c in block[phase]["comm"] if c["domain"] == "ep"]
            maximum, mapping = ep[:2]
            self.assertEqual((maximum["name"], maximum["collective"], maximum["reduction"],
                              maximum["dtype"], maximum["bytes"]),
                             ("expert.token_max", "all_reduce", "max", "int64", 8))
            self.assertEqual((mapping["name"], mapping["collective"], mapping["dtype"]),
                             ("expert.routing_map", "all_gather", "bool"))
            self.assertEqual(mapping["bytes"], 48 * 384 * 16)  # 33 rows align to 48
            self.assertEqual(traffic(mapping, 0, 16, 8), dict(nvlink=258048, nic=18432))
            self.assertEqual(traffic(maximum, 0, 16, 8), dict(nvlink=14, nic=1))
            self.assertLessEqual(mapping["before_op"], ep[2]["before_op"])
            self.assertNotIn("expert.counts", [c["name"] for c in ep])
        names = {c["name"] for c in block["backward"]["comm"]}
        self.assertFalse(names & {"expert.token_max", "expert.routing_map"})

    def test_shared_hbm_single_service_and_disjoint_ranks(self):
        dag = PipelineGraph(hbm_capacity=10)
        for rank in range(2):
            dag.add(str(rank), rank, 0,
                    service=Service("kernel", 7, (("compute", rank),), hbm_bytes=70))
        self.assertEqual(dag.replay()[0], 7)
        with self.assertRaisesRegex(ValueError, "shared_hbm"):
            hardware(dict(gpu="H200", shared_hbm=1))

    def test_pp_receive_slows_compute_and_switches_critical_path(self):
        def run(capacity):
            dag = PipelineGraph(hbm_capacity=capacity)
            ports = (("nic", 0, "tx"), ("nic", 1, "rx"))
            dag.add("a", 0, 0, service=Service("pp", 6, ports, hbm_bytes=60))
            dag.add("b", 0, 1, service=Service("pp", 2, ports, hbm_bytes=20))
            dag.add("local", 1, 0, service=Service("work", 8, (("compute", 1),), hbm_bytes=80))
            dag.add("consumer", 1, 1, ("b",), Service("tail", 3))
            dag.add("unrelated", 2, 0, service=Service("work", 14))
            ns, path, _ = dag.replay()
            return ns, [(p["id"], round(p["end_ms"]*1e6)) for p in path]

        self.assertEqual(run(None), (14, [("unrelated", 14)]))
        # At rank 1 the receive and kernel each progress at 1/2 speed.
        # 160 B / 10 B/ns = 16 ns. The producer has a separate HBM budget.
        self.assertEqual(run(10), (19, [("a", 12), ("b", 16), ("consumer", 19)]))

    def test_release_restores_solo_rate(self):
        dag = PipelineGraph(hbm_capacity=10)
        dag.add("compute", 0, 0, service=Service("work", 10, (("compute", 0),), hbm_bytes=100))
        dag.add("delay", 0, 1, service=Service("delay", 2))
        dag.add("dma", 0, 1, service=Service("copy", 3, (("pcie", 0, "h2d"),), hbm_bytes=30))
        # [0,2) solo, [2,8) shared, [8,13) solo.
        self.assertEqual(dag.replay()[0], 13)

    def test_kernel_boundary_changes_rate_without_releasing_compute_port(self):
        dag = PipelineGraph(hbm_capacity=10)
        compute = (("compute", 0),)
        sequence = Service("pair", 10, compute, hbm_bytes=50, segments=((5, 50), (5, 0)))
        dag.add("first", 0, 0, service=sequence)
        dag.add("next", 0, 1, service=Service("second", 2, compute))
        dag.add("transfer", 0, 2, service=Service("dma", 8, (("pcie", 0, "h2d"),), hbm_bytes=80))
        # The first 5 ns of work takes 10 ns under contention, the second
        # kernel ends at 15 ns, and the DMA finishes independently at 13 ns.
        ns, path, _ = dag.replay()
        self.assertEqual(ns, 17)
        self.assertEqual([point["id"] for point in path], ["first", "next"])

    def test_wave_cp_overrides_layout_and_counts_halo_endpoints(self):
        machine = services()
        halo = dict(name="window.halo", domain="cp", collective="p2p", bytes=4050, group_size=2)
        # 8-way share of 1440 Gbit/s at 90% gives 20.25 B/ns per GPU.
        ns, work, _ = machine.price("forward", halo, 0, True)
        self.assertEqual((ns, work), (200, dict(nic=4050, hbm=8100)))
        for size, hbm in ((8, 8100), (2, 4050)):
            ns, work, _ = machine.price("forward", dict(halo, cp_size=size), 0, True)
            self.assertEqual((ns, work), (10, dict(nvlink=4050, hbm=hbm)))

    def test_receive_contention_and_dependency_release(self):
        dag = PipelineGraph()
        rx = ("nic", 1, "rx")
        dag.add("sync", 1, 2, service=Service("sync", 9, (rx,)))
        dag.add("produce", 0, 0, service=Service("compute", 3))
        dag.add("send", 0, 1, ("produce",), Service("send", 7, (("nic", 0, "tx"), rx)))
        dag.add("other_direction", 1, 3, service=Service("other", 14, (("nic", 1, "tx"),)))
        dag.add("consume", 1, 0, ("send",), Service("compute", 4))
        # Ready at 3 ns, waits for receiver until 9 ns, releases consumer at 16 ns.
        ns, path, _ = dag.replay()
        self.assertEqual(ns, 20)
        self.assertEqual([item["id"] for item in path], ["sync", "send", "consume"])

    def test_absolute_catalog_validates_nested_primitive(self):
        train = dict(framework="megatron", world_size=32, pp=2, ep=16, cp=4,
                     sequence_length=256, global_batch_size=4)
        device = dict(gpu="B300", device_id="unit", software_id="unit", condition_id="unit")
        config = dict(training=train, hardware=device, model=dict(hybrid_ep_metadata=True))
        catalog = predict(config, catalog=True)["primitive_catalog"]
        for entry in catalog.values():
            validate_key(entry)
        for kind, fields in (("operator", ("shape", "inputs")), ("communication", ("bytes", "stride"))):
            entry = next(row for row in catalog.values() if row["kind"] == kind
                         and row["primitive"].get("collective") != "p2p")
            for field in fields:
                invalid = deepcopy(entry)
                del invalid["primitive"][field]
                with self.assertRaisesRegex(Disabled, "key_" + field):
                    validate_key(invalid)


if __name__ == "__main__":
    unittest.main()
