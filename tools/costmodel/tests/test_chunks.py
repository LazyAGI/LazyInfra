from dataclasses import replace
import unittest

from costmodel.hardware.hardware import HardwareModel
from costmodel.planning.patterns import dispatch, window_exchange
from costmodel.prediction import CostModel
from tests.test_traffic import f5, two_devices


def pipeline(buffers=2, publish=True, packet=6, halo=0, shared=False, reduce=False, choice=None, tp=False):
    env = f5()
    model = CostModel()
    bundle = model.load(dict(kind='projection', layers=[dict(width=3), dict(width=5)]), loss='sum')
    del env['task']['model']
    hw, catalog = env['hardware'], env['catalogs']
    devices = hw['devices']
    devices[0]['capabilities'].update(streams=dict(compute=1, p2p=1), queue_depth=96,
                                      stream_kinds=dict(compute=['compute', 'control', 'collective']))
    two_devices(env, bandwidth=.002, latency=0)
    if shared:
        devices[1]['hbm'] = dict(read=32, write=32, shared=True, capacity=.002)
    if choice == 'mixed':
        hw['links'].append(dict(hw['links'][0], port='c', peer='d', bandwidth=.004))
    for kernel in tuple(catalog['kernels']):
        kernel['control'] = True
        if kernel['op'] == 'Linear' or (reduce and kernel['op'] == 'LinearDW'):
            kernel['match'] = dict(device='g0')
            resource, amount, peak = ('g1.hbm', 10, .002) if shared else ('g1.BF16', 30, 1000)
            stage = dict(totals={resource: amount}, peaks={resource: peak}, effective={resource: amount/5000})
            chunk = dict(kernel, id='chunk-' + kernel['op'], control=False, row_block=1,
                         halo=dict(x=halo), match=dict(device='g1'), stages=[stage])
            if kernel['op'] == 'LinearDW':
                add = dict(key=dict(device='g1'), totals={'g1.FP32': 15},
                           peaks={'g1.FP32': 20}, effective={'g1.FP32': 1})
                chunk['merge'] = dict(dtype='FP32', stages=[add])
            catalog['kernels'].append(chunk)
    service = dict(key=dict(device='g0', transport='dma'), discrete=dict(engines='D2H'),
                   resources=['wire'], peaks=HardwareModel.build(hw).capacities)
    catalog['exchanges'] = [dict(id='copy', version=1, service=service, block_bytes=packet,
                                  publish=publish, buffers=buffers)]
    catalog['performance'] = dict(version='v1', mode='theory')
    train = dict(P=2, domains=[[0], [1]])
    if tp:
        catalog['layouts'].append(dict(id='sp', op='Linear', version=1, sp=True, axes=[]))
        train = dict(T=2, domains=[[0, 1]], layouts={'projection.0.Linear': ('sp', 1),
                                                   'projection.1.Linear': ('local-Linear', 1)})
    if choice == 'mixed':
        train['algorithms'] = {'AllReduce': ('mix', 1), '*': ('copy', 1)}
        grid = dict(blocks=3, sm=2, registers=8, threads=32, launch_ns=19)
        kernel = dict(service, key=dict(device='g0', transport='kernel'), discrete=grid)
        phases = [dict(block_bytes=1, channels=2, path={'0>1':'a>b', '1>0':'b>a'}, service=kernel),
                  dict(block_bytes=2, channels=1, path={'0>1':'c>d', '1>0':'d>c'}, service=service)]
        catalog['exchanges'].append(dict(id='mix', version=1, kinds=['AllReduce'], phases=phases))
    elif choice:
        catalog['exchanges'] = []
        train['algorithms'] = {'*': (choice, 1)}
        for name, size, blocks, sm, width in (('tiny', 3, 1, 1, 1), ('large', 6, 3, 2, 2)):
            grid = dict(blocks=blocks, sm=sm, registers=8, threads=32, launch_ns=19)
            kernel = dict(service, key=dict(device='g0', transport='kernel'), discrete=grid)
            catalog['exchanges'].append(dict(id=name, version=1, service=kernel, block_bytes=size,
                                              header=1, channels=width, publish=True, buffers=4))
    return model.predict(bundle, train, env, dict(allow_static=True, window='drain', budget=dict(candidates=1)))


class RouteTests(unittest.TestCase):
    def test_supervised_work_uses_label_positions(self):
        from tests.test_operator_reuse import ModelCase

        case = ModelCase()
        case.setUp()
        bundle = case.model.load("F5")
        task = case.captured(bundle, pair=True)
        case.register("Segment", "InverseSegment")
        kernels = case.env["catalogs"]["kernels"]
        for kernel in kernels[-2:]:
            kernel["stages"] = kernels[0]["stages"]
        packs = task["load"]["sequences"][0]["updates"][0]["packs"]
        packs.append(dict(packs[0], sample="other", labels=[[0, 1, 1], [1, 3, 0]]))
        policy = dict(window="drain", budget=dict(candidates=1), allow_static=True)
        result = case.model.predict(bundle, dict(D=2), case.env, policy)
        self.assertEqual(result.status, "ESTIMATED")
        base = result.plan.base
        self.assertEqual(case.model.replay(result.prepared, base, result.plan.schedule), result.evaluation)
        for rank, labels in enumerate((2, 1)):
            costs = {k.operation: v.cost for k, v in base.instructions.items() if k.rank == rank}
            self.assertEqual(costs["Segment"].effectiveWork.counts["read_rows"], labels)
            self.assertEqual(costs["Loss"].effectiveWork.counts["weight"], labels)
            self.assertEqual(costs["LossGrad"].executedWork.counts["weighted_grad"], labels * 5)
            self.assertEqual(costs["InverseSegment"].executedWork.counts["map"], labels)
            for op, rows in (("Segment", labels), ("LossGrad", labels), ("InverseSegment", 2)):
                port, = costs[op].outputs.values()
                self.assertEqual(port.shape, (rows, 5))

    def routed(self, waves, ids):
        from tests.test_operator_reuse import ModelCase

        case = ModelCase()
        case.setUp()
        bundle = case.model.load("routed-rows")
        task = case.captured(bundle, pair=True)
        load = task["load"]
        task["global_batch"] = 2 * waves
        size = task["length"] = load["length"] = len(ids) // task["global_batch"]
        pack = dict(capacity=size, documents=[[0, size]], labels=[[0, 1, 1]])
        load["sequences"] = [dict(updates=[dict(packs=[pack] * task["global_batch"])])]
        load["layers"] = [0]
        load["routing"] = dict(mode="actual", rows=[dict(experts=[i], gates=[1], valid=True) for i in ids])
        return case, bundle

    def test_composed_dispatch(self):
        ids = [1] * 4 + [0] * 4
        case, bundle = self.routed(1, ids)
        config = dict(D=2, E=2, expert_map={0: ((0,), (1,))})
        window = window_exchange([(0, 8)], [0] * 4 + [1] * 4, 2, 16)
        slots = [(row, 0, row // 4, expert, expert) for row, expert in enumerate(ids)]
        route = dispatch((0, 1), slots, 16, prefix=(0, 0, 0))
        for patterns in ((window,), (route, window, route)):
            base = case.checked_prediction(bundle, patterns=patterns, **config).plan.base
            calls = [(c.request.purpose, sum(m.payload for m in c.messages)) for c in base.exchanges.calls]
            self.assertCountEqual([item for item in calls if item[0] not in ("Publish", "NormOverflow")],
                                  [("window", 16), ("dKV", 16), ("dispatch", 128), ("y", 128),
                                   ("dy", 128), ("dx", 128)])
        for invalid in (replace(route, statistics={}), replace(route, inverse={}), dispatch((0, 1), slots, 4)):
            result = case.model.predict(bundle, dict(config, patterns=(window, invalid)), case.env,
                                        dict(window="drain", budget=dict(candidates=1)))
            self.assertEqual((result.status, result.reason), ("REJECTED", "dispatch_layout"))

    def test_local_work_by_wave_and_expert_replica(self):
        for waves in (1, 2):
            case, bundle = self.routed(waves, [0] * 4 + [1] * 4)
            for placement in (((0, 1),), ((0,), (1,))):
                base = case.checked_prediction(bundle, D=2, M=waves, E=len(placement),
                                               expert_map={0: placement}).plan.base
                local = 4 // waves
                checked = 0
                for key, call in base.instructions.items():
                    if key.operation == "aten.new_zeros.default":
                        counts = {"fill": local * 8}
                    elif key.operation == "aten.sum.default":
                        counts = {"add": local * 8 - 1}
                    elif key.operation == "aten.index_add.default":
                        counts = {"scatter": local * 8, "add": local * 8}
                    elif key.operation in ("aten.relu.default", "aten.threshold_backward.default"):
                        rows = local if len(placement) == 1 or waves == 1 else 4 * (call.wave == key.rank)
                        self.assertEqual([o.shape for o in call.cost.outputs.values()], [(rows, 8)])
                        kind = "max" if key.operation == "aten.relu.default" else "select"
                        counts = {kind: rows * 8}
                    else:
                        continue
                    self.assertEqual(call.cost.effectiveWork.counts, counts)
                    checked += 1
                self.assertEqual(checked, 14 * waves)

    def test_remote_returns_precede_readers_on_mixed_ranks(self):
        ids = [0, 1, 1, 1, 0, 0, 0, 1]
        case, bundle = self.routed(1, ids)
        slots = [(row, 0, row // 4, expert, expert) for row, expert in enumerate(ids)]
        for owner, role, reader in (("source", "dy", "aten.expand.default"),
                                    ("destination", "z", "aten.sum.default")):
            pattern = dispatch((0, 1), slots, 16, weighted=owner)
            result = case.checked_prediction(bundle, D=2, E=2, patterns=(pattern,))
            trace, = result.evaluation.records
            instructions = result.plan.base.instructions
            starts, ends = ({e.instance.instruction: e.time_ns for e in trace.select(kind)}
                            for kind in ("start", "finish"))
            for rank in (0, 1):
                done, = [k for k, t in instructions.items() if k.rank == rank and k.purpose == "complete"
                         and t.attrs.get("position", (None,))[-1] == role]
                consumer, = [k for k, t in instructions.items() if k.rank == rank and k.operation == reader
                             and done in {s.instruction for s in t.requires}]
                self.assertGreaterEqual(starts[consumer], ends[done])


class ChunkTests(unittest.TestCase):
    def run_window(self, **options):
        result = pipeline(**options)
        self.assertEqual(result.status, 'ESTIMATED', getattr(result, 'reason', ''))
        record, = result.evaluation.records
        self.assertEqual(record.status, 'COMPLETE', record.failure)
        self.base = result.plan.base
        self.exchange, = [e for e in self.base.exchanges.calls if e.request.attributes.get('port') == 'x']
        starts, ends = ({e.instance.instruction: e.time_ns for e in record.select(kind)}
                        for kind in ('start', 'finish'))
        channels = [result.plan.channels[m.key] for m in self.exchange.messages]
        origin = starts[channels[0].send]
        transfers = [(starts[c.send]-origin, ends[c.receive]-origin) for c in channels]
        blocks = sorted((k for k in starts if k.purpose == 'block' and k.stage == 'forward'),
                        key=lambda k: k.block)
        return transfers, [(starts[k]-origin, ends[k]-origin) for k in blocks]

    def test_overlap(self):
        both = [(0, 3000), (3000, 6000)]
        serial = [(6000, 11000), (11000, 16000)]
        self.assertEqual(self.run_window(), (both, [(3000, 8000), (8000, 13000)]))
        self.assertEqual(self.run_window(buffers=1),
                         ([(0, 3000), (8000, 11000)], [(3000, 8000), (11000, 16000)]))
        for options in (dict(publish=False),dict(halo=1)):
            transfers,blocks = self.run_window(**options)
            self.assertEqual((transfers,sorted(blocks)),(both,serial))
        self.assertEqual(self.run_window(shared=True)[0][1], (3000, 9000))

    def test_intersections(self):
        self.assertEqual(self.run_window(packet=5), ([(0, 2500), (2500, 5000), (10000, 11000)],
                                                   [(5000, 10000), (11000, 16000)]))
        exchange = self.exchange
        value, = exchange.request.outputs
        reordered = replace(exchange, messages=exchange.messages[::-1])
        self.assertCountEqual(reordered.regions(value), exchange.regions(value))
        self.assertFalse(replace(exchange, messages=exchange.messages[:-1]).regions(value))
        self.assertEqual(self.run_window(packet=5, buffers=1)[1][0], (6000, 11000))

    def test_reduction(self):
        self.run_window(buffers=1, reduce=True)
        merge, = [t for t in self.base.instructions.values() if 'reduction_order' in t.attrs]
        self.assertEqual(merge.attrs['reduction_order'], ('partial0', 'partial1'))
        self.assertEqual(merge.cost.executedWork.counts['add'], 15)
        self.assertEqual(merge.cost.requested, 2*60 + 30)
        self.assertEqual({p.dtype for p in merge.cost.inputs.values()}, {'FP32'})
        self.assertEqual({k.block for k in merge.predecessors}, {0, 1})

    def test_mixed_collective(self):
        result = pipeline(choice='mixed')
        record, = result.evaluation.records
        base = result.plan.base
        calls = [c for c in base.exchanges.calls if c.request.purpose == 'NormOverflow']
        first, second = calls
        self.assertEqual(first.request.attributes['logical_position'], second.request.position)
        self.assertEqual([m.payload for m in second.messages], [2, 1, 2])
        self.assertEqual([{m.key.channel for m in c.messages} for c in calls], [{0, 1}, {0}])
        self.assertEqual([{m.path[0] for m in c.messages} for c in calls], [{'a>b','b>a'}, {'c>d','d>c'}])
        def events(kind):
            return [e for e in record.select(kind)
                    if base.instructions[e.instance.instruction].attrs.get('group') == first.request.group]
        self.assertEqual([e.detail['profile'].key['transport'] for e in events('service')],
                         ['kernel']*5 + ['dma']*3)
        start, middle = (e.time_ns for e in events('lease'))
        # Full-duplex endpoints allow simultaneous packets on opposite links.
        self.assertEqual(middle-start, 19+3*500)
        self.assertEqual([e.time_ns for e in events('release_lease')], [middle, middle+3*250])
        buffers = [o for o in base.storage.objects.values() if o.category == 'handoff']
        self.assertCountEqual([o.size for o in buffers], [1, 2, 3])
        for item in buffers:
            self.assertEqual([base.instructions[k].attrs['serial'] for k in item.release], [0, 1, 1])
            self.assertEqual([a.mode for k in item.release for a in base.storage.accesses.get(k, ())
                              if a.storage == item.id], ['write', 'read'])
        self.assertFalse(record.boundaries[-1].state['held'])

    def test_rank_order_and_variants(self):
        result = pipeline(tp=True)
        record, = result.evaluation.records
        issued = [e.instance.instruction.block for e in record.select('start')
                  if e.instance.instruction.purpose == 'block']
        lock = result.plan.schedule
        expected = [k.block for stream in lock.streams.values() for k in stream if k.purpose=='block']
        self.assertEqual(sorted(issued),[0,1])
        self.assertEqual(issued,expected)
        for choice, channels, grid, packets in (('tiny', 1, (1, 1), 32), ('large', 2, (3, 2), 20)):
            result = pipeline(choice=choice)
            record, = result.evaluation.records
            self.assertEqual(record.status, 'COMPLETE', record.failure)
            messages = result.plan.messages
            ports = {c.request.attributes.get('port') for c in result.plan.base.exchanges.calls}
            self.assertFalse(ports & {'labels', 'weights', 'upstream'})
            # Activations and dX, two parameter gradients, norm/overflow and two ready signals.
            payload = 2 * 12 + 18 + 30 + 10 + 2 + 2
            self.assertEqual((len(messages), sum(m.wire for m in messages.values())), (packets, payload + packets))
            self.assertEqual({k.channel for k in messages}, set(range(channels)))
            self.assertEqual({(e.detail['ctas'], e.detail['sms']) for e in record.select('residency')}, {grid})
            self.assertEqual((len(record.select('lease')), len(record.select('release_lease'))), (8, 8))
