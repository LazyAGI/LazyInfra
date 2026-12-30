"""Layer checkpoint recovery using BF16 roots and residual expansion operands."""
from collections import defaultdict

from ..common.contracts import require


def exponent_packet(elements):
    """Allocated packet bound for block-128 lossless exponent coding.

    Each value carries one sign/mantissa byte and three bit planes. Blocks
    have a byte anchor and an int32 end offset. Actual literal counts depend
    on tensor values and are bounded here by the reserved capacity.
    """
    groups = (elements+127)//128
    prefix = (groups*(128+48+1)+3)//4*4
    return min(2*elements, prefix+4*groups+(elements+7)//8)


def chains(graph, groups, positions, layers, limit):
    """Link only exact state-to-state residuals. A feature merge breaks the chain."""
    steps = defaultdict(list)
    for node in groups["forward"]:
        if graph.calls[node.index].op == "StreamExpand":
            steps[positions[node]["layer"]].append(node)
    result = []
    for layer in layers:
        path = steps[layer-1]
        require(path and steps[layer], "missing_stream_boundary", layer)
        root = not result or result[-1][-1]+1 != layer or len(result[-1]) == limit
        if not root:
            parent = steps[layer-2][-1]
            for key in path:
                state = graph.calls[key.index].inputs["state"]
                if state.value_id.node != parent:
                    root = True
                    break
                parent = key
        if root:
            result.append([])
        result[-1].append(layer)
    return result, steps


def recover_streams(graph, groups, positions, policy, copies, storage, written, readers, gradients, add):
    """Restore each root once, keep only explicitly retained factor packets on GPU."""
    paths, steps = chains(graph, groups, positions, policy["layers"], policy["depth"])
    calls = storage.calls
    device_pairs = policy["codec"] == "device_factors"
    wire_size = exponent_packet if policy["codec"] == "exponents" else lambda n: 2*n

    def transfer(name, size, direction):
        return dict(name=name, bytes=size, direction=direction, domain="host",
                    collective="p2p", group_size=2, stride=1)

    for member in range(copies):
        remaining = defaultdict(lambda: policy["resident"])
        for path in reversed(paths):
            parent = None
            delayed = None
            for layer in path:
                keys = steps[layer-1]
                node = keys[-1]
                producer = written[node, member]
                rank = producer[-1]
                if device_pairs:
                    anchor = steps[layer-2][-1]
                    # Refuse a feature injection or other transformation
                    # between the two saved boundaries.
                    for key in keys:
                        require(graph.calls[key.index].inputs["state"].value_id.node == anchor,
                                "nonadjacent_stream_checkpoint", key)
                        anchor = key
                    parent = written[steps[layer-2][-1], member]
                shape = graph.calls[node.index].outputs["y"].spec.shape
                rows, streams, hidden = shape
                total = 2*rows*streams*hidden
                require(storage.material[producer][2] == total, "stream_checkpoint_format", node)
                if parent is None:
                    elements = rows*streams*hidden
                    extra = 0
                    inputs = [producer]
                else:
                    elements = rows*hidden
                    extra = 4*rows*(streams+streams*streams)
                    inputs = [written[graph.calls[k.index].inputs[name].value_id.node, member]
                              for k in keys for name in ("x", "mix")]
                count = 1 if parent is None else len(keys)
                raw = count*(2*elements+extra)
                wire = count*(wire_size(elements)+extra)
                resident = device_pairs or parent is not None and remaining[rank] >= raw
                save_ops, load_ops = [], []
                if device_pairs:
                    # The anchor and compact BF16 projection outputs stay
                    # live. Materialize only the FP32 post and mixer slices.
                    raw = count*extra
                    save_ops.append(dict(name="checkpoint.factors", shape=(raw//4,), dtype="fp32",
                                         flops=0, bytes=2*raw))
                elif resident:
                    remaining[rank] -= raw
                    save_ops.append(dict(name="checkpoint.retain", shape=(raw,), dtype="fp32",
                                         flops=0, bytes=2*raw))
                else:
                    if wire < raw:
                        save_ops.append(dict(name="checkpoint.encode", shape=(elements,), dtype="fp32",
                                             bytes=raw+wire, flops=0))
                    save_ops.append(transfer("checkpoint.save", wire, "D2H"))
                    load_ops.append(transfer("checkpoint.restore", wire, "H2D"))
                    if wire < raw:
                        load_ops.append(dict(name="checkpoint.decode", shape=(elements,), dtype="fp32",
                                             bytes=wire+raw, flops=0))
                if parent is not None:
                    for _ in keys:
                        load_ops.append(dict(name="checkpoint.expand", shape=shape, dtype="fp32",
                                             bytes=2*total+2*elements+extra,
                                             flops=rows*streams*hidden*(2*streams+1)))
                saved = add(node, rank, [producer, *inputs], save_ops)
                # The input hook runs on the producer stream. All consumers
                # of this boundary follow its pack/copy, even when the first
                # backwards consumer is far away in the topological order.
                for consumer in readers[rank, layer, "forward"]:
                    if producer in calls[consumer].uses:
                        calls[consumer].uses.add(saved)
                for value in inputs:
                    storage.read(value, (saved, 0))
                deps = [saved]
                if parent is not None:
                    deps.append(parent)
                if parent is None or device_pairs:
                    # The next higher backward region requests the checkpoint.
                    deps.extend(gradients[rank, path[-1]+1][-1:])
                restore = add(node, rank, deps, load_ops, purpose="replay")
                if device_pairs:
                    storage.read(parent, (restore, 0))
                    for index, feature in enumerate(inputs[::2]):
                        storage.read(feature, (restore, index))
                if delayed is not None:
                    delayed.add((restore, len(load_ops)-len(keys)))
                if resident:
                    storage.add((saved, 0), "activation", raw, [(restore, len(load_ops)-1)])
                else:
                    storage.add((saved, len(save_ops)-1), "host", wire, None)
                    if wire < raw:
                        storage.add((saved, 0), "workspace", wire, [(saved, 1)])
                        storage.add((restore, 0), "workspace", wire, [(restore, 1)])
                    if parent is not None:
                        storage.add((restore, int(wire < raw)), "workspace", raw, [(restore, len(load_ops)-1)])
                # Forward consumers keep the original state. Redirect the
                # actual replay and gradient reads to the recovered allocation.
                uses = storage.values[producer]
                delayed = {(key, i) for key, i in uses if calls[key].phase == "backward"
                           or calls[key].kernel["purpose"] == "replay"}
                uses.difference_update(delayed)
                for key, _ in delayed:
                    calls[key].uses.add(restore)
                storage.add((restore, len(load_ops)-1), "replay", total, delayed)
                if parent is not None and len(keys)>1:
                    storage.add((restore, len(load_ops)-len(keys)), "workspace", total, [(restore, len(load_ops)-1)])
                parent = restore
