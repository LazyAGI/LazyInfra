"""Row-preserving vocabulary rebalancing for data-parallel head replicas."""
from ..common.contracts import check


def balance_rows(counts, size, *, redistribute=True):
    """Resolve projected rows and peers for a local or redistributed head.

    A local compact projection uses one ignored position on empty ranks
    so every participant still runs the weight gather and gradient sync.
    """
    check(size > 0 and not len(counts) % size, "head replica group does not divide row counts")
    peers = [[] for _ in counts]
    if not redistribute:
        return [max(1, n) for n in counts], peers
    targets = []
    for start in range(0, len(counts), size):
        group = counts[start:start+size]
        if max(group)-min(group) <= 1:
            targets.extend(group)
            continue
        average, extra = divmod(sum(group), size)
        targets.extend(average + int(i < extra) for i in range(size))
        donors = []
        receivers = []
        for rank in range(start, start+size):
            excess = counts[rank]-targets[rank]
            if excess:
                (donors if excess > 0 else receivers).append([rank, abs(excess)])
        receivers.reverse()
        for donor, available in donors:
            while available:
                dest, needed = receivers[-1]
                number = min(available, needed)
                peers[donor].append((dest, number))
                peers[dest].append((donor, -number))
                available -= number
                receivers[-1][1] -= number
                if needed == number:
                    receivers.pop()
        check(not receivers, "unmatched vocabulary rows")
    return targets, peers


def endpoint_rows(counts, targets, peers, node):
    """Return intra- and inter-node transmit/receive counts plus local copies."""
    result = []
    for rank, links in enumerate(peers):
        totals = [0, 0, 0, 0, min(counts[rank], targets[rank])]
        for peer, rows in links:
            remote = rank//node != peer//node
            totals[2*remote + (rows < 0)] += abs(rows)
        result.append(tuple(totals))
    return result


def head_geometry(caps, phase, inputs, shape, cost, extra, old, rows):
    """Resize only supervised row axes. All hidden and vocabulary widths are fixed."""
    if caps["head"]:
        for name, operand in inputs.items():
            if name != "w":
                inputs[name] = dict(operand, shape=(rows, *operand["shape"][1:]))
        if phase != "dw":
            shape = (rows, *shape[1:])
        cost = cost//old * rows
    elif caps["ce"]:
        for name, operand in inputs.items():
            if operand["shape"]:
                inputs[name] = dict(operand, shape=(rows, *operand["shape"][1:]))
        if shape:
            shape = (rows, *shape[1:])
        # Loss includes a single reduction over rows in forward.
        tail = int(phase == "forward")
        cost = (cost+tail)//old*rows-tail
        extra = extra//old*rows
    return shape, cost, extra


def _log_softmax(rows, columns, cache, forward):
    """Large-row ATen CUDA path. Each CTA traverses one contiguous row.

    Forward reads logits for max, exp-sum and normalization. Backward
    reduces dlogp, then reads dlogp and logp to produce dlogits. Model
    repeated scans as cyclic LRU over concurrently resident rows.
    """
    sms, capacity = cache
    threads = 1024 if forward else 512
    rereads = 2 if forward else 1
    row_bytes = 4 * columns
    # Two full warps-of-warps per SM in the 1024-thread path. Limit
    # residency by threads, assuming 32 registers per CUDA thread.
    resident = sms * (2048 // threads)
    waves, tail = divmod(rows, resident)
    misses = waves * resident if resident * row_bytes > capacity else 0
    if tail * row_bytes > capacity:
        misses += tail
    return dict(dtype="fp32", shape=(rows, columns), scalar_issue=True,
                parallel_ctas=rows, cta_threads=threads, l2_bytes=4*rows*row_bytes,
                bytes=((4-rereads)*rows + rereads*misses)*row_bytes,
                flops=rows*((6 if forward else 4)*columns-1))


def bounded_loss(price, rows, maximum, policy, phase):
    """FP32 log-softmax + NLL with separate limits on logits and dlogp.

    A joint head streams both derivatives inside each projection tile.
    With a standalone loss only the dense NLL gradient is tiled. Logits
    and logp coexist in forward; logp takes their place in backward.
    """
    audit = price["audit"]
    limit = policy["ce_chunk_rows"]
    joint = policy["joint_ce"]
    columns, rem = divmod(audit["inputs"]["x"]["source_bytes"], 4*rows)
    check(not rem and columns and len(price["ops"]) == 1 and not price["spans"],
          "bounded log-softmax needs native FP32 logits and gradients")
    forward = phase == "forward"
    ops = []

    def nll(count):
        # FP32 selected score/gradient and an int64 target per row.
        name = "loss.nll" if forward else "loss.nll_grad"
        return dict(name=name, dtype="fp32", shape=(count,), flops=count,
                    bytes=12*count+(4*count if joint else 4*int(count > 0)))

    for start in range(0, maximum, limit):
        count = max(0, min(limit, rows-start))
        if not forward:
            # ATen zeroes the entire tile before scattering one entry per row.
            ops.append(dict(name="loss.clear", dtype="fp32", shape=(count, columns),
                            flops=0, bytes=4*count*columns))
            ops.append(nll(count))
        ops.append(dict(name=audit["name"], **_log_softmax(count, columns, policy["ce_cache"], forward)))
        if forward and joint:
            ops.append(nll(count))
            # Copy detached losses to the home-order vector and sum for backward.
            ops.append(dict(name="loss.rows", dtype="fp32", shape=(count,),
                            flops=max(0, count-1), bytes=12*count+4*int(count > 0)))
    if forward and not joint:
        ops.append(nll(rows))
    tile = min(rows, limit)*4*columns
    scratch = (tile if joint else rows*4*columns) if forward else tile*(1+int(joint))
    last = len(ops)-1
    for reads in price["input_reads"].values():
        reads[:] = [last]
    price.update(ops=ops, write_index=last if forward else 0,
                 spans=[("workspace", scratch, 0, last)], workspace_bytes=scratch)
    audit.update(bytes=sum(op["bytes"] for op in ops), flops=sum(op["flops"] for op in ops),
                 workspace_bytes=scratch, ce_chunks=(rows+limit-1)//limit)


def attach_row_costs(price, alternatives, counts):
    """Attach exact per-member compute prices to a shared launch topology."""
    for index, op in enumerate(price["ops"]):
        variants = []
        for count in counts:
            lane = alternatives[count]["ops"]
            check(len(lane) == len(price["ops"]) and lane[index]["name"] == op["name"],
                  "row counts must share a head launch graph")
            variants.append((lane[index]["flops"], lane[index]["bytes"], lane[index].get("vector_flops", 0)))
        varies = len(set(variants)) > 1
        for name, field in (("l2_bytes", "member_l2"), ("parallel_ctas", "member_ctas"),
                            ("gemm_grid", "member_grid"), ("shape", "member_shape"),
                            ("scan_bytes", "member_scan"), ("useful_flops", "member_useful")):
            if name in op:
                values = tuple(alternatives[count]["ops"][index][name] for count in counts)
                if values.count(values[0]) != len(values):
                    op[field] = values
                    varies = True
        if varies:
            op["member_work"] = tuple(variants)
    for i, (kind, _, first, _) in enumerate(price.get("spans", ())):
        if kind == "workspace":
            sizes = tuple(alternatives[count]["spans"][i][1] for count in counts)
            if len(set(sizes)) > 1:
                price["ops"][first]["member_workspace"] = sizes
    if price.get("material_bytes"):
        volumes = tuple(alternatives[count]["material_bytes"] for count in counts)
        if len(set(volumes)) > 1:
            price["member_material"] = volumes


def select_rows(price, counts, targets, hidden, forward, local, width):
    """Index-select before exchange. The backward restores rows and zero-fills dX."""
    op = price["ops"][price["compute_index"]]
    work = []
    for rows in counts:
        # Read and write selected vectors, plus the int64 index. A full
        # precision conversion precedes selection and follows restoration.
        volume = rows*(2*width*hidden+8)
        if width != 2:
            volume += (2+width)*local*hidden
        if not forward:
            volume += width*local*hidden
        work.append((rows, volume, 0))
    op.update(member_work=tuple(work))
    if forward:
        price["member_material"] = tuple(width*n*hidden for n in targets)


def member_costs(price, member, stride, template):
    """Resolve a single member or retain its independent per-copy costs."""
    ops = list(price["ops"])
    for index, op in enumerate(ops):
        if op.get("member_links"):
            ops[index] = member_exchange(op, member, stride, template)
        if work := op.get("member_work"):
            flops, volume, vector = work[member]
            ops[index] = dict(op, flops=flops, bytes=volume, vector_flops=vector)
            if template:
                ops[index]["replica_work"] = work[member::stride]
            if traffic := op.get("member_l2"):
                ops[index]["l2_bytes"] = traffic[member]
                if template:
                    ops[index]["replica_l2"] = traffic[member::stride]
            if ctas := op.get("member_ctas"):
                # Zero-work padding is a dependency token in a ragged batch.
                ops[index]["parallel_ctas"] = max(1, ctas[member])
                if template:
                    ops[index]["replica_ctas"] = ctas[member::stride]
            if grids := op.get("member_grid"):
                ops[index]["gemm_grid"] = grids[member]
                if template:
                    ops[index]["replica_grid"] = grids[member::stride]
            for field, values in (("shape", "member_shape"), ("scan_bytes", "member_scan"),
                                  ("useful_flops", "member_useful")):
                if choices := op.get(values):
                    ops[index][field] = choices[member]
    result = dict(price, ops=ops)
    if spans := price.get("spans"):
        result["spans"] = list(spans)
        for i, (kind, _, first, last) in enumerate(spans):
            if sizes := ops[first].get("member_workspace"):
                size = sizes[member]
                if template:
                    sizes = sizes[member::stride]
                    size = max(sizes)
                    ops[first] = dict(ops[first], replica_workspace=sizes)
                result["spans"][i] = kind, size, first, last
    if sizes := price.get("member_material"):
        result["material_bytes"] = sizes[member]
        if template:
            sizes = sizes[member::stride]
            i = price["write_index"]
            ops[i] = dict(ops[i], replica_material=sizes)
            result["material_bytes"] = max(sizes)
    return result


def member_exchange(move, member, stride, template):
    traffic = move.get("member_links")
    if not traffic:
        return move
    width = move["row_width"]
    entries = traffic[member::stride] if template else (traffic[member],)
    packets = [tuple(n*width for n in entry) for entry in entries]
    # Even on a rank with no remote edges, all_to_all_single copies the
    # diagonal block into the receive buffer and joins the collective.
    # Keep the transient, unbalanced selection separate from the balanced
    # activation. In reverse mode the transient is the receive buffer.
    side = 1 if move["timing"] == "before" else 0
    temporary = tuple(p[side]+p[side+2]+p[4] for p in packets)
    result = dict(move, endpoint_bytes=packets[0], exchange_scratch=max(temporary), collective_plan=move)
    del result["member_links"]
    if template:
        result.update(replica_endpoints=packets, replica_workspace=temporary,
                      replica_work=tuple((0, sum(p), 0) for p in packets))
    return result
