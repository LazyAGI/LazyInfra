"""Row-preserving vocabulary rebalancing for data-parallel head replicas."""
from ..common.contracts import check


def balance_rows(counts, size):
    """Keep local rows first, then assign excess rows to deficits in rank order."""
    check(size > 0 and not len(counts) % size, "head replica group does not divide row counts")
    targets = []
    peers = [[] for _ in counts]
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


def attach_row_costs(price, alternatives, counts):
    """Attach exact per-member compute prices to a shared launch topology."""
    for index, op in enumerate(price["ops"]):
        variants = []
        for count in counts:
            lane = alternatives[count]["ops"]
            check(len(lane) == len(price["ops"]) and lane[index]["name"] == op["name"],
                  "row counts must share a head launch graph")
            variants.append((lane[index]["flops"], lane[index]["bytes"], lane[index].get("vector_flops", 0)))
        if len(set(variants)) > 1:
            op["member_work"] = tuple(variants)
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
