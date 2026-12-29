"""Place complete, independently normalized dense matrices on FSDP owners."""
from dataclasses import dataclass
from itertools import zip_longest
from math import prod

from ..common.contracts import check


@dataclass(frozen=True)
class Matrix:
    key: object
    role: str
    rows: int
    columns: int
    blocks: int
    tensor: bool

    @property
    def geometry(self):
        return sorted((self.rows//self.blocks, self.columns))

    @property
    def cost(self):
        small, large = self.geometry
        return self.blocks*small*small*(2*large+small)


def distribute(matrices, size):
    """Largest first. Equal loads and equal costs retain stable rank and input order."""
    loads = [0]*size
    owners = {}
    for m in sorted(matrices, key=lambda x: -x.cost):
        rank = min(range(size), key=loads.__getitem__)
        owners[m.key] = rank
        loads[rank] += m.cost
    assigned = [[] for _ in loads]
    counts = [[0]*size for _ in loads]
    for m in matrices:
        owner = owners[m.key]
        assigned[owner].append(m)
        extent = (m.rows+size-1)//size
        for rank, row in enumerate(counts):
            rows = min(extent, max(0, m.rows-rank*extent))
            row[owner] += rows*m.columns
    return assigned, counts


def _links(counts, replicas, node):
    size = len(counts)
    links = []
    for rank in range(replicas):
        start, source = divmod(rank, size)
        amounts = [0, 0, 0, 0, counts[source][source]]
        for peer, sent in enumerate(counts[source]):
            if peer == source:
                continue
            i = 0 if (start*size+peer)//node == rank//node else 2
            amounts[i] += sent
            amounts[i+1] += counts[peer][source]
        links.append(tuple(amounts))
    return tuple(links)


def _iterations(group, iterations):
    """Match the five dependent operations of each Newton–Schulz iteration.

    Each projection block uses the same shape and repeats the same work.
    Residual vector arithmetic stays FP32 even when the three products use
    nine BF16 tensor-core products. A vacant owner slot has zero service.
    """
    inputs = []
    for m in group:
        if not m:
            inputs.append((0, 0, 0, 0, False))
            continue
        a, b = m.geometry
        inputs.append((m.rows*m.columns, m.blocks*a*a, a, b, m.tensor))

    def operation(label, fn, matrix=False):
        work = []
        for n, square, a, b, tensor in inputs:
            flops, count = fn(n, square, a, b)
            if matrix and not tensor:
                work.append((0, 4*count, flops))
            else:
                work.append((flops*(9 if matrix else 1), 4*count, 0))
        return label, "bf16" if matrix else "fp32", tuple(work)

    yield operation("normalize", lambda n, g, a, b: (3*n, 3*n))
    steps = (
        operation("gram", lambda n, g, a, b: (2*g*b, 2*n+g), True),
        operation("gram_square", lambda n, g, a, b: (2*g*a, 3*g), True),
        operation("polynomial", lambda n, g, a, b: (3*g, 7*g)),
        operation("left", lambda n, g, a, b: (2*g*b, g+2*n), True),
        operation("combine", lambda n, g, a, b: (2*n, 5*n)))
    for _ in range(iterations):
        yield from steps
    yield operation("scale", lambda n, g, a, b: (n, 4*n))


def dense_packet(prices, weights, policy, replicas, node, grad_width):
    """Collect sharded updates, issue the owned matrices and invert the same exchange."""
    size = policy["fsdp"]
    layout = policy["dense_muon_owners"]
    weights.sort(key=lambda item: item[0].index)
    matrices = []
    for key, role, shape in weights:
        # Logical Linear uses [in, out]. Grouped projection matrices are
        # concatenated on the output axis for their original row sharding.
        blocks = prod(shape[:-2])
        rows, columns = blocks*shape[-1], shape[-2]
        config = layout.get(role, {})
        blocks = config.get("blocks", blocks)
        check(rows % blocks == 0, "dense Muon row blocks must divide output channels")
        matrices.append(Matrix(key, role, rows, columns, blocks, config.get("compute") == "bf16x9"))
    assigned, counts = distribute(matrices, size)
    links = _links(counts, replicas, node)
    send = list(map(sum, counts))
    receive = list(map(sum, zip(*counts)))
    ops = []
    spans = []

    def emit(label, dtype, work):
        ops.append(dict(name="dense.muon."+label, dtype=dtype, shape=(size,), flops=work[0][0],
                        bytes=work[0][1], member_work=work*(replicas//size)))

    def vector(label, elements, flops, traffic):
        emit(label, "fp32", tuple((n*flops, n*traffic, 0) for n in elements))

    def exchange(label, endpoints):
        ops.append(dict(name="dense.muon."+label, collective="all_to_all", domain="dp",
                        group_size=size, stride=1, bytes=4*max(send), row_width=4,
                        member_links=endpoints, timing="after"))

    def workspace(first, last, sizes):
        ops[first]["member_workspace"] = tuple(sizes)*(replicas//size)
        spans.append(("workspace", max(sizes), first, last))

    ops.append(dict(name="dense.muon.presence", collective="all_reduce", domain="dp", bytes=4*len(weights),
                    group_size=size, stride=1))
    # With BF16 state, form FP32 momentum, store and reload the rounded
    # momentum, then combine with the gradient before concatenation.
    vector("momentum", send, 6, 32+2*grad_width)
    vector("pack", send, 0, 8)
    exchange("assemble", links)
    vector("unpack", receive, 0, 8)
    for group in zip_longest(*assigned):
        begin = len(ops)
        for fields in _iterations(group, policy["muon_steps"]):
            emit(*fields)
        # Iterate projection blocks serially; only one Gram scratch set is live.
        sizes = [4*(3*m.geometry[0]**2 + 3*prod(m.geometry)) if m else 0 for m in group]
        workspace(begin, len(ops)-1, sizes)
    restore = len(ops)
    vector("pack_return", receive, 0, 8)
    exchange("scatter", tuple((b, a, d, c, e) for a, b, c, d, e in links))
    vector("restore", send, 0, 8)
    vector("apply", send, 3, 14)
    workspace(1, 2, [4*n for n in send])
    workspace(2, restore+1, [4*n for n in send])
    workspace(3, restore+1, [4*n for n in receive])
    workspace(4, restore, [4*n for n in receive])
    workspace(restore, restore+1, [4*n for n in receive])
    workspace(restore+1, restore+2, [4*n for n in send])
    workspace(restore+2, restore+3, [4*n for n in send])
    anchor = matrices[0].key
    prices[anchor] = dict(ops=ops, spans=spans, matrices=[], member_prices=True,
                          audit=dict(name="dense.muon", phase="optimizer", owner_count=size,
                                     owned=[[m.key.index for m in group] for group in assigned],
                                     elements=sum(send), partitions=counts))
    for m in matrices[1:]:
        prices[m.key] = dict(ops=[], fused_into=anchor)
    return anchor
