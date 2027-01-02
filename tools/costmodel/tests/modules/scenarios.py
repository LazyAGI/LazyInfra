"""Small inputs shared by the static compiler and the backend contracts."""

from costmodel import native as n
from costmodel.dsl import expand
from costmodel.ir import GradientTargets

Kind = n.ResourceKind
GEMM = "TensorCore.bf16xbf16.fp32"


def devices(domains=("a", "a"), capacities=None):
    """Fully connected cards. A reversed pair has a distinct directed bandwidth."""
    if capacities is None:
        capacities = [4096] * len(domains)
    cards = [
        n.Device(f"gpu{i}", domain, capacities[i], 1, {GEMM: 16, "CUDA.fp32": 4}, 4)
        for i, domain in enumerate(domains)
    ]
    links = [
        n.Link(src.device_id, dst.device_id, f"link{i}->{j}", 4 if i < j else 5, 0)
        for i, src in enumerate(cards)
        for j, dst in enumerate(cards)
        if i != j
    ]
    return n.HardwareModel(cards, links)


def tp_inputs(
    hardware, lengths=(4,), *, replica_local=False, width=16, row_parallel=False
):
    if row_parallel:
        layers = f"Linear<out:8,tp:column> -> Linear<out:{width},tp:row> -> f"
    else:
        layers = f"Linear<out:{width},tp:column> -> AllGather<axis:feature>"
    flow = f"flow Net [x] -> [y] {{ [x] -> {layers} -> [y] }}"
    batches = []
    for rows in lengths:
        # An explicitly assigned microbatch is already local to its DP replica.
        # A [T, H] activation keeps the token axis intact during partitioning.
        spec = (
            {"shape": [rows, 8], "batch": False}
            if replica_local
            else {"shape": [1, rows, 8]}
        )
        batches.append(n.Microbatch([rows], rows, {"x": spec}))
    workload = n.Workload("projection", batches)
    request = n.PredictRequest(
        expand(flow, {}),
        {},
        GradientTargets(targets=[]),
        [],
        workload,
        hardware,
        [],
        [],
    )
    return n.build_many(request), workload


def two_rank_step(capacity=80, *, candidate_id="dp2"):
    """FP32 X[t,2] @ W[2,2], t=1 and 2, sum loss, exchange dW, reduce and update.

    All kernels use one SM. Compute, HBM and each directed link serve four
    units/ns. Keep dX as an output. Only W and dW are overwritten in place.
    """
    resources, profiles, allocations, phases, submissions = [], [], [], [], []
    endpoints = []
    for rank, tokens in enumerate((1, 2)):
        base = len(resources)
        resources.extend(
            [
                n.Resource(f"sm{rank}", Kind.SM_SLOTS, 1),
                n.Resource(f"compute{rank}", Kind.COMPUTE, 4),
                n.Resource(f"hbm{rank}", Kind.HBM, 4),
                n.Resource(f"link{rank}->{1 - rank}", Kind.LINK, 4),
            ]
        )
        vector = 8 * tokens
        sizes = {
            "X": vector,
            "W": 16,
            "Y": vector,
            "loss": 4,
            "dY": vector,
            "dX": vector,
            "dW": 16,
            "recv": 16,
        }
        slots = {}
        for name, size in sizes.items():
            slots[name] = len(allocations)
            allocations.append(n.Allocation(rank, size, name in ("W", "dX")))

        # Name, work, reads, writes. Use separate value IDs for new versions.
        rows = [
            ("F", 8 * tokens, ("X", "W"), "Y"),
            ("L", 2 * tokens - 1, ("Y",), "loss"),
            ("G", 0, (), "dY"),
            ("dX", 8 * tokens, ("dY", "W"), "dX"),
            ("dW", 8 * tokens, ("X", "dY"), "dW"),
            ("E", 0, ("dW",), "recv"),
            ("A", 4, ("dW", "recv"), "dW"),
            ("U", 8, ("W", "dW"), "W"),
        ]
        current = {
            key: n.RankAccess(2 * slot, slot, 0, 0, sizes[key])
            for key, slot in slots.items()
        }
        for index, (name, flops, inputs, output) in enumerate(rows):
            reads = [current[key] for key in inputs]
            if output in inputs:
                slot = slots[output]
                current[output] = n.RankAccess(2 * slot + 1, slot, 1, 0, sizes[output])
            write = current[output]
            traffic = sum(access.bytes for access in reads) + write.bytes
            demands = [n.Demand(Kind.HBM, traffic)]
            ids = [base + 2]
            phase_id = len(phases)
            if name == "E":
                endpoints.append(phase_id)
                demands.append(n.Demand(Kind.LINK, 16))
                ids.append(base + 3)
            else:
                demands.append(n.Demand(Kind.SM_SLOTS, 1))
                ids.append(base)
                if flops:
                    demands.append(n.Demand(Kind.COMPUTE, flops))
                    ids.append(base + 1)
            profiles.append(n.RankWorkProfile(0, 0, demands))
            previous = [phase_id - 1] if index else []
            phases.append(
                n.RankPhase(
                    rank, f"r{rank}/{name}", phase_id, ids, previous, reads, [write]
                )
            )
            stream = 1 if name in ("E", "A") else 0
            waits = previous if name in ("E", "U") else []
            submissions.append(n.Submission(phase_id, stream, waits))

    graph = n.DistributedIR(
        candidate_id,
        "uneven",
        [n.Rank("gpu0", 80), n.Rank("gpu1", capacity)],
        resources,
        profiles,
        allocations,
        phases,
        [n.Exchange("dp", "SendRecv", endpoints)],
    )
    return n.ExecutablePlan(
        graph, f"{candidate_id}-{capacity}", "two-stream", submissions
    )


def bandwidth_pair(shared):
    """Two streams transfer 16 B each. A 1 ns compute predecessor delays the second."""
    resources = [
        n.Resource("compute", Kind.COMPUTE, 1),
        n.Resource("bus0", Kind.HBM, 8),
    ]
    if not shared:
        resources.append(n.Resource("bus1", Kind.HBM, 8))
    graph = n.DistributedIR(
        "pair",
        "overlap",
        [n.Rank("gpu0", 1024)],
        resources,
        [
            n.RankWorkProfile(0, 0, [n.Demand(Kind.HBM, 16)]),
            n.RankWorkProfile(0, 0, [n.Demand(Kind.COMPUTE, 1)]),
        ],
        phases=[
            n.RankPhase(0, "first", 0, [1]),
            n.RankPhase(0, "delay", 1, [0]),
            n.RankPhase(0, "second", 0, [1 if shared else 2], [1]),
        ],
    )
    return n.ExecutablePlan(
        graph,
        "shared" if shared else "independent",
        "two-stream",
        [n.Submission(0, 0), n.Submission(1, 1), n.Submission(2, 1)],
    )
