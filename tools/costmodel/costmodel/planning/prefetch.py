"""Framework weight traffic. No weight values are read by the planner."""

from collections import defaultdict

from ..common.contracts import check


def delta_packet(size, layer, changes):
    """Return the per-owner maximum, padded stride and full-packet fallback.

    Each changed byte travels with its int32 offset. Owners exchange equal
    strides after a group maximum; no payload is sent for an unchanged bank.
    When only a sample is available use the same estimated fraction on each
    owner. This omits skew. A caller with per-layer maxima need not estimate it.
    """
    if "max_changed" in changes:
        cap = changes["max_changed"][layer]
        check(0 <= cap <= size, "invalid changed byte count")
    else:
        total = changes["sampled"]
        cap = (size * changes["changed"] + total - 1) // total
    stride = ((4 + 5 * cap + 3) // 4) * 4 if cap else 0
    return cap, min(stride, size), stride >= size


class DensePrefetch:
    """Synchronize FSDP2 unshard and copy-out with their own stream events.

    In forward the previous copy-out event is consumed *after* launching
    the current gather. In backward it is consumed before the next gather.
    """

    def __init__(self, add, storage):
        self.add = add
        self.storage = storage
        self.fetch = {}
        self.copies = defaultdict(list)

    def issue(self, key, group, dependencies, parents, move, weight):
        rank, _, phase = group
        copies = self.copies[rank, phase]
        depth = 2 if phase == "forward" else 1
        wait = set(dependencies)
        if rank in self.fetch:
            wait.add(self.fetch[rank])
        if len(copies) >= depth:
            wait.add(copies[-depth])
        send = [*move["before"], move]
        fetched = self.fetch[rank] = self.add(key, rank, wait, send, prefetch_stream="prefetch")
        # The backward hook can precede a checkpoint replay which itself
        # reads the newly materialized weights.
        prior = {p for p in parents if self.storage.calls[p].kernel["purpose"] != "replay"}
        prior.add(fetched)
        if copies:
            prior.add(copies[-1])
        split = self.add(key, rank, prior, move["after"])
        copies.append(split)
        parents.add(split)
        if move["before"]:
            self.storage.add(
                (fetched, len(send) - 2),
                "encode",
                move["bytes"] // move["group_size"],
                ((fetched, len(send) - 1),),
            )
        self.storage.add((fetched, len(send) - 1), "prefetch", move["bytes"], ((split, 0),))
        size = 0 if weight["retained"] else weight["size"]
        self.storage.weights.append(((group, "dense"), split, (split, 0), "expanded", size))


def _kernel(name, length, work, traffic):
    return dict(
        name="expert.packet." + name,
        shape=(length,),
        dtype="fp32",
        scalar_issue=True,
        bytes=traffic,
        flops=work,
    )


def _copy(name, volume, direction):
    return dict(
        name="expert.weights." + name,
        domain="host",
        collective="p2p",
        bytes=volume,
        direction=direction,
        group_size=2,
        stride=1,
    )


class ExpertPrefetch:
    """One rolling packet stream, asynchronous saves, and distinct decoder lifetimes."""

    def __init__(self, meta, add, storage):
        self.add = add
        self.storage = storage
        self.window = meta["expert_prefetch_slots"]
        self.changes = meta["expert_packet_changes"]
        self.mma = meta["expert_packet_layout"] == "mma"
        self.ready = {}
        self.fetch = {}
        self.copies = {}
        self.leases = defaultdict(list)
        self.decoders = []
        self.readers = defaultdict(set)
        self.banks = defaultdict(list)
        for key, price in meta["precision"].items():
            site = meta["placement"][key]
            if site["phase"] != "forward":
                continue
            for weight in price.get("weights", ()):
                if weight["group"] == "expert":
                    move = meta["transfers"][key][weight["index"]]
                    self.banks[site["pp"]].append((site["layer"], key, weight, move))
        for banks in self.banks.values():
            banks.sort(key=lambda b: b[0])

    def prepare(self, stage, rank, intake):
        """Release owner-local packets once, including the metadata needed before communication."""
        banks = self.banks[stage]
        first = banks[0][1]
        chain = []
        retained = 0
        max_packet = 0
        spans = []
        for _, _, weight, move in banks:
            size, rem = divmod(move["bytes"], move["group_size"])
            encoding = move["encoding"]
            check(
                not rem
                and encoding["group"] == 32
                and encoding["scale_dtype"] == "ue8m0"
                and weight["size"] * 17 == 64 * move["bytes"],
                "expected a complete MXFP4 packet",
            )
            # Quantize native BF16 directly to pairs and UE8M0 scales, then
            # concatenate the pieces in owner order. Two banks share the wire.
            values = weight["size"] // (2 * move["group_size"])
            chain.append(
                _kernel("pack", values, sum(o["flops"] for o in move["before"]), 2 * values + size)
            )
            spans.append((len(chain) - 1, size))
            chain.append(_kernel("join", size, 0, 2 * size))
            chain.append(_kernel("exponent_max", values // 32, values // 32 - 1, values // 32 + 1))
            retained += size
            max_packet = max(max_packet, move["bytes"])
        group = banks[0][-1]

        def maximum(name, width):
            chain.append(
                dict(
                    name="expert.packet." + name,
                    domain=group["domain"],
                    collective="all_reduce",
                    bytes=width * len(banks),
                    group_size=group["group_size"],
                    stride=group["stride"],
                )
            )

        maximum("exponents", 1)
        if self.changes:
            # A changed buffer identity invalidates the history. Only a
            # persistent packet can supply a previous generation.
            for _, _, weight, move in banks:
                if not (weight.get("cached") or weight.get("spill")):
                    continue
                n = move["bytes"] // move["group_size"]
                blocks = (n + 1023) // 1024
                chain.append(_kernel("count", n, n + n - blocks, 2 * n + 4 * blocks))
                spans.append((len(chain) - 1, 4 * blocks))
                chain.append(_kernel("scan", blocks, blocks - 1, 8 * blocks))
                retained += n + 4 * blocks
            maximum("changes", 4)
        prepared = self.add(first, rank, intake, chain)
        self.ready[rank] = prepared
        for start, size in spans:
            self.storage.add((prepared, start), "workspace", size, ((prepared, start + 1),))
        self.storage.add((prepared, 0), "encode", retained, self.readers[rank])
        self.storage.add(
            (prepared, len(chain) - 1), "prefetch", self.window * max_packet, self.readers[rank]
        )
        return prepared

    def _host(self, key, rank, wait, op):
        if rank in self.copies:
            wait.add(self.copies[rank])
        copy = self.add(key, rank, wait, (op,), prefetch_stream="offload")
        self.copies[rank] = copy
        self.readers[rank].add((copy, 0))
        return copy

    def _exchange(self, key, group, wait, move, weight):
        rank, layer, phase = group
        peers = move["group_size"]
        total = move["bytes"]
        n = total // peers
        if rank in self.fetch:
            wait.add(self.fetch[rank])
        previous = phase == "forward" and (weight.get("spill") or weight.get("cached"))
        cap, stride, full = (
            delta_packet(n, layer, self.changes) if self.changes and previous else (0, n, True)
        )
        chain = []
        if not full and weight.get("spill"):
            chain.append(_copy("history", total, "H2D"))
        if full:
            chain.append(dict(move, before=(), after=()))
        elif cap:
            # All slots use equal wire strides. Index and value stores touch
            # only changed locations. Count the earlier counting pass once.
            blocks = (n + 1023) // 1024
            chain.append(_kernel("encode", n, 2 * n + cap, 2 * n + 4 * blocks + 4 + 5 * cap))
            chain.append(dict(move, bytes=stride * peers, name="expert.weights.delta", before=(), after=()))
            chain.append(_kernel("apply", cap * peers, cap * peers, (4 + 6 * cap) * peers))
        if not chain:
            return wait, False
        received = self.add(key, rank, wait, chain, prefetch_stream="packet")
        self.fetch[rank] = received
        if cap and not full:
            index = len(chain) - 2
            self.storage.add((received, index - 1), "encode", stride, ((received, index),))
            self.storage.add((received, index), "wire", stride * peers, ((received, index + 1),))
        return {received}, full or bool(cap)

    def issue(self, key, group, move, weight):
        rank = group[0]
        leases = self.leases[rank]
        wait = {self.ready[rank]}
        if len(leases) >= self.window:
            wait.update(leases[-self.window])
        save = None
        if move is not None:
            if move.get("restore"):
                wait = {self._host(key, rank, wait, move)}
            else:
                wait, changed = self._exchange(key, group, wait, move, weight)
                if changed and weight.get("spill"):
                    save = self._host(key, rank, wait.copy(), _copy("save", weight["spill"], "D2H"))
        # The unpack kernel produces native BF16 for FSDP and optionally
        # canonical MMA pairs/scales from the same packed reads.
        expanded = weight["size"]
        packet = expanded * 17 // 64
        operands = packet if self.mma else 0
        decode = _kernel("decode", expanded // 2, expanded // 2, packet + expanded + operands)
        owner = self.add(key, rank, wait, (decode,))
        split = self.add(key, rank, (owner,), (_kernel("split", expanded // 2, 0, 2 * expanded),))
        self.storage.add((owner, 0), "workspace", expanded, ((split, 0),))
        self.storage.weights.append(((group, "expert"), split, (split, 0), "expanded", expanded))
        self.readers[rank].add((owner, 0))
        self.decoders.append((group, owner, operands))
        leases.append((owner, save) if save is not None else (owner,))

    def finish(self):
        # Decode at the consumer rather than the start of the enclosing
        # block. A replay can be listed before its pre-backward hook.
        for group, owner, operands in self.decoders:
            users = self.storage.users[group, "expert"]
            if users:
                first, _ = min(users)
                self.storage.calls[owner].uses.update(self.storage.calls[first].uses)
                if operands:
                    self.storage.add((owner, 0), "workspace", operands, tuple(users))
