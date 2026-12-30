"""Count static instructions and backwards branch spans in a CUDA build.

Use with a kernel name reported by an independent device microbenchmark.
This is offline inspection. No CUDA context, model or tensor is required.
"""

import argparse
import json
import os
import re
import subprocess
import time
from collections import Counter

LINE = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s*(?:@\S+\s+)?([A-Z][A-Za-z0-9_.]*)\s*([^;]*);")


def summary(rows):
    histogram = Counter(op for _, op, _ in rows)
    issue = sum(n for op, n in histogram.items() if op != "NOP")
    scalar = paired = shared_words = 0
    for op, n in histogram.items():
        name, *fields = op.split(".")
        if name == "FFMA":
            scalar += n
        elif name == "FFMA2":
            paired += n
        elif name == "LDS":
            # Per-lane 32-bit payload slots, before warp broadcasts.
            shared_words += n * (4 if "128" in fields else 2 if "64" in fields else 1)
    return dict(
        instructions=len(rows),
        issued=issue,
        ops=histogram,
        ffma=scalar,
        ffma2=paired,
        scalar_fmas=scalar + 2 * paired,
        shared_words=shared_words,
    )


def outside_loop(rows, start, end):
    """Min issued instructions outside one mandatory steady-state loop.

    Count a shortest direct-branch path from entry to the loop and from
    the loop's fallthrough to EXIT. Treat even unconditional branches as
    optional, making this an optimistic count. Do not apply to calls,
    indirect transfers or loops with internal branches.
    """
    from collections import deque

    if any(
        op.startswith(("BRX", "JMX", "JMP", "CALL", "RET"))
        or start <= pc < end
        and op.startswith(("BRA", "EXIT"))
        for pc, op, _ in rows
    ):
        return None
    labels = {pc: i for i, (pc, _, _) in enumerate(rows)}
    if start not in labels or end not in labels:
        return None

    def distance(first, last):
        candidates = deque([(first, 0)])
        visited = set()
        while candidates:
            i, n = candidates.popleft()
            if i in visited or i >= len(rows):
                continue
            visited.add(i)
            if i == last:
                return n
            _, op, args = rows[i]
            if op == "NOP":
                candidates.appendleft((i + 1, n))
                continue
            if last is None and op.startswith("EXIT"):
                return n + 1
            if op.startswith("BRA"):
                target = re.search(r"0x([0-9a-f]+)", args)
                if not target or int(target[1], 16) not in labels:
                    return None
                candidates.append((labels[int(target[1], 16)], n + 1))
            candidates.append((i + 1, n + 1))
        return None

    prefix = distance(0, labels[start])
    suffix = distance(labels[end] + 1, None)
    return None if prefix is None or suffix is None else prefix + suffix


def control_delays(lines):
    """Read the explicit per-warp issue delay in 128-bit cuobjdump output.

    Bits [108:105] are the stall field on the tested SM90/SM100 builds.
    A zero delay still occupies an issue slot. Do not infer execution
    latency, cache misses, or the duration of a dependency barrier here.
    """
    pc = None
    for line in lines:
        parsed = LINE.match(line)
        if parsed:
            pc = int(parsed[1], 16)
            continue
        word = re.fullmatch(r"\s*/\*\s+0x([0-9a-fA-F]{16})\s+\*/\s*", line)
        if word and pc is not None:
            yield pc, max(1, (int(word[1], 16) >> 41) & 15)
            pc = None


def inspect(lines):
    lines = list(lines)
    delays = dict(control_delays(lines))
    rows = []
    loops = []
    for line in lines:
        parsed = LINE.match(line)
        if not parsed:
            continue
        address, op, operands = parsed.groups()
        pc = int(address, 16)
        rows.append((pc, op, operands))
        if op.startswith("BRA"):
            jump = re.search(r"0x([0-9a-f]+)", operands)
            if jump and (target := int(jump[1], 16)) < pc:
                section = [row for row in rows if target <= row[0] <= pc]
                loops.append(dict(start=target, end=pc, **summary(section)))
    for loop in loops:
        if loop["scalar_fmas"]:
            loop["outside_issue"] = outside_loop(rows, loop["start"], loop["end"])
            body = [pc for pc, _, _ in rows if loop["start"] <= pc <= loop["end"]]
            if all(pc in delays for pc in body):
                loop["warp_cycles"] = sum(delays[pc] for pc in body)
    # Count the straight-line entry block separately from the whole
    # disassembly. Even a predicated exit can skip the remaining code.
    transfers = ("BRA", "BRX", "JMP", "JMX", "CALL", "RET", "EXIT", "KILL", "BREAK", "BSYNC")
    prefix_issue = 0
    for _, op, _ in rows:
        if op.startswith(transfers):
            break
        if op != "NOP":
            prefix_issue += 1
    return {"static": summary(rows), "back_edges": loops, "prefix_issue": prefix_issue}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library")
    p.add_argument("arch")
    p.add_argument("names", nargs="+")
    p.add_argument("--cuobjdump", default="cuobjdump")
    p.add_argument("--timeout", type=int, default=180)
    args = p.parse_args()
    start = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [args.cuobjdump, "-arch", args.arch, "-fun", ",".join(args.names), "-sass", args.library]
    out = subprocess.run(cmd, capture_output=True, timeout=args.timeout, text=True, check=True)
    sections = re.split(r"\s+Function\s*:\s+(\S+)", out.stdout)
    functions = {name: inspect(body.splitlines()) for name, body in zip(sections[1::2], sections[2::2])}
    print(
        json.dumps(
            dict(
                elapsed=time.monotonic() - start,
                library=args.library,
                arch=args.arch,
                missing=sorted(set(args.names) - functions.keys()),
                functions=functions,
            )
        )
    )
    if not set(args.names).issubset(functions):
        raise SystemExit("Some functions are unavailable in the specified build.")


if __name__ == "__main__":
    main()
