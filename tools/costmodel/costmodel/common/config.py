"""Bounded reading of request files with decoded duplicate-key diagnostics."""

import gzip
import json
from pathlib import Path


def _read_bytes(path, budget):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    pieces = []
    with opener(path, "rb") as stream:
        while True:
            block = 64 * 1024
            temporary = budget.reserve(block)
            chunk = stream.read(block)
            if not chunk:
                break
            # Compressed input is charged according to its expanded size. Allow for
            # the bytes, decoded pieces and the final contiguous Unicode value.
            budget.retain(256 + 10 * len(chunk))
            pieces.append(chunk)
            del temporary
    return b"".join(pieces)


def read_text(path, budget):
    return _read_bytes(path, budget).decode("utf-8")


def read_config(path, budget):
    raw = _read_bytes(path, budget)
    # Match json.loads(bytes), including UTF-8 BOM and UTF-16/32 files.
    text = raw.decode(json.detect_encoding(raw), "surrogatepass")
    del raw
    # Check the decoded spelling before json loads any object into a dict. Only
    # string tokens and container boundaries matter here. The decoder owns syntax.
    stack = []
    cursor = 0
    while cursor < len(text):
        char = text[cursor]
        if char in "{[":
            budget.check_depth(len(stack) + 1, None)
            budget.retain(512)
            stack.append([{} if char == "{" else None, 0])
        elif char in "]}":
            if not stack:
                break
            stack.pop()
        elif char == "," and stack and stack[-1][0] is None:
            stack[-1][1] += 1
        elif char == '"':
            start = cursor
            key, cursor = json.decoder.scanstring(text, start + 1)
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            if (
                cursor < len(text)
                and text[cursor] == ":"
                and stack
                and stack[-1][0] is not None
            ):
                seen = stack[-1][0]
                if key in seen:
                    hierarchy = [str(frame[1]) for frame in stack[:-1]] + [key]
                    raise ValueError(
                        f"{path} duplicate key {'.'.join(hierarchy)} at offsets {seen[key]}, {start}"
                    )
                budget.retain(384 + 4 * len(key))
                seen[key] = start
                stack[-1][1] = key
            continue
        cursor += 1
    budget.retain(len(text) * 32)
    return json.loads(text)
