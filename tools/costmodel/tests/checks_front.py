"""Flow 1.1 regression cases with additional checks for static choices."""

from lark import UnexpectedInput

from costmodel.ir.parse import parse


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def grammar_cases():
    sample = """flow Root<depth=2> [x] -> [y] {
        [x] -> repeat $depth Unit<axis:column> -> Unit<width:32> -> [y]
    }
    flow Unit<axis=row,width=16> [x] -> [y] {
        [x] -> proj:Linear<tp:$axis,out:$width> -> [y]
    }"""
    args = [op["args"] for op in parse(sample)["operators"].values()]
    check(
        "enum and default",
        [(x["tp"], x["out"]) for x in args],
        [("column", 16), ("column", 16), ("row", 32)],
    )
    invalid = [
        ("tp:$axis", "tp:$missing"),
        ("tp:$axis", "tp:axis"),
        ("axis:column", "axis:bad_enum"),
        ("axis:column", "column"),
        ("width:32", "width:32,width:64"),
        ("width:32", "unknown:32"),
        ("depth=2", "depth=0"),
        ("Unit<width:32>", "Missing"),
        ("proj:Linear", "proj:Missing"),
        ("[x] -> proj", "[unbound] -> proj"),
        ("[x] -> proj", "[x,x] -> proj"),
        ("-> [y]\n    }", "-> [x]\n    }"),
        ("width=16", "width"),
        ("[x] -> proj:Linear<tp:$axis,out:$width> -> [y]", "(x,x) -> RoPE -> (a,b,c)"),
        ("[x] -> proj:Linear<tp:$axis,out:$width> -> [y]", "[x] -> Root -> [y]"),
    ]
    records = """record Pair {key, value?}
    record Empty {slot?}
    flow Root<steps:{1,2}=2> [x] -> [y] {
        e = Empty{}
        p = Pair{x,e.slot}
        [p] -> repeat $steps Keep<policy:carry> -> [q]
        [q.key] -> RMSNorm -> [y]
    }
    flow Keep<policy:{carry,drop}=carry> [p:Pair] -> [out:Pair] {
        out = Pair{p.key,p.value}
    }"""
    graph = parse(records)
    check(
        "record reference",
        graph["flows"]["Root"]["wires"]["q"],
        {"$record": "Pair", "key": "@x", "value": None},
    )
    check("record has no work", [op["inputs"] for op in graph["operators"].values()], [["@x"]])
    invalid_records = [
        ("{1,2}=2", "{1,2}=true"),
        ("{1,2}=2", "{1,2}=3"),
        ("{1,2}=2", "{1,2}=1.0"),
        ("{carry,drop}", "{carry,carry}"),
        ("{carry,drop}", "{carry,2}"),
        ("{carry,drop}=carry", "{carry,drop}=other"),
        ("policy:carry", 'policy:"carry"'),
        ("policy:carry", "policy:other"),
        ("policy:carry", "policy:$steps"),
        ("key, value?", "key, key?"),
        ("Pair{x,e.slot}", "Pair{x}"),
        ("Pair{x,e.slot}", "Pair{}"),
        ("Pair{x,e.slot}", "Pair{e.slot,x}"),
        ("Pair{x,e.slot}", "Pair{e,x}"),
        ("Pair{x,e.slot}", "Missing{x,e.slot}"),
        ("[q.key]", "[q]"),
        ("[q.key]", "[q.missing]"),
        ("[q.key]", "[q.value]"),
        ("[q.key]", "[x.key]"),
        ("RMSNorm -> [y]", "RMSNorm -> [q.key]"),
        ("p:Pair", "p:Empty"),
        ("p:Pair", "p:Unknown"),
        ("out:Pair", "out:Empty"),
        ("out:Pair] {\n        out = Pair{p.key,p.value}", "out:Empty] {\n        out = Empty{}"),
    ]
    for template, cases in [(sample, invalid), (records, invalid_records)]:
        for old, new in cases:
            if old not in template:
                raise AssertionError(f"missing negative-test target: {old}")
            try:
                parse(template.replace(old, new))
            except (ValueError, UnexpectedInput):
                continue
            raise AssertionError(f"accepted invalid case: {new}")
    return len(invalid) + len(invalid_records)
