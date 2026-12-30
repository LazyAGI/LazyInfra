"""Bind logical gradients to local values, storage and explicit communication sites."""

from collections import defaultdict
from dataclasses import replace

from costmodel.ir.contracts import Phase, cuda, require
from costmodel.ir.transfer import transpose


def gradient(spec):
    clean = replace(spec, dtype="bf16" if spec.dtype in ("fp4", "fp8") else spec.dtype)
    for g, p in spec.layout.items():
        if p == "P":
            clean = clean.place(g, "R")
    return clean


class GradientBinding:
    def __init__(self, builder):
        self.b = builder
        self.incoming = defaultdict(list)
        self.results = {}

    def add(self, target, ref):
        self.incoming[target].append(ref)

    def merge(self, target):
        incoming = self.incoming[target]
        require(incoming, f"no gradient source for {target}")
        spec = self.b.specs[incoming[0]]
        require(
            all(self.b.specs[r] == spec for r in incoming),
            f"contributions for {target} disagree, missing explicit reduction",
        )
        if len(incoming) == 1:
            return incoming[0]
        ref = self.b.new_grad(target, spec)
        phase = Phase(
            "GradSum",
            tuple(incoming),
            (ref,),
            cuda(spec.size(self.b.mesh) * (len(incoming) - 1), spec.dtype),
        )
        self.b.emit(target, phase, {k: k for k in (*incoming, ref)})
        return ref

    def run(self, seeds):
        b = self.b
        for v in seeds:
            ref = b.new_grad(v, gradient(b.specs[v]))
            b.allocate(ref, "seed")
            self.add(v, ref)
        for nid, node in reversed(b.model["nodes"].items()):
            plan = b.plans[nid]
            need, dy = plan["need"], plan["dy"]
            if not need:
                continue
            refs = {k: b.recomputed.get(v, v) for k, v in plan["refs"].items()}
            for symbol in dy:
                out = node["outputs"][symbol[1:]]
                refs[symbol] = self.merge(out)
                self.results[out] = refs[symbol]
            phases = plan["backward"]
            grads = plan["grads"]
            if plan["boundary"]:
                dx, phase = transpose(
                    plan["boundary"],
                    gradient(b.specs[refs["X"]]),
                    b.specs[refs["Y"]],
                    b.specs[refs["dY"]],
                    b.mesh,
                )
                phases = (phase,)
                grads = {"X": dx}
            else:
                for symbol in dy:
                    require(
                        b.specs[refs[symbol]] == gradient(b.specs[refs[symbol[1:]]]),
                        f"{node['path']}: gradient layout mismatch at {symbol}, declare g/CopyTP",
                    )
            for k in need:
                target = (node["params"] | node["inputs"])[k]
                ref = b.new_grad(target, grads[k])
                refs["d" + k] = ref
                self.add(target, ref)
            for phase in phases:
                b.emit(nid, phase, refs)
            for k in need:
                require(refs["d" + k] in b.values, f"{nid}: missing gradient write for {k}")
        for key in b.model["inputs"]:
            if key in self.incoming:
                self.results[key] = self.merge(key)
                require(
                    b.specs[self.results[key]] == gradient(b.specs[key]),
                    f"{key}: unresolved input gradient, declare g or CopyTP",
                )
        for key in b.model["parameters"]:
            if key in self.incoming:
                self.incoming[key] = [b.return_grad(key, v) for v in self.incoming[key]]
                merged = self.merge(key)
                self.results[key] = b.weights.finish_grad(key, merged)
        return self.results
