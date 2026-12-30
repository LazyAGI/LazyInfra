"""Expand ModelIR.v1 to a symbolic D02 graph, before workload and policy binding."""
from ..common.contracts import InputError, digest, validate, value_key
from .builder import GraphBuilder
from .graph import Extent, ParameterRef, TensorSpec, TrainingGraph
from .ir import check_fields, configuration, model_structure, public_blocks, signature
from .layers import attention_stack, layer_symbols, regions
from .model import ModelBundle
from .operators import MissingOperation
from .operators.expand import apply, backward


def _resolve(value, symbols):
    if isinstance(value, str) and value.startswith("$"):
        return symbols[value[1:]]
    if isinstance(value, list):
        return tuple(_resolve(item, symbols) for item in value)
    if isinstance(value, dict):
        return {key: _resolve(item, symbols) for key, item in value.items()}
    return value


def _names(value):
    names = (value,) if isinstance(value, str) else value
    validate(isinstance(names, (list, tuple)) and all(isinstance(k, str) and k for k in names)
             and len(set(names)) == len(names), "ports", "names", value)
    return names


def _indices(indices, count, path):
    validate(isinstance(indices, (tuple, list)) and all(type(i) is int and 0 <= i < count for i in indices)
             and sorted(set(indices)) == list(indices), "layer", path, indices)


def _enabled(condition, symbols, path):
    when = _resolve(condition, symbols)
    if type(when) is bool:
        return when
    if not isinstance(when, dict):
        _indices(when, symbols["depth"], path)
        return symbols["layer"] in when
    matches = True
    for key, expected in when.items():
        choices = expected if isinstance(expected, (list, tuple)) else (expected,)
        if key == "layer":
            _indices(choices, symbols["depth"], path)
        if value_key(symbols[key]) not in map(value_key, choices):
            matches = False
    return matches


def _objective(b, y, kind):
    u = b.metadata["supervised"]
    if y.spec.shape[0] != u:
        validate(y.spec.shape[0] == Extent("tokens"), "supervised_rows", "loss")
        b.metadata["optional_selection"] = len(b.calls)
        mapping = b.source("supervised", TensorSpec((u,), "int32", False))
        y = apply(b, "root", "Segment", dict(x=y, map=mapping),
                  dict(kind="supervised", rows=u, references=u))["y"]
    labels = b.source("labels", TensorSpec((u,), "int32", False))
    weights = b.source("weights", TensorSpec((u,), "FP32", False))
    return apply(b, "loss", "Loss", dict(x=y, labels=labels, weights=weights), dict(kind=kind))["loss"]


class Compiler:
    def __init__(self, ir, registry, public):
        self.ir = ir
        self.b = GraphBuilder(registry)
        self.public = public
        self.blocks = ir.get("blocks", {})
        self.sources = {}
        self.shared = {}
        self.instances = set()
        self.structure = signature(ir)
        self.symbols = config = configuration(ir)
        config.update(tokens=Extent("tokens"), supervised=Extent("supervised"), length=Extent("length"))
        if "heads" in config:
            heads = config["heads"]
            kv = config.setdefault("kv_heads", heads)
            validate(type(heads) is int and type(kv) is int and heads >= kv > 0 and not heads % kv,
                     "shape", "config.kv_heads")
            if "head_width" not in config:
                validate(config["hidden_size"] % heads == 0, "shape", "config.heads")
                config["head_width"] = config["hidden_size"] // heads
            config.update(q_width=heads * config["head_width"], kv_width=kv * config["head_width"])
        self.b.metadata.update(dtype="parameter", version=0, supervised=self.symbols["supervised"])
        if sources := ir.get("sources"):
            for name, source in sources.items():
                check_fields(source, "at from", "when")
                self.symbols[name + "_sources"] = tuple(source["at"])
                if _enabled(source.get("when", True), config, name):
                    self.sources[name] = source
            config.update(attention_stack(self.b.metadata, model_structure(ir), config, sources))
        if "routing" in ir:
            for layer in self.structure["routing"]["layers"]:
                config[f"route.{layer}"] = Extent(f"route.{layer}")

    def build(self, *, structural=False):
        if structural:
            parallel = {"tp", "pp", "vpp", "cp", "ep", "dp", "rank", "world_size", "mapping", "placement"}
            validate(not parallel.intersection(self.symbols), "parallel_policy", "trace.config")
        self.b.structural = structural
        env = {}
        self.body(self.ir["network"], env, self.symbols, "", (), {})
        if "inputs" in self.structure:
            inputs = tuple(n.outputs["value"].spec for n in self.b.calls if n.phase == "source" and n.op == "Input")
            validate(inputs == self.structure["inputs"], "signature", "inputs", inputs, self.structure["inputs"])
        output = env["y"] if "y" in env else env.get("x")
        loss = env[self.ir["objective"]] if "objective" in self.ir else _objective(self.b, output, self.ir["loss"])
        validate(loss.spec.shape == () and loss.spec.differentiable, "objective", "loss", loss.spec)
        if structural:
            return TrainingGraph.trace(self.b.calls, self.b.parameters, self.b.aliases, loss.value_id)
        backward(self.b, loss)
        if self.sources:
            regions(self.b, self.ir.get("roles", {}))
        return self.b.freeze()

    def body(self, steps, env, symbols, path, stack, params):
        if isinstance(steps, str):
            steps = [steps]
        validate(isinstance(steps, list) and steps, "structure", path or "network")
        # Calls inside a public definition refer to operators, independent of the model's local block names.
        blocks = self.blocks if not stack or stack[-1][0] == "call" else {}
        for index, step in enumerate(steps):
            self.line = getattr(step, "line", 1)
            shorthand = isinstance(step, str)
            if shorthand:
                step = {"use": step}
            if "residual" in step:
                check_fields(step, "residual")
                skip = env["x"]
                local = env.copy()
                child = ".".join(filter(None, (path, f"residual.{index}")))
                self.body(step["residual"], local, symbols, child, stack, params)
                env["x"] = apply(self.b, child, "Add", dict(left=skip, right=local["x"]), {})["y"]
                continue
            if "repeat" in step:
                check_fields(step, "repeat body", "carry")
                count = _resolve(step["repeat"], symbols)
                validate(type(count) is int and count > 0, "repeat", path)
                if self.sources and not path:
                    validate(count == symbols["num_hidden_layers"], "repeat", path)
                    for key, source in self.sources.items():
                        _indices(source["at"], count, key)
                carry = _names(step.get("carry", "x"))
                for i in range(count):
                    local = env.copy()
                    scope = dict(symbols, **layer_symbols(self.b.metadata if not path else {}, i), depth=count)
                    self.body(step["body"], local, scope, f"{path or 'layer'}.{i}", stack, params)
                    for key, source in self.sources.items() if not path else ():
                        if i in source["at"]:
                            validate((i, key) in self.shared, "shared_source", source["from"])
                    for key in carry:
                        env[key] = local[key]
                continue
            kind = "use" if "use" in step else "call"
            name = step[kind]
            block = (self.public if kind == "use" else blocks).get(name)
            options = "in id module when"
            if kind == "use":
                options += " with"
            elif block is not None:
                options += " share"
            elif name != "Parameter":
                options += " attrs" if name == "Input" else " attrs role precision"
            if not shorthand:
                check_fields(step, f"{kind} out", options)
            if not _enabled(step.get("when", True), symbols, path):
                continue
            if kind == "use" and block is None:
                raise MissingOperation((name, 1), f"{path or 'network'}.{name}")
            if shorthand:
                module = block.get("module", name.lower())
                if ".".join(filter(None, (path, module))) in self.instances:
                    module += f".{index}"
                outputs = ["x" if k == "y" else k for k in _names(block["out"])]
                step = {"use": name, "in": {k: k for k in _names(block["in"])}, "out": outputs, "module": module}
            self.invoke(step, block, env, symbols, path, stack, params)

    def invoke(self, step, block, env, symbols, path, stack, params):
        b = self.b
        kind = "use" if "use" in step else "call"
        name = step[kind]
        for key in ("id", "module"):
            if key in step:
                validate(isinstance(step[key], str) and step[key], "identifier", key, step[key])
        child = step.get("module") or (step.get("id", name) if block else None)
        module = ".".join(filter(None, (path, child))) or "root"

        def read(ref):
            if isinstance(ref, list):
                return tuple(map(read, ref))
            if ref is None:
                return None
            if not ref.startswith("@"):
                return env[ref]
            key = ref[1:]
            if key in params:
                owner, data = f"{path}.{key}", params[key]
            else:
                owner, data = key, self.ir["parameters"][key]
            check_fields(data, "shape", "dtype frozen group category shared")
            spec = dict(dtype="parameter") | _resolve(data, symbols)
            return b.parameter(ParameterRef(owner, **spec), module)

        # Mapping order does not participate in a D01 cache key. First reads
        # of multiple parameters in the same call must be deterministic too.
        bindings = step.get("in", {})
        inputs = {key: read(bindings[key]) for key in sorted(bindings)}
        attrs = _resolve(step.get("attrs", {}), symbols)
        if block is not None:
            if "use" not in step:
                check_fields(block, "in out body", "parameters composition")
            validate((kind, name) not in stack, "recursive_block", name)
            validate(module not in self.instances, "duplicate_module", module, required="distinct module or id")
            self.instances.add(module)
            defaults = block.get("defaults", {})
            options = step.get("with", {})
            validate(options.keys() <= defaults.keys(), "options", module, options)
            scope = {**symbols, **defaults, **_resolve(options, symbols)}
            validate(set(inputs) == set(_names(block["in"])), "ports", module)
            local = inputs.copy()
            for key in step.get("share", ()):
                if key not in self.sources:
                    validate(key in self.ir["sources"], "shared_source", key)
                    continue
                layers = self.sources[key]["at"]
                previous = max((i for i in layers if i < symbols["layer"]), default=None)
                local[key] = self.shared.get((previous, key))
            start = len(b.calls)
            self.body(block["body"], local, scope, module, (*stack, (kind, name)), block.get("parameters", {}))
            outputs = {k: local[k] for k in _names(block["out"])}
            if block.get("composition"):
                nodes = [c.id.index for c in b.calls[start:] if c.phase == "forward"]
                b.composition(module, nodes, inputs, outputs)
        elif name == "Parameter":
            validate(set(inputs) == {"value"} and inputs["value"].spec.parameter, "ports", module)
            outputs = inputs
        elif name == "Input":
            check_fields(attrs, "name shape", "dtype differentiable")
            validate(not inputs, "ports", module)
            source = attrs.pop("name")
            spec = dict(dtype="int32", differentiable=False) | attrs
            outputs = {"value": b.source(source, TensorSpec(**spec), module=module)}
        else:
            outputs = apply(b, module, name, inputs, attrs, step.get("role"), step.get("precision"))
        if "id" in step:
            for key, source in self.sources.items():
                owner, _, port = source["from"].rpartition(".")
                if symbols.get("layer") in source["at"] and owner == step["id"]:
                    slot = symbols["layer"], key
                    validate(slot not in self.shared, "duplicate_source", key)
                    env[key] = self.shared[slot] = outputs[port]
        env.update(zip(_names(step["out"]), outputs.values(), strict=True))


def compile_ir(ir, registry, path="model.yaml", public=None):
    compiler = None
    try:
        if "trace" in ir:
            from .capture.trace import compile_trace
            return compile_trace(ir, registry)
        compiler = Compiler(ir, registry, public if public is not None else public_blocks())
        graph = compiler.build()
        coverage = dict(mode="static", modules=tuple(dict.fromkeys(c.module for c in graph.calls)))
        if "evidence" in ir:
            coverage.update(ir["evidence"], migrated=graph.fingerprint)
        else:
            coverage.update(source="ModelIR.v1", source_version=digest(ir))
        return ModelBundle.seal(ir.get("bundle_name", ir["model"]), ir["version"], graph,
                                compiler.structure, coverage, registry)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        location = f"{path}:{getattr(compiler, 'line', 1)}"
        if isinstance(exc, InputError):
            f = exc.failure
            if f.status == "PENDING":
                raise
            raise InputError(f.reason, f"{location}.{f.location}", f.actual, f.required) from exc
        raise InputError("structure", location, str(exc)) from exc
