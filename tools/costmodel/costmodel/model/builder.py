"""Logical graph import, parameter reads and versioned state updates."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from ..common.contracts import Failure, InputError, NodeId, ValueId, validate
from .graph import (DimExpr, EffectRef, InputPack, MathWork, OpNode, OutputPack,
                    PortKey, ReplayRule, ScalarRef, TensorPlaceholder, TensorSpec, ModelTemplate,
                    Use, ValueTable, WorkDomain)
from .operators import default_registry


class GraphBuilder:
    def __init__(self, registry=None):
        self.registry = registry or default_registry()
        self.structural = False
        self.phase = "forward"
        self.calls = []
        self.refs = {}
        self.readers = defaultdict(list)
        self.aliases = {}
        self.contributions = defaultdict(list)
        self.gradients = {}
        self.metadata = {}
        self.gaps = []
        self.initialize = None
        self.names, self.weights = {}, {}

    def parameter(self, ref, module="root"):
        """Each attempt has one immutable input version and one read per shared owner."""
        name = ref.shared or ref.name
        owner = replace(ref, name=name, shared=None) if ref.shared else ref
        current = self.weights.get(name)
        if (self.names.get(ref.name, name) != name or self.names.get(name, name) != name
                or current and current.spec.parameter != owner):
            raise InputError("parameter_conflict", ref.name, ref, current)
        if not current:
            version = self.metadata.get("version", 0)
            spec = TensorSpec(owner.shape, owner.dtype, not owner.frozen, parameter=owner, version=version)
            inputs = {"state": self.initialize(self, owner, version)} if self.initialize else {}
            self.weights[name] = self.source(name, spec, "Parameter", inputs, module)
        self.names[ref.name] = self.names[name] = name
        return self.weights[name]

    @property
    def parameters(self):
        return {name: weight.spec.parameter for name, weight in self.weights.items()}

    def composition(self, path, nodes, inputs, outputs):
        """Record an expanded region. Config ports may refer to [node index, output name]."""
        groups = self.metadata.setdefault("compositions", {})
        validate(isinstance(path, str) and path and path not in groups, "composition_path", path)
        nodes = tuple(nodes)
        validate(nodes and all(type(i) is int and 0 <= i < len(self.calls) and
                               self.calls[i].phase == "forward" for i in nodes), "composition_nodes", path)
        members = set(nodes)

        def ports(named):
            values = {}
            for key, ref in named.items():
                validate(str(key) not in values, "duplicate_port", path, key)
                if isinstance(ref, (tuple, list)):
                    ref = self.refs[ValueId(NodeId(ref[0]), *ref[1:])]
                values[str(key)] = self._check(ref, f"{path}.{key}")
            return values

        reads, writes = ports(inputs), ports(outputs)
        parameters = {}
        for i in members:
            for _, ref in self.calls[i].inputs.items():
                if ref is None or ref.value_id.node.index in members:
                    continue
                parameter = isinstance(ref, TensorPlaceholder) and ref.spec.parameter
                if parameter:
                    parameters[parameter.name] = ref.value_id
                elif ref.value_id not in reads.values():
                    raise InputError("composition_input", path, ref.value_id)
        if (not writes or any(v.node.index in members for v in reads.values())
                or any(v.node.index not in members and v not in reads.values() for v in writes.values())):
            raise InputError("composition_output", path)
        parameters.update({name: parameters[owner] for name, owner in self.names.items()
                           if owner in parameters})
        ordered = tuple(sorted(members))
        groups[path] = dict(nodes=ordered, inputs=reads, outputs=writes, parameters=parameters,
                            effects=tuple(i for i in ordered if self.calls[i].has_effects))

    def source(self, name, spec, op="Input", inputs=(), module="root"):
        traits = dict(parameter=True) if spec.parameter else dict(per_wave=True, sp=True)
        return self.append(op, inputs, {"name": name}, {"value": spec}, module=module,
                           phase="source", replay=ReplayRule(False),
                           traits=dict(control=True, alias=True, **traits))["value"]

    def _check(self, ref, location):
        validate(self.refs.get(ref.value_id) is ref, "producer", location, ref.value_id)
        return ref.value_id

    def append(self, op, inputs, attrs, outputs, domain=None, work=None, replay=None,
               phase=None, forward=None, version=1, constraints=(), traits=None, *, requested=(), module="root"):
        """Preserve the ordered inputs and identities of a captured leaf or state transition."""
        nid = NodeId(len(self.calls))
        if not isinstance(inputs, InputPack):
            items = inputs.items() if isinstance(inputs, Mapping) else inputs
            inputs = InputPack(tuple((PortKey(k) if isinstance(k, str) else k, v) for k, v in items))
        dependencies = {key: self._check(ref, f"{op}.{key}")
                        for key, ref in inputs.items() if ref is not None}
        entries = []
        for key, spec in outputs.items():
            key = PortKey(key) if isinstance(key, str) else key
            vid = ValueId(nid, key.name, key.index)
            if isinstance(spec, TensorSpec):
                for dim in spec.shape:
                    if isinstance(dim, DimExpr):
                        for symbol in dim.symbols:
                            dependencies[PortKey("$shape", len(dependencies))] = self._check(symbol, "shape")
                ref = TensorPlaceholder(vid, spec)
            elif isinstance(spec, (ScalarRef, EffectRef)) and spec.value_id == vid:
                ref = spec
            else:
                raise InputError("output_spec", f"{op}.{key}")
            entries.append((key, ref))
        pack = OutputPack(entries)
        node = OpNode(nid, op, module, phase or self.phase, inputs, attrs, pack,
                      domain or WorkDomain({}), work or MathWork(), replay or ReplayRule(),
                      version, forward, requested=requested, constraints=constraints, traits=traits or {})
        self.calls.append(node)
        for key, value in dependencies.items():
            self.readers[value].append(Use(nid, key))
        for _, ref in entries:
            self.refs[ref.value_id] = ref
        return pack

    def effect(self, op, inputs, state, version, attrs=None, work=None, phase=None, module="update", **traits):
        out = EffectRef(state, version, ValueId(NodeId(len(self.calls)), "done"))
        return self.append(op, inputs, attrs or {}, {"done": out}, work=work, phase=phase, module=module,
                           replay=ReplayRule(False, (), (state,)), traits=traits)["done"]

    def pending(self, reason, location, required=None):
        self.gaps.append(Failure("PENDING", reason, location, required=required))

    def freeze(self, graph_type=ModelTemplate):
        values = ValueTable(self.refs, self.readers, self.aliases)
        return graph_type(self.calls, values, self.parameters, self.contributions,
                          self.gradients, self.gaps, self.metadata, {})
