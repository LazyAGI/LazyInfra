"""Compiler entry points. Preview and compilation share a single immutable decision pass."""
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..common.contracts import Failure, Incompatible, InputError, Record, digest, freeze, require
from ..model.operators import default_registry
from ..task.prepare import CostModel as Preparation, compatible_catalog
from .communication import CommunicationPlanner, select
from .ir import DependencyBuilder, PlanVerifier
from .layout import LayoutPlanner, selection
from .lowering import KernelPlanner
from .recovery import recover
from .templates import LocalTemplates


@dataclass(frozen=True)
class Decision(Record):
    family: str
    key: object
    options: tuple
    condition: object = None


@dataclass(frozen=True)
class PlanPreview(Record):
    training: Mapping
    decisions: tuple
    history: tuple
    recovery: object = None
    exchanges: object = None
    sharded: object = None
    source: str = "synthetic"

    @property
    def complete(self):
        return not self.decisions and self.exchanges is not None


def _step(location, operation, *args):
    """Attach a stage to malformed inputs before preview adds the graph work."""
    try:
        return operation(*args)
    except Incompatible:
        raise
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise Incompatible("schema", location, str(exc)) from exc


def _pending(key, rules, family, node):
    if not rules and not node.traits.get("control"):
        raise Incompatible("missing_implementation",(family,key,node.op),pending=True)
    if len(rules)>1:
        options = tuple((r["id"], r["version"]) for r in rules)
        return Decision(family, key, options, node.op)


def task_key(prediction, graph, selected=None):
    if selected is None:
        selected = graph.metadata.get("sequence", 0), graph.metadata.get("attempt", 0)
    return digest((prediction, *selected, graph.fingerprint))


class PlanCompiler:
    def __init__(self,prepared=None,*,catalog=None,workload=None,machine=None,registry=None):
        self.registry = registry or default_registry()
        self.prepared = prepared
        if prepared is not None:
            catalog,workload,machine = prepared.catalog,prepared.workload,prepared.machine
        elif catalog:
            catalog = compatible_catalog(catalog, self.registry)
        self.catalog = catalog
        self.layout = LayoutPlanner(catalog,workload,tuple(machine.devices) if machine else ())
        self.kernel = KernelPlanner(registry=self.registry)
        self.communication = CommunicationPlanner(machine)

    def preview(self,graph,branch):
        try:
            return self._preview(graph,freeze(branch))
        except (Incompatible, InputError) as exc:
            return replace(exc.failure,work=graph.work)
        except (KeyError,IndexError,TypeError,ValueError) as exc:
            return Failure("REJECTED","schema","preview",work=graph.work,actual=str(exc))

    def _preview(self,graph,branch):
        if self.prepared:
            self.prepared.device_count(branch)
        if "placement" in graph.metadata:
            declarations = LocalTemplates(graph, self.prepared, branch)
            return PlanPreview(branch, (), (), sharded=declarations, exchanges=(), source=declarations.source)
        visited = set()
        history = []
        sharded = None
        while True:
            state = digest(branch)
            require(state not in visited,"conflict","compiler",tuple(history),state)
            visited.add(state)
            decisions = []
            if sharded is None:
                layouts = branch.get("layouts",{})
                for node in graph.calls:
                    if selection(layouts,node) is None:
                        opts = self.catalog.layouts(node.key)
                        if node.forward is not None and "projection" in node.traits:
                            parent = graph.calls[node.forward.index]
                            chosen = selection(layouts,parent)
                            if chosen:
                                kind = self.catalog.rules[chosen].get("kind","replicated")
                                opts = tuple(o for o in opts if o.get("kind","replicated")==kind)
                            elif len(self.catalog.layouts(parent.key)) > 1:
                                continue
                        item = _pending(node.id.index,opts,"layouts",node)
                        if item:
                            decisions.append(item)
                if decisions:
                    return PlanPreview(branch,decisions,history)
                sharded = _step("layout", self.layout.partition, graph, branch)
                if isinstance(sharded,Failure):
                    return sharded
            implementations = branch.get("implementations",{})
            for key,local in sharded.calls.items():
                if selection(implementations,local.node,local.rank) is None:
                    opts = self.catalog.kernels(local,local.device)
                    item = _pending((key[0],key[2]),opts,"implementations",local.node)
                    if item and item not in decisions:
                        decisions.append(item)
            if decisions:
                return PlanPreview(branch,decisions,history,sharded=sharded)
            reads = _step("kernels", self.kernel.requirements, sharded, implementations)
            policies = branch.get("policies",())
            if policies and "policy" not in branch:
                return PlanPreview(branch,(Decision("policy","policy",policies,"read_sets"),),
                                   history,sharded=sharded)
            policy = branch.get("policy",{})
            require(not policies or policy in policies,"incompatible","policy")
            recovery = _step("remat", recover, sharded, reads, policy)
            requests = self.communication.requests(recovery)
            algorithms = branch.get("algorithms",{})
            selected = []
            for req in requests:
                if req.kind == "Finalize":
                    continue
                try:
                    selected.append(select(req,self.catalog,algorithms))
                except Incompatible as exc:
                    if exc.failure.reason != "unbound":
                        raise
                    decisions.append(Decision("algorithms",req.position,exc.failure.required,
                                              (req.kind,req.members,req.attributes.get("scope"))))
            changed = False
            for spec in (*selected,*(e.implementation for e in reads.entries.values())):
                for field,phase in (("layouts","partition"),("implementations","requirements")):
                    required = spec.get("requires",{}).get(field,{})
                    active = branch.get(field,{})
                    if not required or all(active.get(k)==v for k,v in required.items()):
                        continue
                    require(not set(required).intersection(branch.get("locked",{}).get(field,())),
                            "conflict",field,required)
                    history.append((phase,state,spec["id"],required))
                    branch = freeze({**branch,field:{**active,**required}})
                    if phase=="partition":
                        sharded = None
                    changed = True
                    break
                if changed:
                    break
            if changed:
                continue
            if decisions:
                return PlanPreview(branch,decisions,history,recovery,sharded=sharded)
            exchanges = self.communication.number(requests,self.catalog,algorithms,
                                                  sharded.mesh.migrations,sharded.source)
            return PlanPreview(branch,(),history,recovery,exchanges,sharded,sharded.source)

    def lower(self,graph,training):
        preview = self.preview(graph,training)
        if isinstance(preview,Failure):
            return preview
        if preview.decisions:
            return Failure("PENDING","unbound","compiler",work=graph.work,required=preview.decisions)
        try:
            task = task_key(self.prepared.keys.prediction if self.prepared else self.catalog.fingerprint, graph)
            builder = DependencyBuilder()
            if isinstance(preview.sharded, LocalTemplates):
                base = preview.sharded.emit(builder, task)
            else:
                kernels = self.kernel.lower(preview.recovery, preview.exchanges)
                base = builder.connect(preview.recovery, kernels, preview.exchanges, task, preview.training)
            return PlanVerifier().checkBase(base)
        except (Incompatible, InputError) as exc:
            return replace(exc.failure,work=graph.work)
        except (KeyError,IndexError,ValueError,TypeError) as exc:
            return Failure("REJECTED","schema","lower",work=graph.work,actual=str(exc))


class CostModel(Preparation):
    def compile(self,prepared,training):
        if isinstance(prepared,Failure):
            return prepared
        registry = prepared.require_registry(self.registry)
        if isinstance(registry,Failure):
            return registry
        graph = prepared.graph
        try:
            graph = graph.at(training.get("sequence",0),training.get("attempt",0))
        except KeyError:
            return Failure("REJECTED","attempt","compile",work=prepared.work)
        return PlanCompiler(prepared,registry=registry).lower(graph,training)
