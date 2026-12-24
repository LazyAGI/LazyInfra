"""Compiler entry points. Preview and compilation share a single immutable decision pass."""
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from .communication import CommunicationPlanner, select
from .contracts import Failure, InputError, Record, digest, freeze
from .ir import BasePlan, DependencyBuilder, PlanVerifier
from .layout import CONTROL, LINEAR, LayoutPlanner, selection
from .lowering import KernelPlanner
from .mesh import Incompatible, require
from .ops import default_registry
from .prepare import CostModel as Preparation
from .recovery import RematPlanner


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


def _pairs(options):
    return tuple((r["id"],r["version"]) for r in options)


def _pending(key, rules, family, op):
    if not rules and op not in CONTROL:
        raise Incompatible("missing_implementation",(family,key,op),pending=True)
    if len(rules)>1:
        return Decision(family,key,_pairs(rules),op)


class PlanCompiler:
    def __init__(self,prepared=None,*,catalog=None,workload=None,machine=None,registry=None):
        self.registry = registry or default_registry()
        self.prepared = prepared
        if prepared is not None:
            catalog,workload,machine = prepared.catalog,prepared.workload,prepared.machine
        self.catalog = catalog
        self.layout = LayoutPlanner(catalog,workload,tuple(machine.devices) if machine else ())
        self.kernel = KernelPlanner(registry=self.registry)
        self.communication = CommunicationPlanner(machine)

    def preview(self,graph,branch):
        try:
            return self._preview(graph,freeze(branch))
        except Incompatible as exc:
            return replace(exc.failure,work=graph.work)
        except InputError as exc:
            return replace(exc.failure,work=graph.work)
        except (KeyError,IndexError,TypeError,ValueError) as exc:
            return Failure("REJECTED","schema","preview",work=graph.work,actual=str(exc))

    def _preview(self,graph,branch):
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
                        if node.forward is not None and node.op in LINEAR:
                            parent = graph.calls[node.forward.index]
                            chosen = selection(layouts,parent)
                            if chosen:
                                kind = self.catalog.rules[chosen].get("kind","replicated")
                                opts = tuple(o for o in opts if o.get("kind","replicated")==kind)
                            elif len(self.catalog.layouts(parent.key)) > 1:
                                continue
                        item = _pending(node.id.index,opts,"layouts",node.op)
                        if item:
                            decisions.append(item)
                if decisions:
                    return PlanPreview(branch,decisions,history)
                sharded = self.layout.partition(graph,branch)
                if isinstance(sharded,Failure):
                    return sharded
            implementations = branch.get("implementations",{})
            for key,local in sharded.calls.items():
                if selection(implementations,local.node,local.rank) is None:
                    opts = self.catalog.kernels(local,local.device)
                    item = _pending((key[0],key[2]),opts,"implementations",local.op)
                    if item and item not in decisions:
                        decisions.append(item)
            if decisions:
                return PlanPreview(branch,decisions,history,sharded=sharded)
            reads = self.kernel.requirements(sharded,implementations)
            if isinstance(reads,Failure):
                return reads
            policies = branch.get("policies",())
            if policies and "policy" not in branch:
                return PlanPreview(branch,(Decision("policy","policy",policies,"read_sets"),),
                                   history,sharded=sharded)
            policy = branch.get("policy",{})
            require(not policies or policy in policies,"incompatible","policy")
            recovery = RematPlanner().rewrite(sharded,reads,policy)
            if isinstance(recovery,Failure):
                return recovery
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
            kernels = self.kernel.lower(preview.recovery,preview.exchanges)
            if isinstance(kernels,Failure):
                return kernels
            task = digest((self.prepared.keys.prediction if self.prepared else self.catalog.fingerprint,
                           graph.metadata.get("sequence",0),graph.metadata.get("attempt",0),digest(graph)))
            base = DependencyBuilder().connect(preview.recovery,kernels,preview.exchanges,
                                               task,preview.training)
            return PlanVerifier().checkBase(base)
        except Incompatible as exc:
            return replace(exc.failure,work=graph.work)
        except InputError as exc:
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
