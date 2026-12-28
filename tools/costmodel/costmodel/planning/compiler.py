"""Compiler entry points. Preview and compilation share a single immutable decision pass."""
from collections.abc import Mapping
from functools import lru_cache
from itertools import product
from dataclasses import replace

from ..common.contracts import Failure, Incompatible, InputError, FrozenRecord, digest, freeze, require
from ..model.operators import default_registry
from ..task.prepare import CostModel as Preparation, compatible_catalog
from .communication import CommunicationPlanner, select
from .columns import holding
from .ir import DependencyBuilder, PlanVerifier
from .layout import LayoutPlanner, selection
from .lowering import KernelPlanner
from .recovery import recover


class Decision(FrozenRecord):
    family: str
    key: object
    options: tuple
    condition: object = None


class PlanPreview(FrozenRecord):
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
    except (LookupError, TypeError, ValueError, AttributeError) as exc:
        raise Incompatible("schema", location, str(exc)) from exc


def _pending(key, rules, family, node):
    require(rules or node.traits.get("control"),"missing_implementation",(family,key,node.op),pending=True)
    if len(rules)>1:
        options = tuple((r["id"], r["version"]) for r in rules)
        return Decision(family, key, options, node.op)


def task_key(prediction, graph, selected=None):
    if selected is None:
        selected = graph.metadata.get("sequence", 0), graph.metadata.get("attempt", 0)
    return digest((prediction, *selected, graph.fingerprint))


def _memoize(operation, capacity):
    # Nested bool/int values compare equal in Python but differ in validated schemas.
    @lru_cache(capacity)
    def lookup(_signature, args):
        return operation(*args)
    return lambda *args: lookup(digest(args), args)


class PlanCompiler:
    def __init__(self,prepared=None,*,catalog=None,workload=None,machine=None,registry=None):
        self.registry = registry or default_registry()
        self.prepared = prepared
        if prepared is not None:
            catalog,workload,machine = prepared.catalog,prepared.workload,prepared.machine
        elif catalog:
            catalog = compatible_catalog(catalog, self.registry)
        self.catalog = catalog
        self.layout = LayoutPlanner(catalog, workload, tuple(machine.devices) if machine else ())
        self.kernel = KernelPlanner(registry=self.registry)
        self.communication = CommunicationPlanner(machine)
        self._partitions = None

    def preview(self,graph,branch):
        try:
            require(isinstance(branch, Mapping), "schema", "training")
            with holding("graph.preview", 2048 * len(graph.calls), ordinary="row_block" not in branch):
                result = self._preview(graph, freeze(branch))
            if isinstance(result, PlanPreview) and result.decisions and self._partitions is None:
                # Branch-local caches belong to this compiler's fixed catalog, devices and registry.
                self._partitions = _memoize(self.layout.partition, 4)
                kernel = self.kernel.default
                kernel.requirements = _memoize(kernel.requirements, 4096)
                kernel.describe = _memoize(kernel.describe, 4096)
                self.communication.launches = _memoize(self.communication.launches, 1024)
            return result
        except (Incompatible, InputError) as exc:
            return replace(exc.failure,work=graph.work)
        except (LookupError, TypeError, ValueError, AttributeError) as exc:
            return Failure("REJECTED","schema","preview",work=graph.work,actual=str(exc))

    def _partition(self, graph, training, supplied):
        if self._partitions is None:
            return self.layout.partition(graph, training, supplied)
        # Kernel, storage and exchange choices apply downstream of layout.
        config = dict(training)
        later = {k: config.pop(k) for k in ("algorithms", "implementations", "policy") if k in config}
        result = self._partitions(graph, freeze(config), freeze(supplied))
        if not later or isinstance(result, Failure):
            return result
        return replace(result, mesh=replace(result.mesh, config={**result.mesh.config, **later}))

    def _preview(self,graph,branch):
        for field in ("layouts", "implementations", "algorithms", "locked", "policy"):
            require(isinstance(branch.get(field, {}), Mapping), "schema", field)
        if self.prepared:
            self.prepared.device_count(branch)
        visited = set()
        history = []
        sharded = None
        while True:
            state = digest(branch)
            require(state not in visited,"conflict","compiler",tuple(history),state)
            visited.add(state)
            if sharded is None:
                inputs = self.prepared.layouts(graph,branch) if self.prepared else (branch,{})
                try:
                    sharded = _step("layout", self._partition, graph, *inputs)
                except Incompatible as exc:
                    if exc.failure.reason != "unbound" or exc.failure.location != "layouts":
                        raise
                    decisions = [_pending(n.id.index,options,"layouts",n) for n,options in exc.failure.required]
                    return PlanPreview(branch, decisions, history, source=graph.metadata.get("source", "synthetic"))
                if isinstance(sharded,Failure):
                    return sharded
            implementations = branch.get("implementations",{})
            choices = {}
            for key,local in sharded.calls.items():
                if selection(implementations,local.node,local.rank) is None:
                    opts = local.kernels(self.catalog)
                    item = _pending((key[0],key[2]),opts,"implementations",local.node)
                    if item:
                        choices[item] = None
            if choices:
                return PlanPreview(branch, tuple(choices), history,
                                   sharded=sharded, source=sharded.source)
            reads = _step("kernels", self.kernel.requirements, sharded, implementations)
            policies = branch.get("policies",())
            policy = branch.get("policy",{})
            require(isinstance(policies, tuple) and all(isinstance(p, Mapping) for p in policies), "schema", "policy")
            if policies and "policy" not in branch:
                return PlanPreview(branch,(Decision("policy","policy",policies,"read_sets"),),
                                   history,sharded=sharded,source=sharded.source)
            require(not policies or policy in policies,"incompatible","policy")
            if branch.get("recompute") == "full" and "row_block" in sharded.mesh.config:
                policy = dict(policy, mode="group",size=len(sharded.mesh.stages),entire_groups=True)
            recovery = _step("remat", recover, sharded, reads, policy)
            requests = self.communication.requests(recovery)
            algorithms = branch.get("algorithms",{})
            decisions = []
            selected = {}
            for req in requests:
                try:
                    selected[req.position] = select(req,self.catalog,algorithms)
                except Incompatible as exc:
                    if exc.failure.reason != "unbound":
                        raise
                    decisions.append(Decision("algorithms",req.position,exc.failure.required,
                                              (req.kind,req.members,req.attributes.get("scope"))))
            requirements = (*selected.values(),*(e.implementation for e in reads.entries.values()))
            phases = (("layouts","partition"),("implementations","requirements"))
            for spec,(field,phase) in product(requirements,phases):
                required = spec.get("requires",{}).get(field,{})
                active = branch.get(field,{})
                changes = {k:v for k,v in required.items() if active.get(k) != v}
                if not changes:
                    continue
                require(changes.keys().isdisjoint(branch.get("locked",{}).get(field,())),
                        "conflict",field,required)
                history.append((phase,state,spec["id"],required))
                branch = freeze({**branch,field:{**active,**required}})
                if phase=="partition":
                    sharded = None
                else:
                    mesh = sharded.mesh
                    sharded = replace(sharded, mesh=replace(mesh, config={**mesh.config, field: branch[field]}))
                break
            else:
                if decisions:
                    return PlanPreview(branch,decisions,history,recovery,sharded=sharded,source=sharded.source)
                exchanges = self.communication.number(requests,self.catalog,algorithms,
                                                      sharded.mesh.migrations,sharded.source,selected)
                return PlanPreview(branch,(),history,recovery,exchanges,sharded,sharded.source)

    def lower(self,graph,training):
        preview = self.preview(graph,training)
        if isinstance(preview,Failure):
            return preview
        if preview.decisions:
            return Failure("PENDING","unbound","compiler",work=graph.work,required=preview.decisions)
        try:
            ordinary = "row_block" not in preview.sharded.mesh.config
            with holding("graph.lower", 4096 * len(preview.sharded.calls), ordinary=ordinary):
                task = task_key(self.prepared.keys.prediction if self.prepared else self.catalog.fingerprint, graph)
                builder = DependencyBuilder(self.communication.machine)
                kernels = self.kernel.lower(preview.recovery, preview.exchanges)
                base = builder.connect(preview.recovery, kernels, preview.exchanges, task, preview.training)
                return PlanVerifier().checkBase(base)
        except (Incompatible, InputError) as exc:
            return replace(exc.failure,work=graph.work)
        except (KeyError,IndexError,ValueError,TypeError) as exc:
            return Failure("REJECTED","schema","lower",work=graph.work,actual=str(exc))


class CostModel(Preparation):
    def compile(self,prepared,training):
        registry = self._registry(prepared)
        if isinstance(registry,Failure):
            return registry
        graph = prepared.graph
        if not isinstance(training, Mapping):
            return Failure("REJECTED","schema","training",work=prepared.work)
        try:
            graph = graph.at(training.get("sequence",0),training.get("attempt",0))
        except (KeyError, TypeError):
            return Failure("REJECTED","attempt","compile",work=prepared.work)
        return PlanCompiler(prepared,registry=registry).lower(graph,training)
