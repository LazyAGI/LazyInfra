#include "compiler/builder.hpp"

namespace costmodel::flow {

PartitionedIRBuilder::PartitionedIRBuilder(Model model, const Mesh& mesh, const Json& training)
    : ir{std::move(model), mesh, training} {
    ir.policies = declared_sites(*ir.model, mesh);
    const auto nodes = ir.model->nodes.size();
    const auto values = ir.model->tensors.size() + ir.model->parameters.size();
    names.reserve(2 * values);
    ir.values.reserve(2 * values);
    ir.storage.reserve(2 * values);
    ir.nodes.reserve(nodes);
    ir.phases.reserve(3 * nodes);
    phase_ids.reserve(3 * nodes);
}

LocalId PartitionedIRBuilder::lookup(const std::string& name) const {
    auto it = names.find(name);
    CM_CHECK(it != names.end(), "unknown value ", name);
    return it->second;
}

LocalId PartitionedIRBuilder::declare(std::string name, LocalTensorSpec spec, Origin origin) {
    LocalId id{ir.values.size()};
    CM_CHECK(!name.empty() && names.emplace(name, id).second, "duplicate value ", name);
    CM_REQUIRE(PartitionError, spec.stage >= 0 && spec.stage < ir.mesh.pp, "invalid stage for ", name,
               " at explicit boundary, pp=", ir.mesh.pp);
    auto& out = ir.values.emplace_back();
    out.name = std::move(name);
    out.spec = std::move(spec);
    out.local = out.spec.local(ir.mesh);
    out.elements = prod(out.local);
    out.bytes = nbytes(out.elements, out.spec.logical.dtype);
    if (origin != Origin::Pending) allocate(id, origin);
    return id;
}

LocalId PartitionedIRBuilder::new_gradient(LocalId target, LocalTensorSpec spec, bool seed) {
    auto ref =
        declare("d" + std::to_string(gradients++), std::move(spec), seed ? Origin::Seed : Origin::Pending);
    ir.values.at(ref.index).gradient_of = target;
    return ref;
}

void PartitionedIRBuilder::gradient(LocalId target, LocalId result) {
    CM_CHECK(value(result).gradient_of == target, "gradient target mismatch");
    ir.values.at(target.index).gradient = result;
}

void PartitionedIRBuilder::parameter(LocalId ref, LocalId owner, Int version) {
    auto& w = ir.values.at(ref.index);
    w.parameter = owner;
    ir.storage.at(w.storage.index).version = version;
}

LocalId PartitionedIRBuilder::replay(LocalId original) {
    auto id = declare("re." + value(original).name, value(original).spec);
    ir.values.at(original.index).replay = id;
    ir.values.at(id.index).replay_of = original;
    return id;
}

Bindings PartitionedIRBuilder::replayed_ports(NodeId node) const {
    auto ports = ir.nodes.at(node.index).ports;
    for (auto& [port, ref] : ports) {
        if (ref && value(ref).replay) ref = value(ref).replay;
    }
    return ports;
}

void PartitionedIRBuilder::node(NodeId id, Int stage, Bindings refs) {
    CM_CHECK_EQ(id.index, ir.nodes.size(), "out of order node");
    const auto& op = ir.model->nodes.at(id.index);
    for (int i : op.schema->metadata) {
        const auto& port = op.schema->inputs.at(i);
        if (auto ref = refs.at(port)) {
            ir.values.at(ref.index).uses.push_back({{}, port, UseKind::Spec, id});
        }
    }
    ir.nodes.push_back({stage, std::move(refs), {}});
}

void PartitionedIRBuilder::allocate(LocalId ref, Origin origin, StepId producer) {
    auto& out = ir.values.at(ref.index);
    CM_CHECK(!out.storage, "multiple writes to ", out.name);
    out.storage = AllocationId{ir.storage.size()};
    out.strides = strides(out.local);
    out.origin = origin;
    out.producer = producer;
    ir.storage.push_back({ref, out.bytes, out.spec.stage});
}

void PartitionedIRBuilder::alias(LocalId ref, LocalId source, const View& view, StepId producer) {
    auto& src = ir.values.at(source.index);
    auto& out = ir.values.at(ref.index);
    CM_CHECK(src.storage && src.producer != producer, "missing or cyclic alias ", src.name);
    CM_CHECK(!out.storage, "multiple writes to ", out.name);
    CM_CHECK_EQ(out.spec.logical.dtype, src.spec.logical.dtype, "view dtype mismatch");
    CM_CHECK_EQ(out.spec.stage, src.spec.stage, "cross-stage view");
    const auto dense = strides(src.local);
    out.strides = view.strides.empty() ? dense : view.strides;
    CM_CHECK_EQ(out.strides.size(), out.local.size(), "view rank mismatch");
    CM_CHECK(view.offset >= 0, "negative view offset");
    Int last = view.offset;
    for (size_t i = 0; i < out.local.size(); ++i) {
        CM_CHECK(out.strides[i] >= 0, "negative view stride");
        if (out.elements) last = checked_add(last, checked_mul(out.local[i] - 1, out.strides[i]));
    }
    CM_CHECK(!out.elements || last < src.elements, "view exceeds parent ", src.name);
    out.offset = checked_add(src.offset, view.offset);
    if (src.elements && src.strides != dense) {
        // Decode logical steps in the immediate parent. A carry across a pitched
        // dimension would make the result non-affine and require a copy.
        Shape extent(dense.size());
        auto translate = [&](Int delta, Int steps) {
            Int physical = 0;
            for (size_t i = 0; i < dense.size(); ++i) {
                Int coord = delta / dense[i];
                delta %= dense[i];
                extent[i] = checked_add(extent[i], checked_mul(steps, coord));
                CM_CHECK(!out.elements || extent[i] < src.local[i], "view crosses non-contiguous dimension");
                physical = checked_add(physical, checked_mul(coord, src.strides[i]));
            }
            return physical;
        };
        out.offset = checked_add(src.offset, translate(view.offset, 1));
        if (out.strides == dense) {
            // An unchanged axis inherits its physical pitch even for a singleton or empty slice.
            for (size_t i = 0; i < out.local.size(); ++i)
                CM_CHECK(!out.elements || out.local[i] <= src.local[i] - extent[i], "view exceeds parent");
            out.strides = src.strides;
        } else if (out.elements) {
            for (size_t i = 0; i < out.local.size(); ++i)
                out.strides[i] = translate(out.strides[i], out.local[i] - 1);
        }
    }
    out.origin = Origin::Phase;
    out.producer = producer;
    out.alias_of = source;
    out.storage = src.storage;
    src.uses.push_back({producer, view.source, UseKind::Alias, {}});
}

void PartitionedIRBuilder::access(LocalPhase& phase, const Access& a, LocalId ref, bool write) {
    CM_CHECK(ref && a.count > 0, phase.id(), ": invalid access to ", a.ref);
    StepId id{ir.phases.size()};
    if (write) allocate(ref, Origin::Phase, id);
    auto& item = ir.values.at(ref.index);
    CM_CHECK(item.storage && (write || item.producer != id), phase.id(), ": missing ", item.name);
    Int elements = a.elements.value_or(item.elements);
    CM_CHECK(!write || a.region != "full" || elements == item.elements, "incomplete write to ", item.name);
    Int bytes = checked_mul(a.count, nbytes(elements, item.spec.logical.dtype));
    auto& list = write ? phase.writes : phase.reads;
    list.push_back({a.ref, ref, a.count, a.region, elements, bytes});
    if (write) {
        phase.write_bytes = checked_add(phase.write_bytes, bytes);
    } else {
        phase.read_bytes = checked_add(phase.read_bytes, bytes);
        phase.dependencies.push_back(ref);
        item.uses.push_back({id, a.ref, UseKind::Read, {}});
    }
}

void PartitionedIRBuilder::emit(PhaseOwner owner, const Phase& phase, const Bindings& refs, Period period) {
    LocalPhase step;
    if (auto node = std::get_if<NodeId>(&owner)) {
        step.node = *node;
        step.owner = ir.model->nodes.at(node->index).id;
    } else {
        step.owner = value(std::get<LocalId>(owner)).name;
    }
    step.name = period == Period::Recompute && step.node ? "Recompute" : phase.name;
    step.period = period;
    step.compute = phase.compute;
    step.workspace = phase.workspace;
    step.estimate = phase.estimate;
    step.comm = phase.comm;
    step.reads.reserve(phase.reads.size());
    step.writes.reserve(phase.writes.size());
    step.dependencies.reserve(phase.reads.size() + phase.aliases.size());
    for (const auto& a : phase.reads)
        if (a.count) access(step, a, refs.at(a.ref), false);
    if (phase.pre_gather_layout) {
        LocalPhase gather;
        gather.node = step.node;
        gather.route_gather = true;
        gather.owner = step.owner;
        gather.name = step.name;
        gather.period = period;
        gather.comm = {"AllGather", ir.model->nodes.at(step.node.index).schema->gather_group};
        step.name += ".Route";
        for (const auto& a : phase.writes) {
            const auto& full = value(refs.at(a.ref));
            auto compact = full.spec;
            compact.layout = *phase.pre_gather_layout;
            gather.comm.bytes = checked_add(gather.comm.bytes, full.bytes);
            auto ref = declare(full.name + ".route", std::move(compact));
            access(step, a, ref, true);
        }
        record(std::move(step));
        for (auto& part : ir.phases.back().writes) access(gather, part.port, part.ref, false);
        step = std::move(gather);
    }
    for (const auto& a : phase.writes)
        if (a.count) access(step, a, refs.at(a.ref), true);
    for (const auto& [dest, view] : phase.aliases) {
        LocalId src = refs.at(view.source), out = refs.at(dest);
        CM_CHECK(src && out, "absent alias port at ", step.id());
        alias(out, src, view, StepId{ir.phases.size()});
        step.aliases.emplace_back(out, src);
        step.dependencies.push_back(src);
    }
    record(std::move(step));
}

// A highly shared parameter may have thousands of inputs. Bind the IDs directly.
void PartitionedIRBuilder::sum(LocalId target, const std::vector<LocalId>& inputs, LocalId result) {
    LocalPhase step;
    step.owner = value(target).name;
    step.name = "GradSum";
    step.period = Period::Backward;
    const auto& out = value(result);
    step.compute = cuda(checked_mul(out.elements, inputs.size() - 1), out.spec.logical.dtype);
    step.reads.reserve(inputs.size());
    step.dependencies.reserve(inputs.size());
    for (auto ref : inputs) access(step, value(ref).name, ref, false);
    access(step, out.name, result, true);
    record(std::move(step));
}

void PartitionedIRBuilder::record(LocalPhase step) {
    StepId id{ir.phases.size()};
    // A user backward phase may share a name with an inserted recompute step.
    while (!phase_ids.insert(step.id()).second) {
        CM_CHECK(step.node && step.period == Period::Backward &&
                     (step.name.ends_with("Recompute") || step.name.ends_with("Recompute.Route")),
                 "duplicate phase ", step.id());
        step.name = "Backward." + step.name;
    }
    if (!step.reads.empty())
        step.stage = value(step.reads.front().ref).spec.stage;
    else if (!step.writes.empty())
        step.stage = value(step.writes.front().ref).spec.stage;
    else if (!step.aliases.empty())
        step.stage = value(step.aliases.front().first).spec.stage;
    auto& deps = step.dependencies;
    std::sort(deps.begin(), deps.end(), [&](LocalId a, LocalId b) { return value(a).name < value(b).name; });
    deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
    if (!step.comm.kind.empty()) {
        if (auto key = bind_communication(ir, step)) ir.policies.at(*key).push_back(id);
        if (!step.writes.empty() && step.writes.front().padding_bytes) {
            const auto& dst = value(step.writes.front().ref);
            ir.storage.at(dst.storage.index).capacity = step.writes.front().bytes;
        }
    }
    if (step.node) ir.nodes.at(step.node.index).phases.push_back(id);
    ir.phases.push_back(std::move(step));
}

std::shared_ptr<const PartitionedIR> PartitionedIRBuilder::publish(std::vector<LocalParameter> parameters,
                                                              Stats stats) {
    CM_CHECK_EQ(ir.nodes.size(), ir.model->nodes.size(), "incomplete lowering");
    for (const auto& v : ir.values) {
        CM_CHECK(v.storage, "missing write for ", v.name);
        if (v.origin != Origin::Phase || v.gradient_of) continue;
        for (const auto& [group, placement] : v.spec.layout) {
            if (placement != "P") continue;
            CM_REQUIRE(PartitionError,
                       std::any_of(v.uses.begin(), v.uses.end(),
                                   [](const auto& use) { return use.kind == UseKind::Read; }),
                       v.name, ": unresolved Partial output on ", group);
        }
    }
    ir.parameters = std::move(parameters);
    ir.stats = std::move(stats);
    return std::make_shared<const PartitionedIR>(std::move(ir));
}

} // namespace costmodel::flow
