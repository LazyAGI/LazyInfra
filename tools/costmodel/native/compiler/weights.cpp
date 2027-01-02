#include "compiler/passes.hpp"

namespace costmodel::flow {

static NameSet owners(const PartitionedIR& ir, const std::string& option) {
    auto names = selection(ir.training, option);
    const auto& known = ir.model->owners;
    if (ir.training.contains(option) && ir.training.at(option) == Json::array({"*"})) {
        return {known.begin(), known.end()};
    }
    for (const auto& id : names) {
        CM_CHECK(ir.model->parameters.contains(id), "unknown owner in ", option, ": ", id);
    }
    return names;
}

Weights::Weights(PartitionedIRBuilder& b)
    : builder(b), mesh(b.graph().mesh),
      unsharded(owners(b.graph(), "unsharded")), retain(owners(b.graph(), "retain_forward")),
      release(owners(b.graph(), "release_after_recompute")), frozen(selection(b.graph().training, "freeze")) {
    for (const auto& id : release) {
        CM_CHECK(!retain.contains(id), "conflicting recovery lifetimes for ", id);
    }
    CM_REQUIRE(PartitionError, unsharded.empty() || mesh.zero != 3,
               "ZeRO-3 requires all owners to be partitioned");
    parameters.reserve(b.graph().model->owners.size());
    for (const auto& node : b.graph().model->nodes) {
        for (const auto& port : node.need) {
            if (node.params.contains(port)) required.insert(node.params.at(port));
        }
    }
}

static Int ceil_div(Int n, Int d) { return n / d + (n % d != 0); }

// Shard the TP-local operand. Independent pending reductions survive a scatter.
static LocalTensorSpec partition(const LocalTensorSpec& spec, const Mesh& mesh,
                                 const std::string& group, std::optional<Int> axis) {
    Int degree = mesh.degree(group);
    Shape dims = axis ? spec.local(mesh) : Shape{spec.size(mesh)};
    auto& width = dims.at(axis.value_or(0));
    Int alignment = axis ? mesh.gtp_alignment : 1;
    CM_REQUIRE(PartitionError, alignment || width % degree == 0, "GTP axis ", axis.value_or(0), " of width ",
               width, " is not divisible by ", degree, ", specify gtp_alignment for padding");
    Int block = checked_mul(degree, std::max<Int>(alignment, 1));
    width = checked_mul(ceil_div(width, block), block);
    Layout layout;
    for (const auto& [g, place] : spec.layout) {
        if (place == "P" && g != group) layout[g] = place;
    }
    layout[group] = "S" + std::to_string(axis.value_or(0));
    return {{std::move(dims), spec.logical.dtype}, std::move(layout), spec.stage};
}

std::string Weights::storage_group(const std::string& id) const {
    auto group = mesh.weight_group();
    if (unsharded.contains(id) ||
        (group == "gtp_remat" && !builder.graph().model->parameters.at(id).remat_axis))
        return {};
    return group;
}

std::string Weights::scatter_group(const std::string& id) const {
    return mesh.zero == 2 ? "dp" : storage_group(id);
}

LocalId Weights::register_owner(const Node& node, const std::string& port, const LocalTensorSpec& spec) {
    const auto& id = node.params.at(port);
    const auto& meta = builder.graph().model->parameters.at(id);
    auto axis = port == node.schema->primary ? node.schema->remat_axis : std::nullopt;
    CM_CHECK(meta.remat_axis == axis, id, ": owner shard axis mismatch");
    auto [index, fresh] = indices.try_emplace(id, parameters.size());
    if (!fresh) {
        const auto& original = parameters.at(index->second);
        auto shared = original.operand;
        shared.stage = spec.stage;
        CM_REQUIRE(PartitionError, shared == spec, "incompatible shared layout for ", id);
        return original.resident;
    }
    CM_CHECK(meta.version >= 0, "invalid parameter version");
    auto& param = parameters.emplace_back();
    param.operand = spec;
    param.group = storage_group(id);
    if (param.group == "gtp_remat") {
        const Int rank = spec.logical.shape.size();
        CM_CHECK(axis && *axis >= -rank && *axis < rank, "invalid GTP axis for ", id);
        param.axis = *axis < 0 ? *axis + rank : *axis;
    }
    const bool sharded = !param.group.empty();
    auto resident = sharded ? partition(spec, mesh, param.group, param.axis) : spec;
    param.resident = builder.declare(id, std::move(resident), Origin::Parameter);
    builder.parameter(param.resident, param.resident, meta.version);
    const auto& storage = builder.value(param.resident);
    param.degree = sharded ? mesh.degree(param.group) : 1;
    param.payload_bytes = checked_mul(storage.bytes, param.degree);
    param.needs_gradient = required.contains(id);
    param.trainable = !frozen.contains(id);
    param.retain = retain.contains(id);
    Int count = storage.elements;
    if (mesh.zero == 1 || mesh.zero == 2) count = ceil_div(count, mesh.dp);
    param.optimizer_elements = param.needs_gradient ? count : 0;
    return param.resident;
}

LocalId Weights::restore(LocalParameter& param, const std::string& layer, Period period, Int stage) {
    const auto resident = param.resident;
    if (param.group.empty() && stage == param.operand.stage) return resident;
    const auto name = builder.value(resident).name;
    const bool keep = param.retain || param.group.empty();
    std::string scope = keep ? "" : layer;
    std::string epoch = period == Period::Forward ? "Forward" : "Reverse";
    if (period == Period::Backward && release.contains(name)) epoch = "Backward";
    if (keep) epoch = "Retained";
    RestoreKey key{resident, scope, epoch, stage};
    if (auto it = restorations.find(key); it != restorations.end()) return it->second;
    LocalId ref;
    if (stage != param.operand.stage) {
        auto source = restore(param, layer, period, param.operand.stage);
        auto copy = name + ".stage" + std::to_string(stage) + "." + std::to_string(param.copies.size());
        auto spec = param.operand;
        spec.stage = stage;
        ref = builder.declare(copy, std::move(spec));
        Phase send{"SendWeight." + copy, {"W"}, {"Copy"}};
        send.comm = {"SendRecv", "pp", builder.value(source).bytes};
        builder.emit(resident, send, {{"W", source}, {"Copy", ref}}, period);
        param.copies.push_back(ref);
    } else {
        auto index = std::to_string(param.restorations.size());
        ref = builder.declare(name + ".full" + index, param.operand);
        Phase gather{std::string("GatherWeight.") + period_name(period) + "." + index, {"Shard"}, {"W"}};
        gather.comm = {"AllGather", param.group, param.payload_bytes};
        builder.emit(resident, gather, {{"Shard", resident}, {"W", ref}}, period);
        param.restorations.push_back({ref, std::move(scope), std::move(epoch)});
    }
    auto slot = builder.value(resident).storage;
    builder.parameter(ref, resident, builder.graph().storage.at(slot.index).version);
    restorations.emplace(std::move(key), ref);
    return ref;
}

void Weights::bind_reads(NodeId id, Int stage, const Phase& phase, Bindings& refs, Period period) {
    const auto& node = builder.graph().model->nodes.at(id.index);
    if (node.params.empty()) return;
    auto bind = [&](const std::string& port) {
        if (!node.params.contains(port)) return;
        auto& param = parameters.at(indices.at(node.params.at(port)));
        auto ref = restore(param, node.layer, period, stage);
        refs.at(port) = ref;
        if (period == Period::Forward && !param.compute) param.compute = ref;
    };
    for (const auto& read : phase.reads)
        if (read.count) bind(read.ref);
    for (const auto& [key, view] : phase.aliases) bind(view.source);
}

LocalId Weights::synchronize(LocalId owner, LocalId grad, Names groups) {
    const auto& name = builder.value(owner).name;
    const auto& param = parameters.at(indices.at(name));
    const auto scatter = scatter_group(name);
    CM_REQUIRE(PartitionError, scatter.empty() || has(groups, scatter), name,
               ": missing distinct-data gradient contributions on ", scatter);
    // Independent reductions precede sharding. Replica synchronization consumes the shard.
    auto order = [&](const auto& g) { return g == "replica" ? 2 : int(g == scatter); };
    std::stable_sort(groups.begin(), groups.end(), [&](const auto& a, const auto& b) {
        return order(a) < order(b);
    });
    for (const auto& group : groups) {
        const auto& source = builder.value(grad);
        CM_CHECK(source.spec.at(group) == "P", "unexpected gradient reduction on ", group);
        bool shard = group == scatter;
        auto dest = shard ? partition(source.spec, mesh, group, param.axis) : source.spec.place(group, "R");
        Int bytes = source.bytes;
        auto result = builder.new_gradient(owner, std::move(dest));
        if (shard) bytes = checked_mul(builder.value(result).bytes, mesh.degree(group));
        Phase sync{"Sync." + group, {"Partial"}, {"Grad"}};
        sync.comm = {shard ? "ReduceScatter" : "AllReduce", group, bytes};
        builder.emit(owner, sync, {{"Partial", grad}, {"Grad", result}}, Period::Wgrad);
        grad = result;
    }
    return grad;
}

}  // namespace costmodel::flow
