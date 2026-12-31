#include "rank/builder.hpp"

namespace costmodel::rank {
namespace {

vector<LocalId> results(const PartitionedIR& ir) {
    const auto& model = *ir.model;
    vector<bool> active(model.tensors.size()), cut(model.tensors.size());
    auto id = [&](const string& name) { return model.ids.at(name).index; };
    for (const auto& ref : model.seeds) active.at(id(ref)) = true;
    for (const auto& ref : model.goals.stop) {
        cut.at(id(ref)) = true;
        active.at(id(ref)) = false;
    }
    for (auto it = model.nodes.rbegin(); it != model.nodes.rend(); ++it) {
        const auto& op = *it;
        auto live = [&](const auto& out) {
            return active.at(id(out.second)) && flow::has(op.dy, "d" + out.first);
        };
        if (!std::ranges::any_of(op.outputs, live)) continue;
        for (const auto& [port, ref] : op.inputs) {
            if (!flow::has(op.need, port) || cut.at(id(ref))) continue;
            bool written = op.backward && std::ranges::any_of(*op.backward, [&](const flow::Phase& p) {
                return p.aliases.contains("d" + port) ||
                       std::ranges::find(p.writes, "d" + port, &flow::Access::ref) != p.writes.end();
            });
            CM_CHECK(written, "missing backward write ", op.path, " ", port);
            active.at(id(ref)) = true;
        }
    }
    vector<LocalId> result;
    for (const auto& name : model.exports)
        for (const auto& ref : flow::flatten(model.outputs.at(name)))
            result.push_back(LocalId{ir.value_index(ref)});
    for (const auto& input : model.goals.inputs) {
        auto ref = "@" + input;
        if (!active.at(id(ref))) continue;
        LocalId x{ir.value_index(ref)};
        auto grad = ir.value(x).gradient;
        CM_CHECK(grad && ir.value(grad).gradient_of == x, "missing requested input gradient ", ref);
        result.push_back(grad);
    }
    return result;
}

void check_states(const PartitionedIR& ir, const PartitionedIR& first) {
    CM_CHECK(ir.parameters.size() == first.parameters.size(), "parameter table changed");
    Big weights = 0, gradients = 0, optimizer = 0;
    for (size_t i = 0; i < ir.parameters.size(); ++i) {
        auto& p = ir.parameters[i];
        auto& w = ir.value(p.resident);
        auto& storage = ir.storage.at(w.storage.index);
        auto& prior = first.parameters[i];
        auto& ref = first.value(prior.resident);
        auto& param = ir.model->parameters.at(w.name);
        auto& origin = first.model->parameters.at(ref.name);
        CM_CHECK(w.origin == flow::Origin::Parameter && w.name == ref.name &&
                 param == origin && same_json(param.share, origin.share) && w.spec == ref.spec &&
                 p.operand == prior.operand && p.group == prior.group && p.axis == prior.axis &&
                 w.parameter == p.resident && storage.owner == p.resident && storage.version == param.version &&
                 storage.capacity == w.bytes && p.needs_gradient == bool(w.gradient) &&
                 p.needs_gradient == prior.needs_gradient && p.optimizer_elements == prior.optimizer_elements &&
                 p.trainable == prior.trainable, "inconsistent resident ", w.name);
        weights += storage.capacity;
        if (!p.needs_gradient) continue;
        const auto& grad = ir.value(w.gradient);
        CM_CHECK(grad.gradient_of == p.resident && grad.spec == first.value(ref.gradient).spec,
                 "missing or inconsistent final gradient ", w.name);
        gradients += ir.storage.at(grad.storage.index).capacity;
        if (p.trainable) optimizer += Big(8) * p.optimizer_elements;
    }
    const auto& summary = ir.summary();
    CM_CHECK(summary.at("resident_weight_bytes") == narrow(weights) &&
             summary.at("resident_gradient_bytes") == narrow(gradients) &&
             summary.at("optimizer_bytes") == narrow(optimizer), "resident totals differ from partition");
}

} // namespace

Builder::Builder(RequestContext& ctx, RankRequirements& q, const ParallelCandidate& candidate)
    : ctx(ctx), q(q), candidate(candidate), layout(candidate.mesh), queue(candidate.mesh.dp),
      registration(layout.size, absent), resident(layout.size), bindings(q.by_microbatch.size()) {
    q.ranks.resize(layout.size);
    for (auto replica : candidate.replica_by_microbatch) {
        ordinal.push_back(queue.at(replica).size());
        queue[replica].push_back(ordinal.size() - 1);
    }
}

const PartitionedIR& Builder::partition(Index m) const {
    return *q.partitions.at(q.by_microbatch.at(m));
}

Index Builder::allocate(Index rank, Bytes bytes, bool persistent, Index version) {
    Index block = q.allocations.size();
    q.allocations.push_back({rank, bytes, persistent});
    touches.emplace_back();
    referenced.push_back(false);
    values.push_back({block, version});
    return values.size() - 1;
}

Index Builder::create(const PartitionedIR& ir, Index rank, LocalId ref, bool persistent) {
    const auto& local = ir.value(ref);
    auto& storage = ir.storage.at(local.storage.index);
    CM_CHECK(storage.owner == ref && storage.capacity >= local.bytes && storage.version >= 0 &&
             storage.stage == local.spec.stage && layout.peer(rank, storage.stage) == rank,
             "invalid storage ", local.name, " rank ", rank);
    auto value = allocate(rank, storage.capacity, persistent, storage.version);
    if (local.origin != flow::Origin::Phase) {
        auto& v = values[value];
        v.initial = true;
        Bit end = Bit(local.elements) * flow::bits(local.spec.logical.dtype);
        if (end) touches[v.block].push_back({{0, end}, absent, v.version, Use::initial});
    }
    return value;
}

Index Builder::bind(Index m, Index rank, LocalId ref) {
    const auto& ir = partition(m);
    auto& table = bindings.at(m)[rank];
    if (auto it = table.find(ref.index); it != table.end()) return it->second;
    const auto& v = ir.value(ref);
    CM_CHECK(layout.peer(rank, v.spec.stage) == rank, "unbound cross-rank value ", v.name);
    Index value = absent;
    if (v.origin == flow::Origin::Parameter) {
        value = resident[rank].at(v.name).weight;
    } else if (v.alias_of) {
        const auto& src = ir.value(v.alias_of);
        CM_CHECK(src.storage == v.storage && v.producer, "invalid alias ", v.name);
        auto parent = values.at(bind(m, rank, v.alias_of));
        auto& transfer = ir.phase(v.producer).comm;
        if (transfer.kind == "Slice") {
            auto shard = v.spec.at(transfer.group);
            CM_CHECK(shard.starts_with("S"), "missing slice axis ", v.name);
            Int axis = std::stoll(shard.substr(1));
            if (axis < 0) axis += Int(v.local.size());
            CM_REQUIRE(CandidateRejected, axis != Int(v.local.size()) - 1 ||
                       v.spec.logical.segments.empty(), "ambiguous segmented slice ", v.name);
            parent.shift = narrow(Big(parent.shift) + Big(layout.position(transfer.group, rank)) *
                                  v.local.at(axis) * v.strides.at(axis));
        }
        value = values.size();
        values.push_back({parent.block, parent.version, parent.shift});
    } else if (v.gradient_of && ir.value(v.gradient_of).origin == flow::Origin::Parameter &&
               ir.value(v.gradient_of).gradient == ref) {
        auto& state = resident[rank].at(ir.value(v.gradient_of).name);
        CM_CHECK(state.gradient != absent, "missing resident gradient ", v.name);
        value = state.assigned ? create(ir, rank, ref, true) : state.gradient;
        state.assigned = true;
    } else {
        value = create(ir, rank, ref);
    }
    CM_CHECK(table.emplace(ref.index, value).second, "duplicate physical binding ", v.name);
    return value;
}

Index Builder::phase(Order position, Index rank, Index batch, const LocalPhase* op,
                     const string& role, Recipe work) {
    auto [it, fresh] = recipes.try_emplace({work.compute, work.workspace}, q.recipes.size());
    if (fresh) q.recipes.push_back(std::move(work));
    auto number = [](Index i) { return field(i == absent ? "-" : std::to_string(i)); };
    string path;
    string rule = role;
    if (op) {
        if (op->node) {
            auto& ir = batch == absent ? *q.partitions.front() : partition(batch);
            auto& node = ir.model->nodes.at(op->node.index);
            path += field(node.path);
            rule = node.op;
        }
        path += field(op->owner) + field(op->name) + field(flow::period_name(op->period));
        if (!op->comm.kind.empty() && op->comm.count)
            path += field(op->comm.group) + number(layout.position(op->comm.group, rank));
    }
    path += number(batch) + number(batch == absent ? absent : ordinal.at(batch)) +
            number(position.batch) + number(position.step) +
            number(position.call) + number(position.part) + field(role);
    Index index = q.phases.size();
    q.rules.push_back(std::move(rule));
    q.identities.push_back(std::move(path));
    order.push_back(position);
    auto& stage = q.phases.emplace_back();
    stage.rank = rank;
    stage.instance = index;
    stage.recipe = it->second;
    if (registration.at(rank) != absent) stage.predecessors.push_back(registration[rank]);
    return index;
}

void Builder::register_states() {
    const auto& first = *q.partitions.front();
    for (auto& part : q.partitions) check_states(*part, first);
    vector<vector<const flow::LocalParameter*>> states(first.mesh.pp);
    for (auto& param : first.parameters)
        states.at(first.value(param.resident).spec.stage).push_back(&param);
    for (Index r = 0; r < layout.size; ++r) {
        auto& params = states.at(layout.position("pp", r));
        if (params.empty()) continue;
        auto id = registration[r] = phase({}, r, absent, nullptr, "register");
        for (auto p : params) {
            const auto& w = first.value(p->resident);
            auto& storage = resident[r][w.name];
            storage.weight = create(first, r, p->resident, true);
            occupy(id, storage.weight);
            q.ranks[r].N += w.elements;
            if (p->needs_gradient) {
                storage.gradient = create(first, r, w.gradient, true);
                occupy(id, storage.gradient);
            }
            if (p->trainable && p->optimizer_elements)
                occupy(id, allocate(r, narrow(Big(p->optimizer_elements) * 8), true));
        }
    }
    resident_count = q.allocations.size();
    for (const auto& block : q.allocations) q.ranks[block.rank].W += block.bytes;
}

void Builder::local(const PartitionedIR& ir, const LocalPhase& op, Order pos, Index rank, Index m) {
    CM_CHECK(!op.send_bytes, op.id(), " traffic without collective");
    vector<Index> slots, offsets;
    for (auto* ports : {&op.reads, &op.writes}) {
        for (auto& a : *ports) {
            auto v = bind(m, rank, a.ref);
            slots.push_back(v);
            offsets.push_back(values[v].shift);
        }
    }
    auto task = pattern(ir, op, rank, offsets);
    auto id = phase(pos, rank, m, &op, "local", task->work);
    size_t index = 0;
    for (auto slot : task->dependencies) dependencies.emplace_back(slots.at(slot), id);
    for (const auto& port : task->reads) transfer(id, slots.at(index++), port, false);
    for (const auto& port : task->writes) {
        auto value = slots.at(index++);
        define(value, id);
        transfer(id, value, port, true);
    }
    for (auto [dst, src] : op.aliases) {
        dependencies.emplace_back(bind(m, rank, src), id);
        define(bind(m, rank, dst), id);
    }
    CM_CHECK(index == slots.size(), "mismatched pattern ", op.id());
}

void Builder::retain(Index m, Index rank, LocalId ref, Index& publication) {
    const auto& v = partition(m).value(ref);
    auto value = bind(m, rank, ref);
    auto& item = values.at(value);
    auto block = item.block;
    CM_CHECK(item.initial || item.producer != absent, "missing result ", v.name, " batch ", m,
             " rank ", rank);
    q.allocations[block].persistent = true;
    for (auto range : full_spans(v, item.shift, false))
        touches[block].push_back({range, absent, item.version, Use::pin});
    if (referenced.at(block)) return;
    if (item.producer == absent && publication == absent)
        publication = phase({m + 1, 0}, rank, m, nullptr, "publish");
    occupy(item.producer == absent ? publication : item.producer, value, true);
}

void Builder::retain_results() {
    vector<vector<LocalId>> outputs;
    for (const auto& ir : q.partitions) outputs.push_back(results(*ir));
    for (Index m = 0; m < q.by_microbatch.size(); ++m) {
        std::unordered_map<Index, Index> publications;
        for (auto ref : outputs[q.by_microbatch[m]]) {
            auto stage = partition(m).value(ref).spec.stage;
            for (auto rank : layout.ranks(candidate.replica_by_microbatch[m], stage)) {
                auto& id = publications.try_emplace(rank, absent).first->second;
                retain(m, rank, ref, id);
            }
        }
    }
}

void Builder::summarize() {
    vector<Index> last(q.allocations.size(), absent);
    for (Index id = 0; id < q.phases.size(); ++id) {
        const auto& p = q.phases[id];
        const auto& work = q.recipes.at(p.recipe);
        auto& rank = q.ranks.at(p.rank);
        Big bytes = work.workspace;
        for (auto* ports : {&p.reads, &p.writes})
            for (auto& a : *ports) {
                auto& block = q.allocations.at(a.allocation);
                CM_CHECK(block.rank == p.rank && a.offset <= block.bytes && a.bytes <= block.bytes - a.offset,
                         "out of bounds access at ", q.identities.at(p.instance));
                rank.hbm += a.bytes;
                if (last[a.allocation] == id || a.allocation < resident_count) continue;
                bytes += block.bytes;
                last[a.allocation] = id;
            }
        if (bytes > rank.U) rank.U = bytes;
        if (work.slots > rank.slots) rank.slots = work.slots;
        for (const auto& [name, operations] : work.compute) rank.compute[name] += operations;
    }
    if (ctx.constraints) {
        auto& rate = ctx.constraints->state_bytes_per_parameter;
        Big den = denominator(rate);
        for (auto& rank : q.ranks)
            rank.B = ctx.constraints->reserve_bytes_per_rank + (rank.N * numerator(rate) + den - 1) / den;
    }
}

void expand(RequestContext& ctx, RankRequirements& q, const ParallelCandidate& candidate) {
    Builder b(ctx, q, candidate);
    b.register_states();
    b.expand_sites();
    b.retain_results();
    b.resolve_accesses();
    b.link_and_check();
    b.summarize();
}

} // namespace costmodel::rank
