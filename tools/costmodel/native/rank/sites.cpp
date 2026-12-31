#include "rank/builder.hpp"

namespace costmodel::rank {
namespace {

bool across_replicas(const string& name) {
    return name == "dp" || name == "fsdp" || name == "replica" || name == "gtp_remat";
}

bool additive(const LocalPhase& op) {
    return op.period == flow::Period::Wgrad && !op.node &&
           (op.comm.kind == "AllReduce" || op.comm.kind == "ReduceScatter");
}

vector<StepId> terminal(const PartitionedIR& ir, const flow::LocalParameter& p) {
    vector<StepId> chain;
    auto ref = ir.value(p.resident).gradient;
    while (ref) {
        const auto& v = ir.value(ref);
        if (!v.producer || v.uses.size() != (chain.empty() ? 0 : 1) ||
            (!chain.empty() && v.uses.front().phase != chain.back())) break;
        const auto& op = ir.phase(v.producer);
        if (!op.communicates() || !across_replicas(op.comm.group) || !additive(op)) break;
        CM_CHECK(op.reads.size() == 1 && op.writes.size() == 1 && op.writes.front().ref == ref &&
                 v.gradient_of == p.resident, "invalid terminal synchronization ", op.id());
        ref = op.reads.front().ref;
        if (ir.value(ref).uses.size() != 1) break;
        chain.push_back(v.producer);
    }
    std::reverse(chain.begin(), chain.end());
    return chain;
}

void compatible(const PartitionedIR& ir, const LocalPhase& op,
                const PartitionedIR& other, const LocalPhase& peer) {
    auto ports = [&](const auto& a, const auto& b) {
        return std::ranges::equal(a, b, [&](const auto& x, const auto& y) {
            return x.port == y.port && x.region == y.region && x.bytes == y.bytes &&
                   x.count == y.count && x.elements == y.elements && x.padding_bytes == y.padding_bytes &&
                   ir.value(x.ref).spec == other.value(y.ref).spec;
        });
    };
    CM_REQUIRE(CandidateRejected, op.owner == peer.owner && op.name == peer.name && op.period == peer.period &&
               op.comm == peer.comm && op.stage == peer.stage && op.compute == peer.compute &&
               ports(op.reads, peer.reads) && ports(op.writes, peer.writes),
               "incompatible replica site ", op.id());
}

} // namespace

void Builder::synchronize(const flow::LocalParameter& param, Index index) {
    const auto& ir = *q.partitions.front();
    auto steps = terminal(ir, param);
    if (steps.empty()) return;
    auto& first = ir.phase(steps.front());
    auto& input = ir.value(first.reads.front().ref);
    const auto n = q.by_microbatch.size();
    std::map<Index, Index> incoming;
    for (Index m = 0; m < n; ++m) {
        const auto& part = partition(m);
        const auto& op = part.phases.at(part.phase_index(first.id()));
        for (Index rank : layout.ranks(candidate.replica_by_microbatch[m], op.stage)) {
            auto source = bind(m, rank, op.reads.front().ref);
            auto [it, fresh] = incoming.try_emplace(rank, source);
            if (fresh) continue;
            // Preserve the version that the current accumulator reads. An
            // aliased contribution may have other users and cannot be reused.
            auto prior = values.at(it->second);
            auto sum = phase({n + 1, index, m}, rank, m, &first, "accumulate",
                             recipe(flow::cuda(input.elements, input.spec.logical.dtype)));
            whole(sum, it->second, input.bytes, false);
            whole(sum, source, input.bytes, false);
            if (input.alias_of) {
                it->second = allocate(rank, input.bytes, false);
            } else {
                it->second = values.size();
                values.push_back({prior.block, count_sum(prior.version, 1)});
            }
            define(it->second, sum);
            whole(sum, it->second, input.bytes, true);
        }
    }

    for (size_t j = 0; j < steps.size(); ++j) {
        const auto& op = ir.phase(steps[j]);
        auto src = op.reads.front().ref, dst = op.writes.front().ref;
        std::set<Index> seen;
        std::map<Index, Index> next;
        for (const auto& [rank, value] : incoming) {
            const auto& members = layout.group(op.comm.group, rank);
            if (!seen.insert(members.front()).second) continue;
            Call call{{n + 1, index + j, n + 1}};
            for (auto r : members) {
                auto it = incoming.find(r);
                Index source;
                if (it == incoming.end()) {
                    source = create(ir, r, src);
                    auto zero = phase({n + 1, index + j, n}, r, absent, &op, "zero");
                    define(source, zero);
                    whole(zero, source, ir.value(src).bytes, true);
                } else source = it->second;

                Index target;
                if (j + 1 == steps.size()) {
                    auto& state = resident[r].at(ir.value(param.resident).name);
                    CM_CHECK(state.gradient != absent && !state.assigned, "duplicate final gradient ", op.id());
                    target = state.gradient;
                    state.assigned = true;
                } else target = create(ir, r, dst);
                call.sites.push_back({&ir, &op, r, absent, {source}, {target}});
                CM_CHECK(next.emplace(r, target).second, "duplicate synchronization end ", op.id());
            }
            lower(call);
        }
        incoming = std::move(next);
    }
}

void Builder::expand_sites() {
    const auto& first = *q.partitions.front();
    vector<vector<bool>> deferred;
    vector<vector<StepId>> chains;
    for (auto& param : first.parameters) chains.push_back(terminal(first, param));
    for (auto& part : q.partitions) {
        auto& skip = deferred.emplace_back(part->phases.size());
        for (size_t i = 0; i < chains.size(); ++i) {
            auto other = terminal(*part, part->parameters.at(i));
            CM_CHECK(other.size() == chains[i].size(), "incompatible terminal chain");
            for (size_t j = 0; j < other.size(); ++j) {
                compatible(first, first.phase(chains[i][j]), *part, part->phase(other[j]));
                skip.at(other[j].index) = true;
            }
        }
    }

    std::set<std::tuple<string, Index, Index>> seen;
    for (Index m = 0; m < q.by_microbatch.size(); ++m) {
        const auto& ir = partition(m);
        for (size_t i = 0; i < ir.phases.size(); ++i) {
            if (deferred.at(q.by_microbatch[m])[i]) continue;
            const auto& op = ir.phases[i];
            Order pos{m + 1, i + 1};
            for (Index rank : layout.ranks(candidate.replica_by_microbatch[m], op.stage)) {
                if (!op.communicates()) {
                    local(ir, op, pos, rank, m);
                    continue;
                }
                Call call{pos};
                if (op.comm.kind == "SendRecv") {
                    auto dest = layout.peer(rank, ir.value(op.writes.front().ref).spec.stage);
                    CM_REQUIRE(CandidateRejected, dest != rank && op.comm.group == "pp",
                               "invalid SendRecv boundary ", op.id());
                    auto& send = call.sites.emplace_back(&ir, &op, rank, m);
                    for (const auto& port : op.reads) send.source.push_back(bind(m, rank, port.ref));
                    auto& recv = call.sites.emplace_back(&ir, &op, dest, m);
                    for (const auto& port : op.writes) recv.target.push_back(bind(m, dest, port.ref));
                    lower(call);
                    continue;
                }
                const string& name = op.comm.group;
                bool synced = across_replicas(name);
                if (!synced && layout.position(name, rank)) continue;
                const auto& group = layout.group(name, rank);
                if (synced && !seen.emplace(op.id(), ordinal[m], group.front()).second) continue;
                for (auto r : group) {
                    auto& batches = queue.at(layout.replica(r));
                    if (ordinal[m] >= batches.size()) {
                        auto& site = call.sites.emplace_back(&ir, &op, r, absent);
                        for (auto& port : op.reads) {
                            auto& value = ir.value(port.ref);
                            if (value.origin == flow::Origin::Parameter && op.comm.kind == "AllGather") {
                                site.source.push_back(resident[r].at(value.name).weight);
                            } else if (additive(op)) {
                                auto src = create(ir, r, port.ref);
                                auto zero = phase(pos, r, absent, &op, "zero");
                                define(src, zero);
                                whole(zero, src, value.bytes, true);
                                site.source.push_back(src);
                            } else CM_THROW(CandidateRejected, "missing peer ", r, " for ", op.id());
                        }
                        for (auto& port : op.writes) site.target.push_back(create(ir, r, port.ref));
                        continue;
                    }
                    auto batch = batches[ordinal[m]];
                    const auto& part = partition(batch);
                    const auto& peer = &part == &ir ? op : part.phases.at(part.phase_index(op.id()));
                    if (&peer != &op) compatible(ir, op, part, peer);
                    auto& site = call.sites.emplace_back(&part, &peer, r, batch);
                    for (auto& port : peer.reads) site.source.push_back(bind(batch, r, port.ref));
                    for (auto& port : peer.writes) site.target.push_back(bind(batch, r, port.ref));
                }
                lower(call);
            }
        }
    }
    for (size_t i = 0; i < chains.size(); ++i)
        if (!chains[i].empty()) synchronize(first.parameters[i], chains[i].front().index);
}

} // namespace costmodel::rank
