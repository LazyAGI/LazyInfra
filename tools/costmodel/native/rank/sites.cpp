#include "rank/builder.hpp"

namespace costmodel::rank {
namespace {

bool across_replicas(const LocalPhase& op) {
    if (!op.communicates()) return false;
    const auto& name = op.comm.group;
    return name == "dp" || name == "fsdp" || name == "replica" || name == "gtp_remat";
}

bool additive(const LocalPhase& op) {
    return op.period == flow::Period::Wgrad && !op.node &&
           (op.comm.kind == "AllReduce" || op.comm.kind == "ReduceScatter");
}

struct Chain {
    vector<StepId> steps;
    size_t per_round = 0;
};

Chain synchronization(const PartitionedIR& ir, const flow::LocalParameter& p) {
    Chain chain;
    size_t deferred = 0;
    auto ref = ir.value(p.resident).gradient;
    while (ref) {
        const auto& v = ir.value(ref);
        if (!v.producer) break;
        const auto& op = ir.phase(v.producer);
        if (!additive(op)) break;
        CM_CHECK(op.reads.size() == 1 && op.writes.size() == 1 && op.writes.front().ref == ref &&
                 v.gradient_of == p.resident, "invalid gradient synchronization ", op.id());
        ref = op.reads.front().ref;
        // Only a private suffix of cross-replica reductions can be deferred.
        if (deferred == chain.steps.size() && across_replicas(op) &&
            v.uses.size() == (deferred ? 1 : 0) && ir.value(ref).uses.size() == 1)
            ++deferred;
        chain.steps.push_back(v.producer);
    }
    // Independent local groups before the first cross-replica site keep their
    // original microbatch scope. Later groups also need idle members' outputs.
    while (!chain.steps.empty() && !across_replicas(ir.phase(chain.steps.back())))
        chain.steps.pop_back();
    std::reverse(chain.steps.begin(), chain.steps.end());
    chain.per_round = chain.steps.size() - deferred;
    return chain;
}

void compatible(const PartitionedIR& ir, const LocalPhase& op,
                const PartitionedIR& other, const LocalPhase& peer,
                const string& candidate, Index batch, Index other_batch) {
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
               candidate, " incompatible replica site ", op.id(), " for microbatches ", batch, " and ", other_batch);
}

struct Contribution {
    Index value, trigger;
};
using Slots = std::map<Index, Contribution>; // One contribution per rank at a synchronization site.

Index member_batch(Builder& b, Index rank, Index round) {
    const auto& batches = b.queue.at(b.layout.replica(rank));
    return round < batches.size() ? batches[round] : absent;
}

Slots reduce_groups(Builder& b, const LocalPhase& op, Order order, Index round, const Slots& inputs) {
    const auto& ir = *b.q.partitions.front();
    const auto src = op.reads.front().ref, dst = op.writes.front().ref;
    const auto& out = ir.value(dst);
    bool final = ir.value(out.gradient_of).gradient == dst;
    Slots outputs;
    for (const auto& [rank, contribution] : inputs) {
        const auto& members = b.layout.group(op.comm.group, rank);
        if (outputs.contains(members.front())) continue;
        auto trigger = contribution.trigger;
        for (auto r : members)
            if (auto it = inputs.find(r); it != inputs.end()) trigger = std::min(trigger, it->second.trigger);
        if (round != absent) order = {trigger + 1, b.partition(trigger).phase_index(op.id()) + 1};

        Call call{order};
        for (auto r : members) {
            Index source;
            if (auto it = inputs.find(r); it != inputs.end()) {
                source = it->second.value;
            } else {
                auto bytes = ir.value(src).bytes;
                source = b.allocate(r, bytes, false);
                auto zero_order = order;
                if (round == absent) --zero_order.call;
                auto zero = b.phase(zero_order, r, absent, &op, "zero");
                b.define(source, zero);
                b.whole(zero, source, bytes, true);
            }
            auto m = member_batch(b, r, round);
            auto& part = m == absent ? ir : b.partition(m);
            auto& peer = &part == &ir ? op : part.phases.at(part.phase_index(op.id()));
            Index target;
            if (m != absent) target = b.bind(m, r, peer.writes.front().ref);
            else if (final) target = b.gradient(ir, r, dst);
            else target = b.create(ir, r, dst);
            call.sites.push_back({&part, &peer, r, m, {source}, {target}});
            CM_CHECK(outputs.emplace(r, Contribution{target, trigger}).second, "duplicate gradient ", op.id());
        }
        if (op.communicates()) {
            b.lower(call);
        } else {
            // A declared singleton group still copies its predecessor's
            // contribution on every rank that participated in this round.
            CM_CHECK(call.sites.size() == 1 && !op.send_bytes, "invalid local reduction ", op.id());
            const auto& site = call.sites.front();
            auto id = b.phase(order, site.rank, site.batch, site.op, "local", recipe(op.compute, op.workspace));
            b.whole(id, site.source.front(), op.read_bytes, false);
            b.define(site.target.front(), id);
            b.whole(id, site.target.front(), op.write_bytes, true);
        }
    }
    return outputs;
}

void synchronize(Builder& b, const Chain& chain) {
    if (chain.steps.empty()) return;
    const auto& ir = *b.q.partitions.front();
    const auto& first = ir.phase(chain.steps.front());
    const auto n = b.q.by_microbatch.size();
    Slots sums;
    auto contribute = [&](Index r, Index m, Contribution item) {
        auto [it, fresh] = sums.try_emplace(r, item);
        if (fresh) return;
        auto step = chain.steps.at(chain.per_round);
        auto& op = ir.phase(step);
        auto& input = ir.value(op.reads.front().ref);
        auto& total = it->second.value;
        auto prior = b.values[total];
        auto& part = m == absent ? ir : b.partition(m);
        auto& peer = &part == &ir ? op : part.phases.at(part.phase_index(op.id()));
        auto sum = b.phase({n + 1, step.index, item.trigger}, r, m, &peer, "accumulate",
                           recipe(flow::cuda(input.elements, input.spec.logical.dtype)));
        b.whole(sum, total, input.bytes, false);
        b.whole(sum, item.value, input.bytes, false);
        if (prior.view) {
            total = b.allocate(r, input.bytes, false);
        } else {
            total = b.values.size();
            b.values.push_back({prior.block, count_sum(prior.version, 1)});
        }
        b.define(total, sum);
        b.whole(sum, total, input.bytes, true);
    };

    vector<Slots> rounds;
    for (Index m = 0; m < n; ++m) {
        const auto& part = b.partition(m);
        const auto& op = part.phases.at(part.phase_index(first.id()));
        for (auto r : b.layout.ranks(b.candidate.replica_by_microbatch[m], op.stage)) {
            Contribution item{b.bind(m, r, op.reads.front().ref), m};
            if (!chain.per_round) {
                contribute(r, m, item);
                continue;
            }
            auto j = b.ordinal[m];
            if (j == rounds.size()) rounds.emplace_back();
            CM_CHECK(rounds.at(j).emplace(r, item).second, "duplicate contribution ", op.id());
        }
    }
    for (Index j = 0; j < rounds.size(); ++j) {
        auto& slots = rounds[j];
        for (size_t i = 0; i < chain.per_round; ++i)
            slots = reduce_groups(b, ir.phase(chain.steps[i]), {}, j, slots);
        if (chain.per_round < chain.steps.size())
            for (auto& [r, item] : slots) contribute(r, member_batch(b, r, j), item);
    }
    for (size_t i = chain.per_round; i < chain.steps.size(); ++i) {
        auto step = chain.steps[i];
        sums = reduce_groups(b, ir.phase(step), {n + 1, step.index, n + 1}, absent, sums);
    }
}

} // namespace

void Builder::expand_sites() {
    const auto& first = *q.partitions.front();
    vector<vector<bool>> deferred;
    vector<Chain> chains;
    for (auto& param : first.parameters) chains.push_back(synchronization(first, param));
    vector<Index> first_batch(q.partitions.size(), absent);
    for (Index m = 0; m < q.by_microbatch.size(); ++m) {
        auto& earliest = first_batch.at(q.by_microbatch[m]);
        earliest = std::min(m, earliest);
    }
    for (auto& part : q.partitions) {
        auto batch = first_batch[deferred.size()];
        auto& skip = deferred.emplace_back(part->phases.size());
        for (size_t i = 0; i < chains.size(); ++i) {
            auto& chain = chains[i];
            auto other = synchronization(*part, part->parameters.at(i));
            CM_REQUIRE(CandidateRejected, other.steps.size() == chain.steps.size() &&
                       other.per_round == chain.per_round, candidate.candidate_id, " ",
                       first.value(first.parameters[i].resident).name, " incompatible gradient chain at microbatch ",
                       first_batch.front(), " (", chain.per_round, "/", chain.steps.size(),
                       " per round) and ", batch, " (", other.per_round, "/", other.steps.size(), " per round)");
            for (size_t j = 0; j < other.steps.size(); ++j) {
                compatible(first, first.phase(chain.steps[j]), *part, part->phase(other.steps[j]),
                           candidate.candidate_id, first_batch.front(), batch);
                skip.at(other.steps[j].index) = true;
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
            adjustment_by_leader.clear();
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
                bool synced = across_replicas(op);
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
                            } else CM_THROW(CandidateRejected, "missing peer ", r, " for ", op.id());
                        }
                        for (auto& port : op.writes) site.target.push_back(create(ir, r, port.ref));
                        continue;
                    }
                    auto batch = batches[ordinal[m]];
                    const auto& part = partition(batch);
                    const auto& peer = &part == &ir ? op : part.phases.at(part.phase_index(op.id()));
                    if (&peer != &op) compatible(ir, op, part, peer, candidate.candidate_id, m, batch);
                    auto& site = call.sites.emplace_back(&part, &peer, r, batch);
                    for (auto& port : peer.reads) site.source.push_back(bind(batch, r, port.ref));
                    for (auto& port : peer.writes) site.target.push_back(bind(batch, r, port.ref));
                }
                lower(call);
            }
        }
    }
    for (const auto& chain : chains) synchronize(*this, chain);
}

} // namespace costmodel::rank
