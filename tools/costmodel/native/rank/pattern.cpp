#include "rank/builder.hpp"

#include "ops/backbone/attention.hpp"
#include "ops/backbone/embedding.hpp"

namespace costmodel::rank {
namespace {

void append(vector<Span>& result, Bit start, Bit end) {
    if (start == end) return;
    if (!result.empty() && result.back().hi == start) result.back().hi = end;
    else result.push_back({start, end});
}

template<class F> void walk(Bit base, const vector<std::pair<Bit, Index>>& axes, F emit) {
    vector<Index> coordinate(axes.size());
    for (;;) {
        emit(base);
        size_t i = 0;
        for (; i < axes.size(); ++i) {
            auto [stride, length] = axes[i];
            if (++coordinate[i] < length) {
                base += stride;
                break;
            }
            coordinate[i] = 0;
            base -= stride * (length - 1);
        }
        if (i == axes.size()) return;
    }
}

vector<Span> logical_spans(Bit base, vector<std::pair<Bit, Index>> axes, Bit bits, bool write) {
    std::reverse(axes.begin(), axes.end());
    std::set<Bit> positions;
    vector<Span> result;
    auto flush = [&] {
        for (const auto& i : positions) append(result, i * bits, (i + 1) * bits);
        positions.clear();
    };
    walk(base, axes, [&](Bit i) {
        if (positions.insert(i).second) return;
        CM_REQUIRE(CandidateRejected, !write, "non-injective write");
        flush();
        positions.insert(i);
    });
    flush();
    return result;
}

Bytes covered(const vector<Span>& spans) {
    Big bytes = 0;
    for (const auto& s : spans) bytes += (s.hi + 7) / 8 - s.lo / 8;
    return narrow(bytes);
}

Port access(const LocalValue& v, const flow::LocalAccess& a, Index shift, bool write, Index lane) {
    CM_CHECK(a.count > 0 && a.elements >= 0 && a.bytes >= 0 && !a.padding_bytes, "bad access ", v.name);
    Port p;
    p.count = a.count;
    if (a.region == "sequence slice by ETP rank" && a.elements != v.elements) {
        CM_REQUIRE(CandidateRejected, !write && v.local.size() >= 2 && v.local[0] && a.elements,
                   "unsupported ETP access ", v.name);
        auto slices = flow::divide(v.elements, a.elements);
        auto view = v;
        view.local[1] = flow::divide(v.local[1], slices);
        view.elements = a.elements;
        p.domain = full_spans(view, count_sum(shift, narrow(Big(lane) * view.local[1] * view.strides[1])), false);
    } else {
        p.domain = full_spans(v, shift, write);
    }
    auto size = covered(p.domain);
    auto bytes = Index(flow::divide(a.bytes, a.count));
    if (a.region == "full" || a.region == "sequence slice by ETP rank") {
        CM_REQUIRE(CandidateRejected, (a.region != "full" || a.elements == v.elements) && bytes == size,
                   v.name, " packed footprint ", size,
                   " B differs from declared ", bytes, " B");
    } else {
        CM_REQUIRE(CandidateRejected, !write && (size || !bytes), "unknown indirect access ", v.name);
        p.indirect = true;
        // Unknown sampled rows can be costed only on the complete read-only domain.
        for (auto left = bytes; left;) {
            for (auto s : p.domain) {
                auto n = std::min(left, Bytes((s.hi + 7) / 8 - s.lo / 8));
                if (n) p.charges.push_back({s.lo / 8 * 8, (s.lo / 8 + n) * 8});
                left -= n;
                if (!left) break;
            }
        }
    }
    return p;
}

Big prefix(Big x, Big q, Big k, Big span) {
    auto tri = [](Big n) -> Big {
        if (n <= 0) return 0;
        return n * (n + 1) / 2;
    };
    Big b = k - q;
    return tri(b + x) - tri(b) - tri(b + x - span) + tri(b - span);
}

struct Position {
    Index query = 0, lane = 0, vocab = 0;
    string query_axis;
    bool attention = false, embedding = false;
};

Position locate(const Layout& layout, const PartitionedIR& ir, const LocalPhase& p, Index rank) {
    Position pos;
    for (const auto& access : p.reads)
        if (access.region == "sequence slice by ETP rank") pos.lane = layout.position("etp", rank);
    if (!p.node) return pos;
    const auto& op = ir.model->nodes.at(p.node.index);
    const auto& ports = ir.nodes.at(p.node.index).ports;
    // A schema registered with a native implementation can expose additional
    // options (e.g. a causal sparse window) without changing the rule object.
    const auto* base = &op.rule->native_rule();
    if (dynamic_cast<const flow::backbone::Embedding*>(base)) {
        pos.embedding = true;
        using flow::json_text::operator==;
        if (op.args.at("tp") == "vocab") pos.vocab = layout.position("tp", rank);
    }
    if (dynamic_cast<const flow::backbone::Attention*>(base) && op.args.value("causal", false)) {
        const auto& q = ir.value(ports.at("Q"));
        for (const auto& [name, placement] : q.spec.layout) {
            if (placement != "S1" || ir.mesh.degree(name) == 1) continue;
            CM_REQUIRE(CandidateRejected, !pos.attention && q.spec.padded.empty() &&
                       q.spec.logical.shape.at(1) == flow::checked_mul(q.local.at(1), ir.mesh.degree(name)),
                       op.path, " ambiguous query positions");
            pos.query = layout.position(name, rank) * q.local.at(1);
            pos.query_axis = name;
            pos.attention = true;
        }
    }
    return pos;
}

void attention(Pattern& out, const PartitionedIR& ir, const LocalPhase& p, const Position& pos) {
    const auto& op = ir.model->nodes.at(p.node.index);
    const auto& ports = ir.nodes.at(p.node.index).ports;
    const auto& q = ir.value(ports.at("Q"));
    const auto& k = ir.value(ports.at("KV"));
    Int h = op.args.at("head");
    Int Q = q.spec.logical.shape.at(1), K = k.spec.logical.shape.at(1), t = q.local.at(1);
    Int window = op.args.value("window", Int{0});
    Int span = window ? std::min(K, window) : K;
    if (ports.contains("Index") && ports.at("Index"))
        span = std::min(K, ir.value(ports.at("Index")).spec.logical.width());
    Big factor = Big(q.local[0]) * flow::backbone::Attention::heads(q.local, h);
    Big original = factor * prefix(t, t, K, span);
    Big pairs = factor * (prefix(pos.query + t, Q, K, span) - prefix(pos.query, Q, K, span));
    CM_CHECK(pairs >= 0 && pairs <= original, op.path, " invalid pair count");
    const auto& qtype = q.spec.logical.dtype;
    const auto& ktype = k.spec.logical.dtype;
    auto g = flow::grad_dtype(qtype);
    bool reverse = p.period == flow::Period::Backward;
    auto compute = [&](Int e) {
        Int n = flow::prod({2, e, h});
        auto result = flow::tc(n, qtype, ktype);
        result = flow::combine(std::move(result), flow::tc(n, reverse ? g : qtype, ktype));
        if (reverse) {
            result = flow::combine(std::move(result), flow::tc(n, qtype, g));
            result = flow::combine(std::move(result), flow::tc(n, g, ktype));
            result = flow::combine(std::move(result), flow::tc(n, g, qtype));
        }
        return flow::combine(std::move(result), flow::cuda(flow::checked_mul(reverse ? 10 : 5, e),
                                                            "fp32", {{"Exp", e}}));
    };
    CM_REQUIRE(CandidateRejected, original <= std::numeric_limits<Int>::max() &&
               compute(Int(original)) == p.compute, op.path, " causal pair estimate differs");
    out.work = recipe(compute(Int(pairs)), p.workspace);
    out.position = std::make_unique<PositionCost>(Quantity::causal_pairs, pos.query_axis, original,
                                                  pairs, factor * prefix(Q, Q, K, span));
}

Port embedding(Pattern& out, const PartitionedIR& ir, const LocalPhase& p, const Position& pos) {
    const auto& op = ir.model->nodes.at(p.node.index);
    const auto& ports = ir.nodes.at(p.node.index).ports;
    const auto& x = ir.value(ports.at("X"));
    const auto& w = ir.value(ports.at("W"));
    const auto& y = ir.value(ports.at("Y"));
    Int n = x.elements, width = op.args.at("dim");
    Int rows = op.args.at(op.args.contains("vocab") ? "vocab" : "rows");
    Int degree = w.spec.at("tp") == "S0" ? ir.mesh.tp : 1;
    CM_CHECK(rows > 0 && width > 0 && y.elements == flow::checked_mul(n, width) &&
                 w.spec.logical.shape == flow::Shape({rows, width}) && w.spec.logical.dtype == "bf16" &&
                 (x.spec.logical.dtype == "i32" || x.spec.logical.dtype == "i64"), op.path, " embedding layout");
    using flow::json_text::operator==;
    CM_CHECK(degree == 1 || (x.spec.at("tp") == "R" && y.spec.at("tp") == "P" &&
                 op.args.at("tp") == "vocab"), op.path, " inconsistent vocabulary partition");
    Int uniform = y.elements / degree + (y.elements % degree != 0);
    Int shard = rows / degree + (rows % degree != 0);
    CM_CHECK(w.local.front() == shard && (rows % degree == 0 || op.args.value("pad", false)),
             op.path, " incomplete vocabulary");
    Int low = std::min(rows, flow::checked_mul(pos.vocab, shard));
    Int valid = std::min(shard, rows - low);
    Int extra = std::clamp<Int>(n % rows - low, 0, valid);
    Int elements = flow::checked_mul(n / rows * valid + extra, width);
    if (degree > 1)
        out.position = std::make_unique<PositionCost>(Quantity::vocabulary_elements, "tp", uniform,
                                                      elements, y.elements);
    Port weights;
    if (p.name == "Wgrad") {
        CM_REQUIRE(CandidateRejected, p.compute == flow::cuda(uniform) &&
                 p.estimate == "dense scatter gradient, one dense write" &&
                 p.writes.size() == 1 && p.writes.front().port == "dW", op.path, " bad scatter declaration");
        out.work = recipe(flow::cuda(elements), p.workspace);
        return weights;
    }
    auto read = std::ranges::find(p.reads, "W", &flow::LocalAccess::port);
    CM_REQUIRE(CandidateRejected, read != p.reads.end() && read->count == 1 && read->elements == uniform &&
             read->region == "selected rows, including repeats" && ir.value(read->ref).spec == w.spec &&
             read->bytes == flow::nbytes(uniform, "bf16") &&
             p.estimate == "uniform vocabulary hits, no row cache", op.path, " bad embedding declaration");
    weights.indirect = true;
    Bit line = Bit(width) * 16;
    if (valid) {
        weights.domain.push_back({0, line * valid});
        for (Int i = 0; i < n / rows; ++i) weights.charges.push_back(weights.domain.front());
        if (extra) weights.charges.push_back({0, line * extra});
    }
    CM_CHECK(covered(weights.charges) == Index(flow::nbytes(elements, "bf16")), "embedding row mismatch");
    return weights;
}

string layout_key(const PartitionedIR& ir, const LocalPhase& p, bool forward_operands, Index policy) {
    Key k;
    k.add(p.name);
    k.add(Int(p.period));
    k.add(p.stage);
    k.add(p.workspace);
    k.add(p.estimate);
    k.add(p.comm.kind);
    k.add(p.comm.group);
    k.add(p.comm.count);
    k.add(p.comm.bytes);
    k.add(p.comm_scratch_bytes);
    k.add(p.send_bytes);
    k.add(p.compute.size());
    for (const auto& [name, count] : p.compute) {
        k.add(name);
        k.add(count);
    }
    k.add(policy);
    k.add(bool(p.node));
    if (p.node) {
        const auto& node = ir.model->nodes.at(p.node.index);
        k.add(reinterpret_cast<uintptr_t>(node.rule.get()));
        k.add(node.schema->version);
        k.add(node.op);
        k.add(node.args.dump());
        k.add(node.need);
        k.add(node.dy);
        // Position-dependent kernels also use forward operands not read in this phase.
        if (forward_operands)
            for (const auto& [name, ref] : ir.nodes.at(p.node.index).ports) {
                k.add(name);
                k.add(bool(ref));
                if (ref) k.add(ir.value(ref).spec);
            }
    }
    std::map<size_t, size_t> logical, storage;
    auto bind = [&](LocalId id) {
        const auto& v = ir.value(id);
        k.add(logical.try_emplace(id.index, logical.size()).first->second);
        k.add(storage.try_emplace(v.storage.index, storage.size()).first->second);
        k.add(v.spec);
        k.add(v.strides);
        k.add(v.offset);
        k.add(ir.storage.at(v.storage.index).version);
        k.add(Int(v.origin));
        k.add(bool(v.alias_of));
        k.add(bool(v.replay_of));
        k.add(bool(v.parameter));
    };
    for (const auto& ports : {&p.reads, &p.writes}) {
        k.add(ports->size());
        for (const auto& a : *ports) {
            k.add(a.port);
            k.add(a.region);
            k.add(a.count);
            k.add(a.elements);
            k.add(a.bytes);
            k.add(a.padding_bytes);
            bind(a.ref);
        }
    }
    k.add(p.aliases.size());
    for (const auto& [dst, src] : p.aliases) {
        bind(dst);
        bind(src);
    }
    k.add(p.dependencies.size());
    for (auto id : p.dependencies) bind(id);
    return k.take();
}

} // namespace

vector<Span> full_spans(const LocalValue& v, Index shift, bool write) {
    CM_CHECK(v.local.size() == v.strides.size(), "invalid stride rank ", v.name);
    if (!v.elements) return {};
    Bit bits = flow::bits(v.spec.logical.dtype), base = Bit(v.offset) + shift;
    vector<std::pair<Bit, Index>> axes;
    for (size_t i = 0; i < v.local.size(); ++i) {
        CM_CHECK(v.local[i] >= 0 && v.strides[i] >= 0, "invalid static strides");
        if (v.local[i] > 1) axes.emplace_back(v.strides[i], v.local[i]);
    }
    auto sorted = axes;
    std::sort(sorted.begin(), sorted.end());
    Bit width = 1, extent = 1;
    vector<std::pair<Bit, Index>> outer;
    for (auto [stride, length] : sorted) {
        if (stride < extent) return logical_spans(base, std::move(axes), bits, write);
        if (stride == width) width *= length;
        else outer.emplace_back(stride, length);
        extent += (length - 1) * stride;
    }
    vector<Span> result;
    walk(base, outer, [&](Bit start) { append(result, start * bits, (start + width) * bits); });
    return result;
}

Index Builder::layout_id(const PartitionedIR& ir, const LocalPhase& p, bool forward_operands) {
    auto [it, first] = layouts.try_emplace(&p);
    if (first) {
        auto description = layout_key(ir, p, forward_operands, policy_id);
        auto& ws = *ctx.rank;
        std::lock_guard guard(ws.mutex);
        it->second = ws.layouts.try_emplace(std::move(description), ws.layouts.size()).first->second;
    }
    return it->second;
}

std::shared_ptr<const Pattern> Builder::pattern(const PartitionedIR& ir, const LocalPhase& p,
                                              Index rank, const vector<Index>& offsets) {
    auto pos = locate(layout, ir, p, rank);
    Key key;
    if (ctx.models.cache) {
        // Only the position and actual boundary offsets vary across replicas.
        key.add("local");
        key.add(layout_id(ir, p, pos.embedding || pos.attention));
        key.add(pos.query);
        key.add(pos.vocab);
        key.add(pos.lane);
        key.add(offsets);
    }
    string rule = p.node ? ir.model->nodes.at(p.node.index).op : p.name;
    auto signature = key.take();
    return ctx.rank->patterns.get(signature, cache_patterns, ctx.report, "pattern", [&] {
        auto item = std::make_shared<Pattern>();
        item->work = recipe(p.compute, p.workspace);
        if (pos.attention) attention(*item, ir, p, pos);
        Port weights;
        if (pos.embedding) weights = embedding(*item, ir, p, pos);
        size_t index = 0;
        std::set<LocalId> seen;
        for (const auto& a : p.reads) {
            if (seen.insert(a.ref).second) item->dependencies.push_back(index);
            if (pos.embedding && a.port == "W") item->reads.push_back(std::move(weights));
            else item->reads.push_back(access(ir.value(a.ref), a, offsets.at(index), false, pos.lane));
            ++index;
        }
        for (const auto& a : p.writes)
            item->writes.push_back(access(ir.value(a.ref), a, offsets.at(index++), true, pos.lane));
        if (ctx.models.cache) item->price_template = ctx.rank->price_template(signature);
        return item;
    }, rule);
}

} // namespace costmodel::rank
