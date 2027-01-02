#include "rank/builder.hpp"

namespace costmodel::rank {
namespace {

Index back(Index r, Index shift, Index p) {
    const Index d = shift % p;
    return r >= d ? r - d : p - (d - r);
}

Order at(const Call& call, Index part) {
    auto order = call.order;
    order.call = count_sum(order.call, call.invocation);
    order.part = part;
    return order;
}

bool split(const flow::LocalAccess& port, Int calls) {
    CM_REQUIRE(CandidateRejected, port.count == calls || (port.count == 1 && !(port.elements % calls)),
               "unknown collective subdivision at ", port.port);
    return port.count != calls;
}

void check_payload(const Call& call) {
    const auto& op = call.local();
    auto& comm = op.comm;
    if (comm.kind == "AllToAll" && comm.group == "ep") return; // routed, mixed operands
    Int p = call.sites.size();
    Big payload = Big(comm.bytes) * comm.count;
    Big read = op.read_bytes, write = op.write_bytes;
    if (comm.kind == "AllGather") read *= p;
    if (comm.kind == "ReduceScatter") write *= p;
    CM_REQUIRE(CandidateRejected, read == payload && write == payload, op.id(), " ambiguous ",
               comm.kind, " payload ", comm.bytes, " x ", comm.count);

    flow::Compute expected;
    if (comm.kind == "AllReduce" || comm.kind == "ReduceScatter") {
        auto& ir = *call.sites.front().ir;
        auto total = ir.value(op.reads.front().ref).elements;
        if (comm.kind == "ReduceScatter") total = flow::checked_mul(ir.value(op.writes.front().ref).elements, p);
        if (split(op.reads.front(), comm.count)) total /= comm.count;
        expected = flow::cuda(flow::checked_mul(total - total / p, comm.count));
    }
    CM_REQUIRE(CandidateRejected, op.compute == expected, op.id(), " unplaced mixed communication work");
}

struct Block {
    Int elements = 0;
    Bytes bytes = 0;
    vector<Span> data, padding;
};

void add(vector<Span>& spans, Bit offset, Bit size) {
    if (!size) return;
    if (!spans.empty() && spans.back().hi == offset) spans.back().hi += size;
    else spans.push_back({offset, offset + size});
}

// Decode a logical interval in row-major order. Only a non-contiguous
// prefix needs coordinate conversion, the dense suffix moves in one run.
void read_interval(vector<Span>& spans, const LocalValue& view, Index shift, Int first, Int count) {
    CM_CHECK(first >= 0 && count >= 0 && first <= view.elements - count, "invalid view interval ", view.name);
    if (!count) return;
    auto axes = view.local.size();
    Int run = 1;
    while (axes && (view.local[axes - 1] == 1 || view.strides[axes - 1] == run))
        run *= view.local[--axes];
    Bit bits = flow::bits(view.spec.logical.dtype);
    while (count) {
        auto offset = first % run;
        Bit start = Bit(view.offset) + shift + offset;
        auto outer = first / run;
        for (size_t i = axes; i-- > 0 && outer;) {
            start += Bit(outer % view.local[i]) * view.strides[i];
            outer /= view.local[i];
        }
        auto length = std::min(count, run - offset);
        add(spans, start * bits, bits * length);
        count -= length;
        first += length;
    }
}

// Gather writes and scatter reads use the same mapping from a local
// subinterval to the full tensor. Only gather can coalesce across members.
void visit_piece(const Call& call, const LocalValue& shard, const LocalValue& full, auto emit) {
    const auto& op = call.local();
    Int degree = call.sites.size();
    auto axis = shard_axis(shard, op.comm.group);
    auto shape = shard.local;
    shape[axis] = flow::checked_mul(shape[axis], degree);
    CM_REQUIRE(CandidateRejected, shape == full.local && shard.spec.logical.dtype == full.spec.logical.dtype,
               op.id(), " inconsistent collective layout");
    Int inner = flow::strides(shard.local).at(axis);
    Int row = flow::checked_mul(shard.local[axis], inner);
    auto widths = shard_widths(shard, axis);
    Int count = flow::divide(shard.elements, op.comm.count);
    Int first = call.invocation * count;
    while (count) {
        Int offset = first % row;
        if (!offset && count >= row && op.comm.kind == "AllGather") {
            Int length = count - count % row;
            emit(absent, first * degree, length * degree);
            first += length;
            count -= length;
            continue;
        }
        Int length = std::min(count, row - offset);
        Int start = 0;
        for (auto width : widths) {
            Int block = width * inner;
            Int lo = std::max(start, offset);
            Int hi = std::min(start + block, offset + length);
            if (lo < hi) {
                Int base = (first - offset + start) * degree + (lo - start);
                for (Int member = 0; member < degree; ++member)
                    emit(member, base + member * block, hi - lo);
            }
            start += block;
        }
        first += length;
        count -= length;
    }
}

Port piece(const LocalValue& v, const flow::LocalAccess& access, Index shift, const Call& call,
           Index output = absent) {
    auto calls = call.local().comm.count;
    CM_REQUIRE(CandidateRejected, access.region == "full" && access.elements == v.elements,
               "incomplete collective access ", access.port);
    if (!split(access, calls)) return {full_spans(v, shift, false)};
    CM_REQUIRE(CandidateRejected, !access.padding_bytes, "padded collective subdivision ", access.port);
    Port result;
    if (output != absent && call.local().comm.kind == "AllGather") {
        const auto& op = call.local();
        CM_REQUIRE(CandidateRejected, op.reads.size() == op.writes.size() &&
                   split(op.reads.at(output), calls), op.id(), " missing gather subdivision");
        const auto& shard = call.sites.front().ir->value(op.reads[output].ref);
        Bit bits = flow::bits(v.spec.logical.dtype);
        visit_piece(call, shard, v, [&](Index, Int first, Int count) {
            add(result.domain, bits * first, bits * count);
        });
    } else {
        auto count = v.elements / calls;
        read_interval(result.domain, v, shift, call.invocation * count, count);
    }
    for (auto span : result.domain)
        CM_REQUIRE(CandidateRejected, span.lo % 8 == 0 && span.hi % 8 == 0, "packed collective subdivision");
    return result;
}

// Split a physical scatter along its declared target axis. In particular,
// padding a matrix column adds a suffix to each row, not one flat tail.
vector<Block> blocks(const Call& call) {
    const auto& op = call.local();
    auto& ir = *call.sites.front().ir;
    Index p = call.sites.size();
    vector<Block> result(p);
    if (op.comm.kind == "AllGather") {
        for (auto& block : result) block.bytes = flow::divide(op.comm.bytes, p);
        return result;
    }
    CM_REQUIRE(CandidateRejected, op.reads.size() == 1 && op.writes.size() == 1,
               op.id(), " ambiguous reduction");
    const auto& x = ir.value(op.reads.front().ref);
    const auto& y = ir.value(op.writes.front().ref);
    Int n = x.elements;
    if (split(op.reads.front(), op.comm.count)) n /= op.comm.count;
    const auto& dtype = x.spec.logical.dtype;
    Bit bits = flow::bits(dtype);
    CM_REQUIRE(CandidateRejected, y.spec.logical.dtype == dtype,
               op.id(), " missing reduction block layout");

    if (op.comm.kind == "AllReduce") {
        Int start = 0;
        for (Index i = 0; i < p; ++i) {
            auto& b = result[i];
            b.elements = n / p + (i < n % p);
            add(b.data, bits * start, bits * b.elements);
            start += b.elements;
        }
        CM_CHECK(start == n && op.comm.bytes == flow::nbytes(n, dtype), "inconsistent AllReduce");
    } else if (split(op.writes.front(), op.comm.count)) {
        CM_REQUIRE(CandidateRejected, split(op.reads.front(), op.comm.count) &&
                   !op.reads.front().padding_bytes, op.id(), " missing scatter subdivision");
        visit_piece(call, y, x, [&](Index member, Int first, Int count) {
            auto& block = result.at(member);
            add(block.data, bits * first, bits * count);
            block.elements = flow::checked_add(block.elements, count);
        });
    } else {
        Int axis = shard_axis(y, op.comm.group);
        auto local = y.local;
        Int inner = flow::strides(local).at(axis);
        Int outer = flow::prod(flow::Shape(local.begin(), local.begin() + axis));
        CM_REQUIRE(CandidateRejected, !split(op.reads.front(), op.comm.count),
                   "inconsistent ReduceScatter subdivisions");
        if (!y.elements) {
            CM_REQUIRE(CandidateRejected, !n && !op.comm.bytes && !op.reads.front().padding_bytes,
                       "invalid empty ReduceScatter");
            return result;
        }
        Int source_width = flow::divide(n, flow::checked_mul(inner, outer));
        auto widths = shard_widths(y, axis);
        Int pad = 0;
        for (Int row = 0; row < outer; ++row) {
            Int offset = 0;
            for (auto chunk : widths) {
                for (Index i = 0; i < p; ++i) {
                    auto& b = result[i];
                    Int begin = offset + i * chunk;
                    Int data = std::clamp<Int>(source_width - begin, 0, chunk);
                    Int length = flow::checked_mul(data, inner);
                    Int fill = flow::checked_mul(chunk - data, inner);
                    add(b.data, bits * (row * source_width + begin) * inner, bits * length);
                    add(b.padding, bits * pad, bits * fill);
                    pad = flow::checked_add(pad, fill);
                    b.elements = flow::checked_add(b.elements, length + fill);
                }
                offset = flow::checked_add(offset, flow::checked_mul(chunk, p));
            }
        }
        CM_CHECK(flow::nbytes(pad, dtype) == op.reads.front().padding_bytes &&
                 flow::checked_add(n, pad) == flow::checked_mul(y.elements, p),
                 op.id(), " inconsistent scatter padding");
    }
    Big payload = 0;
    for (auto& b : result) {
        b.bytes = flow::nbytes(b.elements, dtype);
        payload += b.bytes;
    }
    CM_REQUIRE(CandidateRejected, payload == op.comm.bytes, op.id(), " unaligned reduction chunks");
    return result;
}

} // namespace

vector<Index> Builder::endpoints(Call& call, const vector<vector<Index>>& ready, Index part) {
    auto& row = q.exchanges.emplace_back();
    row.kind = call.local().comm.kind;
    row.communicator = call.communicator;
    for (size_t r = 0; r < call.sites.size(); ++r) {
        auto& site = call.sites[r];
        auto id = phase(at(call, part), site.rank, site.batch, site.op, "endpoint");
        row.endpoints.push_back(id);
        for (auto parent : ready[r]) edge(parent, id);
        if (part == 1) {
            for (auto v : site.target) occupy(id, v);
            for (auto v : site.source) dependencies.emplace_back(v, id);
        }
    }
    return row.endpoints;
}

void Builder::send(Index phase, Index destination, Bytes bytes) {
    if (!bytes) return;
    auto& p = q.phases.at(phase);
    CM_CHECK(!p.message && p.rank != destination, "invalid outgoing message ", phase);
    p.message = q.messages.size();
    q.messages.push_back({p.rank, destination, bytes, phase});
}

Index Builder::writeback(Call& call, size_t r, const vector<Index>& ready, Index part, Recipe work) {
    const auto& site = call.sites.at(r);
    auto id = phase(at(call, part), site.rank, site.batch, site.op, "writeback", std::move(work));
    for (auto parent : ready) edge(parent, id);
    for (size_t i = 0; i < site.target.size(); ++i) {
        auto target = site.target[i];
        auto& access = site.op->writes.at(i);
        const auto& v = site.ir->value(access.ref);
        auto port = piece(v, access, values[target].shift, call, i);
        if (access.padding_bytes) {
            CM_CHECK(access.count == 1, "ambiguous padding ", site.op->id());
            add(port.domain, Bit(v.bytes) * 8, Bit(access.padding_bytes) * 8);
        }
        if (call.invocation && split(access, site.op->comm.count))
            segments[target].push_back(id);
        else define(target, id);
        transfer(id, target, port, true);
    }
    if (!site.source.empty()) publish_aliases(*site.op, site.rank, site.batch, id, call.invocation);
    return id;
}

void Builder::ring(Call& call) {
    const auto& op = call.local();
    bool gather = op.comm.kind == "AllGather", reduce = op.comm.kind == "AllReduce";
    Index p = call.sites.size();
    auto chunks = blocks(call);
    vector<vector<Index>> ready(p);
    vector<Index> scratch(p, absent);
    auto read = [&](Index r, Index b, Index id) {
        auto& s = call.sites[r];
        if (gather) {
            for (size_t j = 0; j < s.source.size(); ++j) {
                auto source = s.source[j];
                auto& a = s.op->reads.at(j);
                transfer(id, source, piece(s.ir->value(a.ref), a, values[source].shift, call), false);
            }
            return;
        }
        const auto& x = s.ir->value(s.op->reads.front().ref);
        auto source = s.source.front();
        const auto& value = values[source];
        Bit bits = flow::bits(x.spec.logical.dtype);
        Bit base = 0;
        if (reduce && split(op.reads.front(), op.comm.count))
            base = bits * call.invocation * (x.elements / op.comm.count);
        Port access;
        for (auto span : chunks[b].data) {
            if (value.view)
                read_interval(access.domain, *value.view, value.shift,
                              Int((base + span.lo) / bits), Int((span.hi - span.lo) / bits));
            else add(access.domain, base + span.lo, span.hi - span.lo);
        }
        if (!access.domain.empty()) transfer(id, source, access, false);
        if (!chunks[b].padding.empty()) transfer(id, scratch[r], Port{chunks[b].padding}, false);
    };
    for (Index r = 0; r < p; ++r) {
        auto& site = call.sites[r];
        if (!op.comm_scratch_bytes) continue;
        auto value = scratch[r] = allocate(site.rank, op.comm_scratch_bytes, false);
        auto& v = values[value];
        v.initial = true;
        touches[v.block].push_back({{0, Bit(op.comm_scratch_bytes) * 8}, absent, 0, Use::initial});
    }
    Index part = 1;
    if (p == 1) {
        auto e = endpoints(call, ready, part++);
        read(0, 0, e[0]);
        ready[0] = {e[0]};
    }
    for (int pass = 0; pass < (reduce ? 2 : 1); ++pass) {
        bool scatter = !gather && pass == 0;
        for (Index t = 0; t + 1 < p; ++t) {
            auto e = endpoints(call, ready, part++);
            for (Index r = 0; r < p; ++r) {
                auto b = back(r, t + Index(scatter), p);
                if (!t && (scatter || gather)) {
                    if (scratch[r] != absent) occupy(e[r], scratch[r]);
                    read(r, b, e[r]);
                }
                send(e[r], call.sites[(r + 1) % p].rank, chunks[b].bytes);
            }
            for (Index r = 0; r < p; ++r) {
                ready[r] = {e[r], e[back(r, 1, p)]};
                if (!scatter) continue;
                auto b = back(r, t + 2, p);
                auto& s = call.sites[r];
                auto sum = phase(at(call, part), s.rank, s.batch, s.op, "reduce",
                                 recipe(flow::cuda(chunks[b].elements)));
                for (auto parent : ready[r]) edge(parent, sum);
                read(r, b, sum);
                if (scratch[r] != absent && t + 2 == p) occupy(sum, scratch[r]);
                ready[r] = {sum};
            }
            if (scatter) ++part;
        }
    }
    for (Index r = 0; r < p; ++r) writeback(call, r, ready[r], part, recipe({}, op.workspace));
}

void Builder::point_to_point(Call& call) {
    auto& source = call.sites.front();
    auto pair = endpoints(call, vector<vector<Index>>(2), 1);
    for (size_t i = 0; i < source.source.size(); ++i) {
        auto ref = source.source[i];
        auto& a = source.op->reads.at(i);
        transfer(pair[0], ref, piece(source.ir->value(a.ref), a, values[ref].shift, call), false);
    }
    send(pair[0], call.sites.back().rank, source.op->comm.bytes);
    publish_aliases(*source.op, source.rank, source.batch, pair[0], call.invocation);
    writeback(call, 1, pair, 2, recipe({}, source.op->workspace));
}

void Builder::lower(Call& call) {
    const auto& op = call.local();
    check_payload(call);
    call.communicator = field(op.comm.group);
    for (const auto& s : call.sites) call.communicator += field(std::to_string(s.rank));
    bool point = op.comm.kind == "SendRecv";
    auto start = q.phases.size();
    vector<vector<Index>> targets;
    if (op.comm.count > 1)
        for (auto& s : call.sites) targets.push_back(s.target);

    for (Index j = 0; j < Index(op.comm.count); ++j) {
        call.invocation = j;
        for (size_t r = 0; r < targets.size(); ++r) {
            auto& s = call.sites[r];
            for (size_t i = 0; i < targets[r].size(); ++i) {
                if (split(s.op->writes.at(i), op.comm.count)) continue;
                auto v = targets[r][i];
                if (j + 1 == Index(op.comm.count)) {
                    values[v].version = count_sum(values[v].version, j);
                    s.target[i] = v;
                } else {
                    auto temporary = values[v];
                    temporary.version = count_sum(temporary.version, j);
                    s.target[i] = values.size();
                    values.push_back(temporary);
                }
            }
        }
        if (point) point_to_point(call);
        else if (op.comm.kind == "AllToAll") all_to_all(call);
        else if (op.comm.kind == "AllGather" || op.comm.kind == "ReduceScatter" || op.comm.kind == "AllReduce")
            ring(call);
        else CM_THROW(CandidateRejected, "unsupported communication ", op.comm.kind);
    }
    struct Amounts {
        Index first = absent;
        Big read = 0, write = 0, send = 0, additions = 0;
    };
    std::unordered_map<Index, Amounts> totals;
    for (auto i = start; i < q.phases.size(); ++i) {
        auto& p = q.phases[i];
        auto& sum = totals[p.rank];
        if (sum.first == absent) sum.first = i;
        for (auto& a : p.reads) sum.read += a.bytes;
        for (auto& a : p.writes) sum.write += a.bytes;
        if (p.message) sum.send += q.messages.at(*p.message).bytes;
        const auto& work = q.recipes.at(p.recipe);
        if (auto it = work.compute.find("CUDA.fp32"); it != work.compute.end()) sum.additions += it->second;
    }
    Big sent = 0, additions = 0;
    for (const auto& s : call.sites) {
        auto& sum = totals.at(s.rank);
        CM_CHECK(sum.read == (s.source.empty() ? 0 : s.op->read_bytes) &&
                 sum.write == (s.target.empty() ? 0 : s.op->write_bytes),
                 op.id(), " rank ", s.rank, " read/write mismatch ", sum.read, "/", sum.write);
        if (op.comm.kind != "AllReduce")
            CM_CHECK(sum.send == (s.source.empty() ? 0 : s.op->send_bytes), op.id(), " send mismatch");
        sent += sum.send;
        additions += sum.additions;
    }
    if (op.comm.kind == "AllReduce") {
        auto& read = op.reads.front();
        const auto& input = call.sites.front().ir->value(read.ref);
        const Index p = call.sites.size();
        Int n = split(read, op.comm.count) ? flow::divide(input.elements, op.comm.count) : input.elements;
        Big expected_adds = Big(read.elements) * read.count * (p - 1);
        Big expected_bytes = Big(2) * (p - 1) * op.comm.bytes * op.comm.count;
        CM_CHECK(additions == expected_adds && sent == expected_bytes, op.id(), " reduction totals mismatch");
        auto offset = q.adjustments.size();
        if (n % p) {
            q.adjustments.emplace_back(Quantity::reduction_bytes, op.comm.group, p, expected_bytes);
            q.adjustments.emplace_back(Quantity::reduction_additions, op.comm.group, p, expected_adds);
        }
        auto elements = [&](Index block) -> Int { return n / p + (block < n % p); };
        auto bytes = [&](Index block) { return flow::nbytes(elements(block), input.spec.logical.dtype); };
        for (Index r = 0; r < p; ++r) {
            const auto& site = call.sites[r];
            const auto& sum = totals.at(site.rank);
            Int estimated = site.op->compute.empty() ? 0 : site.op->compute.at("CUDA.fp32");
            if (!(n % p)) {
                CM_CHECK(sum.additions == estimated && sum.send == site.op->send_bytes,
                         op.id(), " unequal work on uniform ring at rank ", site.rank);
                continue;
            }
            // A member omits its own block in scatter and the next block in
            // gather. It reduces every block except its first outgoing one.
            Big wire = Big(2) * op.comm.bytes - bytes(r) - bytes((r + 1) % p);
            Big adds = n - elements(back(r, 1, p));
            CM_CHECK(sum.send == wire * op.comm.count && sum.additions == adds * op.comm.count,
                     op.id(), " incorrect ring work at rank ", site.rank);
            q.adjustments[offset].record(r, sum.first, site.op->send_bytes, sum.send);
            q.adjustments[offset + 1].record(r, sum.first, estimated, sum.additions);
        }
    }
    if (op.comm.kind == "ReduceScatter") {
        auto& write = op.writes.front();
        CM_CHECK(additions == Big(write.elements) * write.count * call.sites.size() * (call.sites.size() - 1),
                 op.id(), " scatter addition mismatch");
    }
}

} // namespace costmodel::rank
