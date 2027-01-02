#include "rank/builder.hpp"

#include "ops/backbone/experts.hpp"

namespace costmodel::rank {
namespace {

void append(Port& port, Span region) {
    if (region.lo == region.hi) return;
    if (!port.domain.empty() && port.domain.back().hi == region.lo)
        port.domain.back().hi = region.hi;
    else port.domain.push_back(region);
}

Port slice(const Site& s, Index destination, Index degree, Index shift) {
    auto x = s.ir->value(s.op->reads.at(0).ref);
    auto& y = s.ir->value(s.op->writes.at(0).ref);
    auto shard = y.spec.at(s.op->comm.group);
    CM_REQUIRE(CandidateRejected, shard.starts_with("S"), "AllToAll lacks a destination slice");
    Int axis = std::stoll(shard.substr(1));
    if (axis < 0) axis += Int(x.local.size());
    x.local.at(axis) = flow::divide(x.local.at(axis), degree);
    auto delta = narrow(Big(destination) * x.local.at(axis) * x.strides.at(axis));
    return {full_spans(x, count_sum(shift, delta), false)};
}

struct Routing {
    bool dispatch, forward;
    Index rows, top;
    bool replicated() const { return dispatch == forward; }
    string control() const { return dispatch && forward ? "Ids" : "Route"; }
};

Routing routing(const Site& s) {
    const auto& node = s.ir->model->nodes.at(s.op->node.index);
    const auto& rule = *node.rule;
    const auto& schema = *node.schema;
    // A registration can give the same native rule a new logical name.
    // A workload override, even with the same ports, needs its own routing.
    bool dispatch = typeid(rule) == typeid(flow::backbone::Dispatch);
    bool combine = typeid(rule) == typeid(flow::backbone::Combine);
    bool known = (dispatch && schema.inputs == flow::Names{"X", "Weights", "Ids"} &&
                  schema.outputs == flow::Names{"Tokens", "P", "Route"}) ||
                 (combine && schema.inputs == flow::Names{"X", "Route"} && schema.outputs == flow::Names{"Y"});
    CM_REQUIRE(CandidateRejected, known && schema.version == "1" && !node.callbacks,
               node.path, " unknown mixed exchange");
    auto& ports = s.ir->nodes.at(s.op->node.index).ports;
    auto& tokens = s.ir->value(ports.at(dispatch ? "Tokens" : "X"));
    auto n = tokens.elements;
    if (tokens.spec.at("expert_replica") == "S1") n = flow::divide(n, s.ir->mesh.etp);
    auto rows = flow::divide(n, tokens.spec.logical.width());
    auto top = dispatch ? s.ir->value(ports.at("Weights")).spec.logical.width() : node.args.at("top").get<Int>();
    CM_REQUIRE(CandidateRejected, top > 0 && rows % top == 0 && rows % s.ir->mesh.ep == 0,
               node.path, " unbalanced expert routes");
    return {dispatch, s.op->period != flow::Period::Backward, Index(rows), Index(top)};
}

// An ETP lane consumes the corresponding sequence slice in every sample.
// Offsets already include nested views and any rank-local boundary slice.
Index row_width(const LocalValue& v, const flow::LocalAccess& a) {
    // Dispatch scores have a distinct scalar for each route of a token.
    return a.port == "Weights" ? 1 : v.local.back();
}

Span row_span(const LocalValue& v, const flow::LocalAccess& a, Index row, Index lane, Index shift) {
    auto width = row_width(v, a);
    Index rows = flow::divide(a.elements, width);
    CM_CHECK(row < rows, "route row outside source");
    if (a.elements != v.elements) {
        CM_REQUIRE(CandidateRejected, a.region == "sequence slice by ETP rank", "unknown routed region");
        Index slices = flow::divide(v.elements, a.elements);
        Index local = flow::divide(rows, v.local.front());
        row = (row / local * slices + lane) * local + row % local;
    }
    Bit bits = flow::bits(v.spec.logical.dtype);
    Index flat = row * width;
    Bit address = Bit(v.offset) + shift;
    for (size_t i = v.local.size(); i-- > 0 && flat;) {
        address += Bit(flat % v.local[i]) * v.strides[i];
        flat /= v.local[i];
    }
    Bit start = address * bits;
    return {start, start + Bit(width) * bits};
}

using Dependencies = std::set<std::pair<Index, Index>>;

// A packed row can share a boundary byte with a row sent at another step.
// Keep both bit domains live, but only the first reader fetches that byte.
void charge_packed(vector<Port>& charged, Dependencies& dependencies) {
    std::unordered_map<Bytes, Index> owners;
    for (Index step = 0; step < charged.size(); ++step) {
        auto reused = [&](Bytes byte) {
            auto [it, first] = owners.try_emplace(byte, step);
            if (it->second != step) dependencies.emplace(it->second, step);
            return !first;
        };
        auto& port = charged[step];
        port.indirect = true;
        for (Span span : port.domain) {
            if (span.lo % 8 && reused(Bytes(span.lo / 8))) span.lo += 8 - span.lo % 8;
            if (span.hi % 8 && reused(Bytes(span.hi / 8))) span.hi -= span.hi % 8;
            if (span.lo < span.hi) port.charges.push_back(span);
        }
    }
}

void charge_rows(Builder& builder, const Site& site, size_t index, Routing rule,
                 const vector<Index>& uses, Index prepare) {
    const auto& a = site.op->reads[index];
    const auto& v = site.ir->value(a.ref);
    Index src = site.source[index];
    Index lane = builder.layout.position("etp", site.rank);
    bool control = a.port == rule.control();
    bool replicate = rule.replicated() && (a.port == "X" || a.port == "dY");
    CM_REQUIRE(CandidateRejected, v.local.size() >= 2 && v.strides.size() == v.local.size() &&
               a.count == 1 && (row_width(v, a) == 1 || v.strides.back() == 1),
               "ambiguous expert row ", v.name);
    Index degree = uses.size(), rows = flow::divide(a.elements, row_width(v, a));
    CM_CHECK(control || (replicate ? rows * rule.top : rows) == rule.rows, "expert row count ", a.port);
    vector<Port> charged(degree), retained(degree), reused(degree);
    Dependencies dependencies;
    for (Index row = 0; row < rows; ++row) {
        auto span = row_span(v, a, row, lane, builder.values[src].shift);
        if (control) {
            append(charged[0], span);
            continue;
        }
        auto copies = replicate ? rule.top : 1;
        auto offset = row * copies % degree;
        if (!rule.replicated() && offset) offset = degree - offset;
        // Consecutive choices form a circular interval of endpoints. Only
        // the first use reads HBM and the final use pins the source.
        auto begin = offset ? offset - 1 : degree - 1;
        auto end = begin + std::min(copies, degree);
        Index first = end > degree ? 0 : begin;
        Index last = end > degree ? degree - 1 : end - 1;
        append(charged[first], span);
        if (last != first) {
            append(retained[last], span);
            retained[last].indirect = true;
            for (Index i = begin; i < end; ++i) {
                Index step = i % degree;
                if (step == first) continue;
                dependencies.emplace(first, step);
                if (step != last) append(reused[step], span);
            }
        }
    }
    if (control) {
        builder.dependencies.emplace_back(src, prepare);
        builder.transfer(prepare, src, charged.front(), false);
        return;
    }
    if (flow::bits(v.spec.logical.dtype) % 8) charge_packed(charged, dependencies);
    for (auto [first, step] : dependencies) builder.edge(uses[first], uses[step]);
    auto& source = builder.values[src];
    for (Index i = 0; i < degree; ++i) {
        if (!charged[i].domain.empty()) builder.transfer(uses[i], src, charged[i], false);
        auto& spans = reused[i].domain;
        if (source.slice) spans = source.slice->physical(spans);
        for (auto span : spans)
            builder.touches[source.block].push_back({span, uses[i], source.version, Use::read});
        if (!retained[i].domain.empty()) builder.transfer(uses[i], src, retained[i], false);
    }
}

} // namespace

void Builder::all_to_all(Call& call) {
    const auto& op = call.local();
    Index p = call.sites.size();
    CM_REQUIRE(CandidateRejected, op.comm.count == 1, "repeated AllToAll lacks routed subdivisions");
    auto bytes = flow::divide(op.comm.bytes, p);
    vector<vector<Index>> ready(p), uses(p);
    vector<Index> prepare(p, absent);
    std::optional<Routing> route;
    if (op.comm.group == "ep") route = routing(call.sites.front());
    auto control = route && route->dispatch && route->forward;
    if (route) {
        for (Index r = 0; r < p; ++r) {
            auto& site = call.sites[r];
            auto work = control ? recipe(op.compute, op.workspace) : Recipe{};
            prepare[r] = phase(call.order, site.rank, site.batch, site.op, "prepare", std::move(work));
            ready[r].push_back(prepare[r]);
        }
    } else CM_REQUIRE(CandidateRejected, op.reads.size() == 1 && op.writes.size() == 1 &&
                      op.compute.empty(), "AllToAll source ambiguous");
    for (Index t = 1; t < p; ++t) {
        auto ids = endpoints(call, ready, t);
        for (Index r = 0; r < p; ++r) {
            send(ids[r], call.sites[(r + t) % p].rank, bytes);
            uses[r].push_back(ids[r]);
            ready[r] = {ids[r], ids[(r + p - t) % p]};
        }
    }
    for (Index r = 0; r < p; ++r) {
        auto& s = call.sites[r];
        auto work = control ? Recipe{} : recipe(op.compute, op.workspace);
        auto out = writeback(call, r, ready[r], p, std::move(work));
        uses[r].push_back(out);
        if (route) {
            for (size_t i = 0; i < s.source.size(); ++i)
                charge_rows(*this, s, i, *route, uses[r], prepare[r]);
        } else {
            auto v = s.source.at(0);
            for (Index t = 1; t <= p; ++t)
                transfer(uses[r][t - 1], v, slice(s, (r + t) % p, p, values[v].shift), false);
        }
    }
}

} // namespace costmodel::rank
