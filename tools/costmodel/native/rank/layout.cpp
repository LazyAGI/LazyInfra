#include "rank/builder.hpp"

namespace costmodel::rank {

Layout::Layout(const flow::Mesh& mesh) : mesh(mesh) {
    mesh.check();
    auto description = mesh.groups();
    size = description.at("world_size").get<Index>();
    vector<Axis> coordinates;
    for (const auto& [name, value] : description.at("coordinates").items()) {
        auto& axis = axes[name];
        axis = {value.at("degree").get<Index>(), value.at("stride").get<Index>()};
        if (axis.degree > 1) coordinates.push_back(axis);
    }
    std::ranges::sort(coordinates, {}, &Axis::stride);
    Index stride = 1;
    for (auto axis : coordinates) {
        CM_CHECK(stride == axis.stride, "overlapping mesh coordinates");
        stride = narrow(Big(stride) * axis.degree);
    }
    CM_CHECK(stride == size, "incomplete mesh coordinates");
    if (mesh.inner() == 1 && mesh.zero != 3) axes["replica"] = axes.at("dp");
    buckets.resize(mesh.dp * mesh.pp);
    for (Index r = 0; r < size; ++r)
        buckets.at(replica(r) * mesh.pp + axes.at("pp").position(r)).push_back(r);
}

Index Layout::replica(Index r) const {
    if (mesh.inner() == 1) return axes.at("dp").position(r);
    return axes.at(mesh.weight_group()).position(r) + mesh.inner() * axes.at("replica").position(r);
}

const vector<Index>& Layout::ranks(Index replica, Index stage) const {
    CM_CHECK(stage < Index(mesh.pp) && replica < Index(mesh.dp), "unknown replica or stage");
    return buckets.at(replica * mesh.pp + stage);
}

Index Layout::peer(Index r, Index stage) const {
    auto pp = axes.at("pp");
    CM_CHECK(stage < pp.degree, "invalid destination stage");
    return r % pp.stride + stage * pp.stride;
}

Index Layout::position(const string& name, Index r) const {
    if (name == "dp") return replica(r);
    if (name == "gtp") return r % mesh.gtp;
    if (name == "etp") return r % mesh.etp;
    if (name == "expert_replica") return r % mesh.tp / mesh.etp;
    if (mesh.degree(name) == 1) return 0;
    return axes.at(name).position(r);
}

const vector<Index>& Layout::group(const string& name, Index r) {
    auto degree = Index(mesh.degree(name));
    auto member = [&](Index j) -> Index {
        if (degree == 1) return r;
        if (name == "dp" && mesh.inner() > 1) {
            auto inner = axes.at(mesh.weight_group()), outer = axes.at("replica");
            auto base = r - inner.position(r) * inner.stride - outer.position(r) * outer.stride;
            return base + j % inner.degree * inner.stride + j / inner.degree * outer.stride;
        }
        if (name == "etp" || name == "gtp") return r - r % degree + j;
        if (name == "expert_replica") return r - r % mesh.tp + r % mesh.etp + j * mesh.etp;
        auto axis = axes.at(name);
        return r - axis.position(r) * axis.stride + j * axis.stride;
    };
    auto [it, fresh] = groups.try_emplace({name, member(0)});
    auto& members = it->second;
    if (fresh) {
        if (name == "etp" || name == "expert_replica") {
            auto expert = name == "etp" ? mesh.etp_members(r) : mesh.expert_replicas(r);
            members.assign(expert.begin(), expert.end());
        } else {
            members.reserve(degree);
            for (Index j = 0; j < degree; ++j) members.push_back(member(j));
        }
    }
    CM_CHECK(members.size() == degree && members.at(position(name, r)) == r, "bad ", name, " group");
    return members;
}

Int shard_axis(const LocalValue& v, const string& group) {
    auto place = v.spec.at(group);
    CM_REQUIRE(CandidateRejected, place.starts_with("S"), "missing shard axis ", v.name, " on ", group);
    Int axis = std::stoll(place.substr(1));
    return axis < 0 ? axis + Int(v.local.size()) : axis;
}

flow::Shape shard_widths(const LocalValue& v, Int axis) {
    flow::Shape widths;
    if (axis == 0) widths = v.spec.row_segments;
    if (axis + 1 == Int(v.local.size())) widths = v.spec.logical.segments;
    auto local = v.local.at(axis);
    if (widths.empty() || !local) return {local};
    Int full = 0;
    for (auto n : widths) full = flow::checked_add(full, n);
    auto degree = flow::divide(full, local);
    for (auto& n : widths) n = flow::divide(n, degree);
    return widths;
}

void Builder::bind_slice(Value& parent, const LocalValue& v, Index rank, const string& group) {
    auto axis = shard_axis(v, group);
    auto widths = shard_widths(v, axis);
    auto member = layout.position(group, rank);
    auto stride = v.strides.at(axis);
    if (widths.size() == 1) {
        parent.shift = narrow(Big(parent.shift) + Big(member) * v.local.at(axis) * stride);
        return;
    }
    auto degree = candidate.mesh.degree(group);
    auto bits = flow::bits(v.spec.logical.dtype);
    Key key;
    key.add(v.local);
    key.add(v.strides);
    key.add(v.offset);
    key.add(parent.shift);
    key.add(reinterpret_cast<uintptr_t>(parent.slice));
    key.add(widths);
    key.add(axis);
    key.add(member);
    key.add(degree);
    key.add(bits);
    if (!ctx.models.cache) key.add(values.size());
    auto [it, fresh] = slices.try_emplace(key.take());
    auto& slice = it->second;
    if (fresh) {
        slice.parent = parent.slice;
        auto part = v;
        Int first = 0;
        for (auto width : widths) {
            part.local[axis] = width;
            part.elements = flow::prod(part.local);
            auto start = narrow(Big(parent.shift) + Big(first) * stride);
            Bit delta = (Bit(first) * (degree - 1) + Bit(member) * width) * stride * bits;
            for (auto span : full_spans(part, start, false)) slice.pieces.push_back({span, delta});
            first += width;
        }
        std::ranges::sort(slice.pieces, {}, [](const Slice::Piece& p) { return p.range.lo; });
    }
    parent.slice = &slice;
}

vector<Span> Slice::physical(const vector<Span>& spans) const {
    vector<Span> result;
    for (auto span : spans) {
        auto it = std::lower_bound(pieces.begin(), pieces.end(), span.lo,
                                   [](const Piece& p, Bit start) { return p.range.hi <= start; });
        while (span.lo < span.hi) {
            CM_CHECK(it != pieces.end() && it->range.lo <= span.lo, "unmapped segmented slice");
            auto end = std::min(it->range.hi, span.hi);
            result.push_back({span.lo + it->shift, end + it->shift});
            span.lo = end;
            ++it;
        }
    }
    if (parent) return parent->physical(result);
    return result;
}

Recipe recipe(const flow::Compute& compute, Bytes workspace) {
    Recipe result;
    result.workspace = workspace;
    for (const auto& [name, amount] : compute) {
        CM_CHECK(!name.empty() && amount >= 0, "bad compute declaration");
        if (amount) result.compute.emplace(name, amount);
    }
    result.slots = !result.compute.empty();
    return result;
}

} // namespace costmodel::rank
