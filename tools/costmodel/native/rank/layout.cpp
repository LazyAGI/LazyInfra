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
