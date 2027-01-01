#include "parallel/mesh.hpp"
#include <charconv>
#include <numeric>
#include <utility>

namespace costmodel::flow {

static const std::map<std::string, Int Mesh::*> fields{
    {"tp", &Mesh::tp},     {"dp", &Mesh::dp},
    {"fsdp", &Mesh::fsdp}, {"zero", &Mesh::zero},
    {"cp", &Mesh::cp},     {"pp", &Mesh::pp},
    {"ep", &Mesh::ep},     {"etp", &Mesh::etp},
    {"gtp", &Mesh::gtp},   {"gtp_alignment", &Mesh::gtp_alignment}};

Names Mesh::option_names() {
    Names names{"sp"};
    for (const auto& [name, member] : fields) names.push_back(name);
    return names;
}

Mesh::Mesh(const Json& options) {
    CM_CHECK(options.is_object(), "mesh options must be an object");
    for (auto& [name, v] : options.items()) {
        if (name == "sp") {
            CM_CHECK(v.is_boolean(), "sp must be bool");
            sp = v;
            continue;
        }
        if ((name == "dp" || name == "gtp") && v.is_null()) continue;
        CM_CHECK(fields.contains(name) && v.is_number_integer(), "bad mesh dimension ", name);
        this->*fields.at(name) = v.get<Int>();
    }
    CM_CHECK(tp > 0, "bad mesh dimension tp");
    if (!options.contains("gtp") || options.at("gtp").is_null()) gtp = tp;
    if (!options.contains("dp") || options.at("dp").is_null()) dp = inner();
    check();
}

void Mesh::check() const {
    for (auto [name, member] : fields) {
        const Int min = (name == "zero" || name == "gtp_alignment") ? 0 : 1;
        CM_CHECK(this->*member >= min, "bad mesh dimension ", name);
    }
    CM_CHECK(gtp % tp == 0, "GTP must be a positive multiple of TP");
    CM_CHECK(tp % etp == 0, "ETP must divide TP");
    CM_CHECK(zero <= 3, "invalid ZeRO level");
    CM_CHECK((zero > 0) + (fsdp > 1) + (gtp_remat() > 1) <= 1, "overlapping parameter partitions");
    CM_CHECK(dp % inner() == 0, "DP must contain whole restore groups");
    CM_CHECK(!zero || dp > 1, "ZeRO needs dp > 1");
    prod({tp, cp, ep, dp, pp});
}

Int Mesh::degree(const std::string& g) const {
    if (g == "expert_replica") return tp / etp;
    if (g == "gtp_remat") return gtp_remat();
    if (g == "replica") return replica();
    CM_CHECK(fields.contains(g) && g != "gtp_alignment" && g != "zero", "unknown mesh axis ", g);
    return this->*fields.at(g);
}

std::string Mesh::weight_group() const {
    if (gtp_remat() > 1) return "gtp_remat";
    if (zero == 3) return "dp";
    return fsdp > 1 ? "fsdp" : "";
}

Names Mesh::data_axes() const {
    if (inner() > 1) return {weight_group(), "replica", "ep"};
    return {"dp", "ep"};
}

Shape Mesh::etp_members(Int rank) const {
    check();
    CM_CHECK(rank >= 0 && rank < tp * dp * ep * cp * pp, "rank outside mesh");
    Shape members(etp);
    std::iota(members.begin(), members.end(), rank - rank % etp);
    return members;
}

Shape Mesh::expert_replicas(Int rank) const {
    check();
    CM_CHECK(rank >= 0 && rank < tp * dp * ep * cp * pp, "rank outside mesh");
    Shape members;
    for (Int i = 0; i < tp; i += etp) members.push_back(rank - rank % tp + rank % etp + i);
    return members;
}

Json Mesh::groups() const {
    Names axes{"tp"};
    if (inner() > 1) axes.push_back(weight_group());
    std::string outer = inner() > 1 ? "replica" : "dp";
    append(axes, {"cp", "ep", outer, "pp"});
    // Own each object before inserting fields. Older JSON constructors can
    // leak a partially built initializer list when the host budget runs out.
    auto coordinate = [](Int degree, Int stride) {
        Json axis = Json::object();
        axis["degree"] = degree;
        axis["stride"] = stride;
        return axis;
    };
    Int stride = 1;
    Json coords = Json::object();
    for (auto& axis : axes) {
        auto width = degree(axis);
        coords[axis] = coordinate(width, stride);
        stride *= width;
    }
    Json result = Json::object();
    result["world_size"] = stride;
    result["coordinates"] = std::move(coords);
    result["data_axes"] = data_axes();
    result["data_degree"] = dp * ep;
    result["restore_axis"] = weight_group().empty() ? Json(nullptr) : Json(weight_group());
    result["replica_axis"] = zero == 3 ? Json(nullptr) : Json(outer);
    if (etp > 1) {
        // This is a factorization of the existing TP coordinate.
        Json experts = Json::object();
        experts["etp"] = coordinate(etp, 1);
        experts["expert_replica"] = coordinate(tp / etp, etp);
        result["expert_coordinates"] = std::move(experts);
    }
    return result;
}

Json Mesh::portable() const {
    Json out = {{"sp", sp}, {"gtp_remat", gtp_remat()}, {"replica", replica()}};
    for (auto& [name, member] : fields) out[name] = this->*member;
    return out;
}

std::string LocalTensorSpec::at(const std::string& group) const {
    auto it = layout.find(group);
    return it == layout.end() ? "R" : it->second;
}

LocalTensorSpec LocalTensorSpec::place(const std::string& group, const std::string& how) const {
    auto result = *this;
    if (how == "R")
        result.layout.erase(group);
    else
        result.layout[group] = how;
    return result;
}

static Int shard_axis(const std::string& placement, Int rank) {
    Int axis = 0;
    auto end = placement.data() + placement.size();
    CM_CHECK(placement.starts_with("S"), "unknown placement ", placement);
    auto [ptr, err] = std::from_chars(placement.data() + 1, end, axis);
    CM_CHECK(err == std::errc{} && ptr == end && axis >= -rank && axis < rank, "invalid axis ", placement);
    return axis < 0 ? axis + rank : axis;
}

// Extension layouts may spell a channel/head axis from the front. Use
// the same spelling as native activation rules before downstream matching.
void LocalTensorSpec::normalize_axes() {
    const Int rank = logical.shape.size();
    for (auto& [group, placement] : layout) {
        if (placement == "P") continue;
        Int axis = shard_axis(placement, rank);
        if (axis >= 2 || (axis == 1 && rank == 2 && floating(logical.dtype))) axis -= rank;
        placement = "S" + std::to_string(axis);
    }
}

bool LocalTensorSpec::shards(Int axis) const {
    const Int rank = logical.shape.size();
    for (auto& [group, p] : layout)
        if (p != "P" && shard_axis(p, rank) == (axis < 0 ? axis + rank : axis)) return true;
    return false;
}

bool LocalTensorSpec::whole_groups(const Mesh& m, Int width) const {
    CM_CHECK(width > 0, "bad group width");
    const Int n = local(m).back();
    if (n % width) return false;
    if (logical.segments.empty() || n == logical.width()) return true;
    const Int degree = divide(logical.width(), n);
    return std::ranges::all_of(logical.segments, [&](Int w) { return divide(w, degree) % width == 0; });
}

Shape LocalTensorSpec::local(const Mesh& m) const {
    Shape dims = padded.empty() ? logical.shape : padded;
    const Int rank = dims.size();
    CM_CHECK(dims.size() == logical.shape.size(), "invalid padding rank");
    for (size_t i = 0; i < padded.size(); ++i) CM_CHECK(dims[i] >= logical.shape[i], "shrinking padding");
    unsigned used = 0;
    Int feature_degree = 1, row_degree = 1;
    for (auto& [group, p] : layout) {
        const Int count = m.degree(group);
        // TP and DP can each be factored into two subgroups. GTP spans TP and the restore group.
        if (count > 1) {
            constexpr unsigned expert = 1, copy = 2, restore = 4, outer = 8;
            constexpr unsigned tp = expert | copy;
            unsigned mask = 0;
            if (group == "tp") mask = tp;
            if (group == "etp") mask = expert;
            if (group == "expert_replica") mask = copy;
            if (group == "dp") mask = restore | outer;
            if (group == "fsdp" || group == "gtp_remat") mask = restore;
            if (group == "replica") mask = outer;
            if (group == "gtp") mask = (m.tp > 1 ? tp : 0) | (m.gtp_remat() > 1 ? restore : 0);
            CM_CHECK(!(mask & used), "overlapping mesh axes at ", group);
            used |= mask;
        }
        if (p == "P") continue;
        Int axis = shard_axis(p, rank);
        dims[axis] = divide(dims[axis], count);
        if (axis == 0) row_degree = checked_mul(row_degree, count);
        if (axis == rank - 1) feature_degree = checked_mul(feature_degree, count);
    }
    for (auto rows : row_segments) CM_CHECK_DIVISIBLE(rows, row_degree);
    if (feature_degree > 1)
        for (auto w : logical.segments) CM_CHECK_DIVISIBLE(w, feature_degree);
    return dims;
}

Json LocalTensorSpec::desc(const Mesh& m) const {
    auto dims = local(m);
    Json info = {{"shape", logical.shape},
                 {"local", dims},
                 {"dtype", logical.dtype},
                 {"layout", layout},
                 {"bytes", nbytes(prod(dims), logical.dtype)},
                 {"stage", stage}};
    if (!row_segments.empty()) info["row_segments"] = row_segments;
    if (!padded.empty()) info["padded"] = padded;
    if (!logical.segments.empty()) info["segments"] = logical.segments;
    return info;
}

} // namespace costmodel::flow
