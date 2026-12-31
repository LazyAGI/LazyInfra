#include "parallel/mesh.hpp"
#include <charconv>
#include <numeric>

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
    Int stride = 1;
    Json coords;
    for (auto& axis : axes) {
        coords[axis] = {{"degree", degree(axis)}, {"stride", stride}};
        stride *= degree(axis);
    }
    Json result = {{"world_size", stride},
                   {"coordinates", coords},
                   {"data_axes", data_axes()},
                   {"data_degree", dp * ep},
                   {"restore_axis", weight_group().empty() ? Json(nullptr) : Json(weight_group())},
                   {"replica_axis", zero == 3 ? Json(nullptr) : Json(outer)}};
    if (etp > 1) {
        // This is a factorization of the existing TP coordinate.
        result["expert_coordinates"] = {{"etp", {{"degree", etp}, {"stride", 1}}},
                                        {"expert_replica", {{"degree", tp / etp}, {"stride", etp}}}};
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

Shape LocalTensorSpec::local(const Mesh& m) const {
    Shape dims = padded.empty() ? logical.shape : padded;
    CM_CHECK(!layout.contains("tp") || (!layout.contains("etp") && !layout.contains("expert_replica")),
             "TP and its subgroups cannot independently partition the same tensor");
    Int rank = dims.size();
    CM_CHECK(dims.size() == logical.shape.size(), "invalid padding rank");
    for (size_t i = 0; i < padded.size(); ++i) CM_CHECK(dims[i] >= logical.shape[i], "shrinking padding");
    for (auto& [group, p] : layout) {
        const Int count = m.degree(group);
        if (p == "P") continue;
        CM_CHECK(p.starts_with("S"), "unknown placement ", p);
        Int axis = 0;
        auto end = p.data() + p.size();
        auto [ptr, err] = std::from_chars(p.data() + 1, end, axis);
        CM_CHECK(err == std::errc{} && ptr == end && axis >= -rank && axis < rank, "invalid axis ", p);
        if (axis < 0) axis += rank;
        dims[axis] = divide(dims[axis], count);
        if (axis == rank - 1)
            for (auto w : logical.segments) CM_CHECK_DIVISIBLE(w, count);
    }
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
    if (!padded.empty()) info["padded"] = padded;
    if (!logical.segments.empty()) info["segments"] = logical.segments;
    return info;
}

} // namespace costmodel::flow
