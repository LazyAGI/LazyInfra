#pragma once

#include "common/spec.hpp"

namespace costmodel::flow {

struct Mesh {
    Int tp = 1, dp = 1, zero = 0, fsdp = 1, ep = 1, etp = 1, cp = 1, pp = 1, gtp = 1, gtp_alignment = 0;
    bool sp = false;

    explicit Mesh(const Json& options = Json::object());
    static Names option_names();
    void check() const;
    auto operator<=>(const Mesh&) const = default;
    Int degree(const std::string& group) const;
    Int gtp_remat() const { return gtp / tp; }
    Int inner() const { return std::max(fsdp, gtp_remat()); }
    Int replica() const { return zero == 3 ? 1 : dp / inner(); }
    bool sequence() const { return sp && tp > 1; }
    Names data_axes() const;
    std::string weight_group() const;
    Json groups() const;
    Json portable() const;
    Shape etp_members(Int rank) const;
    Shape expert_replicas(Int rank) const;
};

struct LocalTensorSpec {
    TensorSpec logical;
    Layout layout;
    Int stage = 0;
    Shape padded;
    Shape row_segments; // Depthwise kernels follow the input channel segments along axis 0.

    Int sequence_dim = logical.shape.size() >= 3 ? 1 : -1;
    std::string sequence_axis() const {
        CM_CHECK(sequence_dim >= 0, "ambiguous sequence axis, specify sequence_axis");
        return "S" + std::to_string(sequence_dim);
    }
    bool operator==(const LocalTensorSpec&) const = default;
    std::string at(const std::string& group) const;
    LocalTensorSpec place(const std::string& group, const std::string& how) const;
    Shape local(const Mesh&) const;
    void normalize_axes();
    bool shards(Int axis) const;
    bool whole_groups(const Mesh&, Int width) const;
    Int size(const Mesh& m) const { return prod(local(m)); }
    Json desc(const Mesh&) const;
};

} // namespace costmodel::flow
