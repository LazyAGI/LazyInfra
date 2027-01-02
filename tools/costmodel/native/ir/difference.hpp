#pragma once

#include "common/text.hpp"
#include "ops/op.hpp"

namespace costmodel::flow {

// Format only the first differing field. Preserve port and access order.
namespace diagnostic {
inline Json value(const auto& v) { return Json(v); }
inline Json value(const TensorSpec& v) {
    return {{"shape", v.shape}, {"dtype", v.dtype}, {"segments", v.segments}};
}
inline Json value(const LocalTensorSpec& v) {
    return {{"logical", value(v.logical)}, {"layout", v.layout}, {"stage", v.stage},
            {"padded", v.padded}, {"row_segments", v.row_segments}};
}
inline Json value(const View& v) {
    return {{"source", v.source}, {"offset", v.offset}, {"strides", v.strides}};
}
inline Json value(const std::vector<Access>& accesses) {
    auto result = Json::array();
    for (const auto& a : accesses)
        result.push_back({{"ref", a.ref}, {"count", a.count}, {"region", a.region},
                          {"elements", a.elements ? Json(*a.elements) : Json(nullptr)}});
    return result;
}
template<class T> Json value(const Ports<T>& ports) {
    auto result = Json::array();
    for (const auto& [name, field] : ports)
        result.push_back(Json::array({name, value(field)}));
    return result;
}
} // namespace diagnostic

struct Difference {
    std::string text;
    void check(const char* field, const auto& before, const auto& after) {
        if (text.empty() && before != after)
            text = join_text({field, " ", diagnostic::value(before).dump(),
                              " -> ", diagnostic::value(after).dump()});
    }
};

inline std::string difference(const Phase& a, const Phase& b) {
    Difference diff;
    diff.check("name", a.name, b.name);
    diff.check("workspace", a.workspace, b.workspace);
    diff.check("estimate", a.estimate, b.estimate);
    diff.check("comm.kind", a.comm.kind, b.comm.kind);
    diff.check("comm.group", a.comm.group, b.comm.group);
    diff.check("comm.bytes", a.comm.bytes, b.comm.bytes);
    diff.check("comm.count", a.comm.count, b.comm.count);
    diff.check("compute", a.compute, b.compute);
    diff.check("reads", a.reads, b.reads);
    diff.check("writes", a.writes, b.writes);
    diff.check("aliases", a.aliases, b.aliases);
    if (a.pre_gather_layout && b.pre_gather_layout)
        diff.check("pre_gather_layout", *a.pre_gather_layout, *b.pre_gather_layout);
    else
        diff.check("pre_gather_layout present", bool(a.pre_gather_layout), bool(b.pre_gather_layout));
    return diff.text;
}

inline std::string difference(const PartitionResult& a, const PartitionResult& b) {
    Difference diff;
    diff.check("outputs", a.outputs, b.outputs);
    diff.check("params", a.params, b.params);
    diff.check("aux", a.aux, b.aux);
    diff.check("grad_groups", a.grad_groups, b.grad_groups);
    diff.check("communication", a.communication, b.communication);
    diff.check("grad_layout", a.grad_layout, b.grad_layout);
    return diff.text;
}

inline std::string difference(const LogicalResult& a, const LogicalResult& b) {
    Difference diff;
    diff.check("outputs", a.outputs, b.outputs);
    diff.check("params", a.params, b.params);
    diff.check("aux", a.aux, b.aux);
    diff.check("routes", a.routes, b.routes);
    return diff.text.empty() ? difference(a.forward, b.forward) : diff.text;
}

inline std::string difference(const BackwardResult& a, const BackwardResult& b) {
    Difference diff;
    diff.check("phase count", a.size(), b.size());
    if (!diff.text.empty()) return diff.text;
    for (size_t i = 0; i < a.size(); ++i)
        if (auto text = difference(a[i], b[i]); !text.empty())
            return join_text({"phase ", std::to_string(i), " ", a[i].name, " ", text});
    return {};
}

} // namespace costmodel::flow
