#include "ops/op.hpp"

namespace costmodel::flow {

std::vector<Access> accesses(const Names& names) {
    return {names.begin(), names.end()};
}

Names gradients(const Names& names) {
    Names result;
    for (auto& n : names) result.push_back("d" + n);
    return result;
}

Compute cuda(Int n, std::string dtype, Compute special) {
    Compute result;
    if (n) result["CUDA." + dtype] = n;
    for (auto& [k, v] : special)
        if (v) result["Special." + k + "." + dtype] = v;
    return result;
}

Compute tc(Int n, std::string x, std::string w) {
    if (!n) return {};
    return {{"TensorCore." + x + "x" + w + ".fp32", n}};
}

Compute combine(Compute a, const Compute& b) {
    for (auto& [k, v] : b) a[k] = checked_add(a[k], v);
    return a;
}

Names InferContext::data_inputs() const {
    Names result;
    for (size_t i = 0; i < schema.inputs.size(); ++i)
        if (!has(schema.metadata, i) && inputs.contains(schema.inputs[i])) result.push_back(schema.inputs[i]);
    return result;
}

LogicalResult Op::infer(const InferContext& c) const {
    LogicalResult r;
    r.outputs[c.schema.outputs.at(0)] = c.x();
    return r;
}

BackwardResult Op::backward(const BackwardContext& c) const {
    auto reads = c.dy;
    append(reads, c.op.data_inputs());
    append(reads, c.logical.params.keys());
    Phase phase{"Backward", accesses(reads), accesses(gradients(c.need))};
    return {phase};
}

PartitionResult Op::partition(const PartitionContext& c) const {
    PartitionResult r;
    const auto& x = c.x();
    for (auto& [port, spec] : c.op.logical.outputs) {
        auto& out = r.outputs[port];
        out = {spec, x.layout, x.stage};
        if (spec.shape.size() == x.logical.shape.size()) out.sequence_dim = x.sequence_dim;
    }
    for (auto& [port, spec] : c.op.logical.aux) r.aux[port] = {spec, x.layout, x.stage};
    for (auto& [port, spec] : c.op.logical.params) r.params[port] = {spec, {}, x.stage};
    return r;
}

WorkProfile Op::workload(const WorkloadContext& c) const {
    return c.phase;
}

} // namespace costmodel::flow
