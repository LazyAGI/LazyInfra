#include "ops/common/gemm.hpp"

#include <sstream>

#include "ops/basic/families.hpp"
#include "ops/common/shape.hpp"

namespace costmodel::flow {

Shape segments(const Json& args) {
    const auto text = args.value("segments", std::string{});
    if (text.empty()) return {};
    std::istringstream input(text);
    Shape result;
    while (true) {
        Int width;
        CM_CHECK((input >> width) && width > 0, "bad segment widths: ", text);
        result.push_back(width);
        input >> std::ws;
        if (input.eof()) return result;
        CM_CHECK(input.get() == ',', "bad segment widths: ", text);
    }
}

void partition_contraction(const PartitionContext& c, PartitionResult& result,
                           const std::string& group) {
    const auto& x = c.x();
    const auto& args = c.op.op.args;
    const auto& w = result.params.at("W");
    const Int k = x.local(c.mesh).back();
    const auto how = c.mesh.degree(group) > 1 ? args.at("tp").get<std::string>() : "replicate";
    if (how == "column") {
        CM_REQUIRE(PartitionError, x.at(group) == "R", group, " column needs R, declare g or CopyTP");
        result.params.at("W").layout[group] = "S-1";
        if (result.params.contains("B")) result.params.at("B").layout[group] = "S-1";
        for (auto& [port, y] : result.outputs) y.layout[group] = "S-1";
        result.grad_layout["X"] = x.place(group, "P").layout;
    } else if (how == "row") {
        CM_REQUIRE(PartitionError, x.at(group) == "S-1", group, " row needs S(K)");
        CM_REQUIRE(PartitionError, !args.value("bias", false),
                   "row bias must be added after explicit reduction");
        CM_REQUIRE(PartitionError, x.logical.segments.empty(), "row needs a single partitioned K");
        result.params.at("W").layout[group] = "S-2";
        result.outputs.at("Y").layout[group] = "P";
    } else {
        CM_REQUIRE(PartitionError, x.at(group) != "P" && x.at(group) != "S-1",
                   "replicated contraction needs complete K");
    }
    CM_REQUIRE(PartitionError, k == w.local(c.mesh).at(w.logical.shape.size() - 2),
               "input and weight have different local K");
}

Int gemm(const LocalTensorSpec& x, const LocalTensorSpec& y, const Mesh& mesh) {
    const auto shape = y.local(mesh);
    CM_CHECK(!shape.empty(), "GEMM requires an output width");
    return prod({2, x.size(mesh), shape.back()});
}

Compute projection(const WorkloadContext& c, Int ops) {
    const auto& name = c.phase.name;
    if (name == "Forward") return tc(ops, c.op.x().logical.dtype, c.local.params.at("W").logical.dtype);
    const auto dy = grad_dtype(c.local.outputs.at("Y").logical.dtype);
    return tc(ops, name == "Dgrad" || name == "GradX" ? dy : c.op.x().logical.dtype,
              name == "Wgrad" || name == "GradW" ? dy : c.local.params.at("W").logical.dtype);
}

LogicalResult Linear::infer(const InferContext& c) const {
    const auto& x = c.x();
    CM_CHECK(floating(x.dtype), "GEMM requires floating point input");
    const Int out = c.args.at("out");
    auto y = x.width(out);
    y.segments = segments(c.args);
    LogicalResult r;
    r.params["W"] = {{x.width(), out}, c.args.at("weight_dtype").get<std::string>(), y.segments};
    if (c.args.at("bias")) r.params["B"] = {{out}, x.dtype, y.segments};
    r.outputs["Y"] = std::move(y);
    return r;
}

// Validate saved declarations without dispatching infer/backward on load.
void check_projection(const InferContext& c, const LogicalResult& r) {
    const auto& x = c.x();
    const auto& y = r.outputs.at("Y");
    const Int out = c.args.at("out");
    const bool bias = c.args.at("bias");
    CM_CHECK(floating(x.dtype) && same_prefix(x, y) && x.dtype == y.dtype && y.width() == out &&
                 y.segments == segments(c.args),
             "invalid projection output");
    TensorSpec w{{x.width(), out}, c.args.at("weight_dtype"), y.segments};
    CM_CHECK(r.params.at("W") == w && r.params.size() == (bias ? 2 : 1) && r.aux.empty(),
             "invalid projection spec");
    if (bias) {
        TensorSpec b{{out}, x.dtype, y.segments};
        CM_CHECK_EQ(r.params.at("B"), b, "invalid projection bias");
    }
    Names routes{"X"};
    append(routes, r.params.keys());
    CM_CHECK(std::ranges::is_permutation(r.routes.at("Y"), routes), "invalid projection routes");
}

static const BackwardResult projection_rules{
    {"Dgrad", {"dY", "W"}, {"dX"}},
    {"Wgrad", {"X", "dY"}, {"dW"}},
    {"Bgrad", {"dY"}, {"dB"}},
};

void check_projection_gradients(const BackwardResult& phases) {
    for (const auto& phase : phases) {
        auto it = std::ranges::find(projection_rules, phase.name, &Phase::name);
        CM_CHECK(it != projection_rules.end() && phase.writes == it->writes &&
                     std::ranges::is_permutation(phase.reads, it->reads) && phase.aliases.empty(),
                 "invalid projection gradient dependencies");
    }
}

BackwardResult Linear::backward(const BackwardContext& c) const {
    BackwardResult phases;
    for (const auto& rule : projection_rules)
        if (has(c.need, rule.writes.front().ref.substr(1))) phases.push_back(rule);
    return phases;
}

PartitionResult Linear::partition(const PartitionContext& c) const {
    auto r = Op::partition(c);
    partition_contraction(c, r, c.op.op.schema.group);
    return r;
}

WorkProfile Linear::workload(const WorkloadContext& c) const {
    auto p = c.phase;
    const auto& mesh = c.op.mesh;
    const auto& x = c.op.x();
    const auto& y = c.local.outputs.at("Y");
    const auto& params = c.local.params;
    if (p.name == "Bgrad") {
        p.compute = cuda(std::max<Int>(0, y.size(mesh) - params.at("B").size(mesh)));
        return p;
    }
    p.compute = projection(c, gemm(x, y, mesh));
    if (p.name == "Forward" && params.contains("B"))
        p.compute.merge(cuda(y.size(mesh), y.logical.dtype));
    return p;
}

namespace {

struct QKV final : Op {
    LogicalResult infer(const InferContext& c) const override {
        CM_CHECK(floating(c.x().dtype), "QKV requires floating point input");
        const Int dim = c.args.at("dim");
        const Int out = prod({3, dim});
        const Shape parts(3, dim);
        LogicalResult r;
        r.params["W"] = {{c.x().width(), out}, "bf16", parts};
        if (c.args.at("bias")) r.params["B"] = {{out}, "bf16", parts};
        for (const auto& key : c.schema.outputs) r.outputs[key] = c.x().width(dim);
        return r;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        Phase p{"Backward", accesses(c.dy), accesses(gradients(c.need))};
        if (has(c.need, "X")) p.reads.emplace_back("W");
        if (has(c.need, "W")) p.reads.emplace_back("X");
        return {std::move(p)};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto r = Op::partition(c);
        partition_contraction(c, r, "tp");
        return r;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        const auto& mesh = c.op.mesh;
        const auto& x = c.op.x();
        const auto& q = c.local.outputs.at("Q");
        const auto& weight = c.local.params.at("W");
        const auto& need = c.op.op.need;
        const bool forward = p.name == "Forward";
        const Int count = forward ? c.local.outputs.size() : c.op.op.dy.size();
        const Int ops = checked_mul(gemm(x, q, mesh), count);
        if (!forward) p.estimate = "fused selected QKV gradients, dense contribution buffers";
        if (forward || has(need, "X"))
            p.compute =
                tc(ops, forward ? x.logical.dtype : grad_dtype(q.logical.dtype), weight.logical.dtype);
        if (!forward && has(need, "W"))
            p.compute = combine(std::move(p.compute), tc(ops, x.logical.dtype, grad_dtype(q.logical.dtype)));
        if (forward && c.local.params.contains("B")) p.compute.merge(cuda(checked_mul(count, q.size(mesh))));
        if (!forward && has(need, "B")) {
            const Int bias = checked_mul(count, q.local(mesh).back());
            p.compute.merge(cuda(std::max<Int>(0, checked_mul(count, q.size(mesh)) - bias)));
        }
        return p;
    }
};

struct MatMul final : Op {
    LogicalResult infer(const InferContext& c) const override {
        const auto& z = c.inputs.at("Z");
        CM_CHECK(floating(c.x().dtype) && floating(z.dtype), "MatMul requires floating point inputs");
        CM_CHECK(z.shape.size() == 2 && c.x().width() == z.shape.at(0), "contraction dimension mismatch");
        LogicalResult r;
        r.outputs["Y"] = c.x().width(z.width());
        return r;
    }

    BackwardResult backward(const BackwardContext& c) const override {
        BackwardResult phases;
        if (has(c.need, "X")) phases.push_back({"GradX", {"dY", "Z"}, {"dX"}});
        if (has(c.need, "Z")) phases.push_back({"GradZ", {"dY", "X"}, {"dZ"}});
        return phases;
    }

    PartitionResult partition(const PartitionContext& c) const override {
        const auto& z = c.inputs.at("Z");
        CM_REQUIRE(PartitionError, z.layout.empty() && c.x().local(c.mesh).back() == z.local(c.mesh).front(),
                   "MatMul needs complete K and replicated RHS");
        auto r = Op::partition(c);
        for (const auto& [group, placement] : c.x().layout) r.grad_layout["Z"][group] = "P";
        return r;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        const auto& x = c.op.x();
        const auto& z = c.op.inputs.at("Z").logical;
        const auto dy = grad_dtype(c.local.outputs.at("Y").logical.dtype);
        p.compute = tc(prod({2, x.size(c.op.mesh), z.width()}), p.name == "Forward" ? x.logical.dtype : dy,
                       p.name == "GradZ" ? x.logical.dtype : z.dtype);
        return p;
    }
};

}  // namespace

std::shared_ptr<Op> contraction_op(const std::string& name) {
    if (name == "Linear" || name == "UpProj" || name == "DownProj" || name == "OutProj" ||
        name == "LMHead" || name == "PatchConv" || name == "MergeConv")
        return std::make_shared<Linear>();
    if (name == "QKV") return std::make_shared<QKV>();
    if (name == "MatMul") return std::make_shared<MatMul>();
    return nullptr;
}

}  // namespace costmodel::flow
