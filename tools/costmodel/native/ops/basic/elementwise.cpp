#include "ops/basic/elementwise.hpp"

#include "ops/basic/families.hpp"

namespace costmodel::flow {

BackwardResult Elementwise::backward(const BackwardContext&) const {
    return {{"Backward", {"X", "dY"}, {"dX"}}};
}

WorkProfile Elementwise::workload(const WorkloadContext& c) const {
    auto p = c.phase;
    if (p.aliases.empty()) {
        const auto work = checked_mul(factor, c.op.x().size(c.op.mesh));
        if (p.name == "Backward") p.estimate = "elementwise derivative coefficient";
        p.compute = cuda(p.name == "Forward" ? work : checked_mul(2, work));
    }
    return p;
}

namespace {

struct Add final : Elementwise {
    LogicalResult infer(const InferContext& c) const override {
        check_aligned(c, "Z");
        return Op::infer(c);
    }

    BackwardResult backward(const BackwardContext& c) const override {
        Phase p{"Backward"};
        for (const auto& key : c.need) p.aliases["d" + key] = {"dY"};
        return {std::move(p)};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        check_aligned(c, "Z");
        return Op::partition(c);
    }
};

struct Mul final : Elementwise {
    LogicalResult infer(const InferContext& c) const override {
        const auto& z = c.inputs.at("Z");
        CM_CHECK((floating(c.x().dtype) && floating(z.dtype)) ||
                     (c.x().dtype == z.dtype && c.x().dtype != "bool"),
                 "Mul needs compatible numeric operands");
        CM_CHECK(same_prefix(c.x(), z) && (z.width() == 1 || z.width() == c.x().width()),
                 "broadcast mismatch");
        return Op::infer(c);
    }

    BackwardResult backward(const BackwardContext& c) const override {
        Phase p{"Backward", {"dY"}, accesses(gradients(c.need))};
        if (has(c.need, "X")) p.reads.emplace_back("Z");
        if (has(c.need, "Z")) p.reads.emplace_back("X");
        return {std::move(p)};
    }

    PartitionResult partition(const PartitionContext& c) const override {
        auto r = Op::partition(c);
        const auto& x = c.x();
        const auto& z = c.inputs.at("Z");
        if (z.logical.width() == x.logical.width()) {
            check_aligned(c, "Z");
            return r;
        }
        auto gradient = z.layout;
        for (const auto& [group, placement] : x.layout) {
            if (placement == "S-1") {
                CM_REQUIRE(PartitionError, z.at(group) == "R", "broadcast expected R");
                gradient[group] = "P";
            } else {
                CM_REQUIRE(PartitionError, z.at(group) == placement, "incompatible broadcast");
            }
        }
        for (const auto& [group, placement] : z.layout)
            CM_REQUIRE(PartitionError, x.layout.contains(group), "incompatible broadcast");
        if (gradient != z.layout) r.grad_layout["Z"] = std::move(gradient);
        return r;
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        if (c.phase.name == "Forward") {
            if (floating(c.op.x().logical.dtype)) return Elementwise::workload(c);
            auto p = c.phase;
            p.compute = cuda(c.op.x().size(c.op.mesh), c.op.x().logical.dtype);
            return p;
        }
        auto p = c.phase;
        const auto elements = c.op.x().size(c.op.mesh);
        Int work = checked_mul(elements, c.op.op.need.size());
        if (elements && has(c.op.op.need, "Z"))
            work = checked_add(work, elements) - c.op.inputs.at("Z").size(c.op.mesh);
        p.compute = cuda(work);
        return p;
    }
};

struct Sigmoid final : Elementwise {
    LogicalResult infer(const InferContext& c) const override {
        CM_CHECK(floating(c.x().dtype), "expected floating point activation");
        return Op::infer(c);
    }

    BackwardResult backward(const BackwardContext& c) const override {
        const auto source = c.op.schema.implementation == "SiLU" ? "X" : "Y";
        return {{"Backward", {source, "dY"}, {"dX"}}};
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        const Int elements = c.op.x().size(c.op.mesh);
        const auto& logical = c.op.op;
        const bool silu_grad = p.name == "Backward" && logical.op.schema.implementation == "SiLU";
        const Int exp = p.name == "Forward" || silu_grad ? elements : 0;
        p.compute = cuda(checked_mul(silu_grad ? 8 : 3, elements), "fp32", {{"Exp", exp}});
        return p;
    }
};

struct Scale final : Elementwise {
    BackwardResult backward(const BackwardContext&) const override {
        return {{"Backward", {"dY"}, {"dX"}}};
    }

    WorkProfile workload(const WorkloadContext& c) const override {
        auto p = c.phase;
        p.compute = cuda(c.op.x().size(c.op.mesh));
        return p;
    }
};

}  // namespace

std::shared_ptr<Op> elementwise_op(const std::string& name) {
    if (name == "Add") return std::make_shared<Add>();
    if (name == "Mul") return std::make_shared<Mul>();
    if (name == "SiLU" || name == "Sigmoid") return std::make_shared<Sigmoid>();
    if (name == "Scale") return std::make_shared<Scale>();
    if (name == "GELU") return std::make_shared<Elementwise>(8);
    if (name == "Clamp") return std::make_shared<Elementwise>();
    return nullptr;
}

}  // namespace costmodel::flow
