#pragma once

#include <functional>

#include "ops/schema.hpp"
#include "parallel/mesh.hpp"

namespace costmodel::flow {

struct Access {
    std::string ref;
    Int count;
    std::optional<Int> elements;
    std::string region;
    Access(std::string ref, Int count = 1, std::optional<Int> elements = {}, std::string region = "full")
        : ref(std::move(ref)), count(count), elements(elements), region(std::move(region)) {}
    Access(const char* ref) : Access(std::string(ref)) {}
    bool operator==(const Access&) const = default;
};

struct View {
    std::string source;
    Int offset = 0;
    Shape strides;
    bool operator==(const View&) const = default;
};
struct Transfer {
    std::string kind, group;
    Int bytes = 0, count = 1;
    bool operator==(const Transfer&) const = default;
};

struct Phase {
    std::string name;
    std::vector<Access> reads, writes;
    Compute compute;
    Ports<View> aliases;
    Int workspace = 0;
    std::string estimate;
    Transfer comm;
    std::shared_ptr<const Layout> pre_gather_layout;
    bool operator==(const Phase&) const = default;
};

std::vector<Access> accesses(const Names&);
Names gradients(const Names&);
Compute cuda(Int n, std::string dtype = "fp32", Compute special = {});
Compute tc(Int n, std::string x = "bf16", std::string w = "bf16");
Compute combine(Compute, const Compute&);

struct InferContext {
    const Schema& schema;
    const Json& args;
    const Ports<TensorSpec>& inputs;
    std::shared_ptr<const Schema> definition; // Optional owner for retaining adapters.
    const TensorSpec& x() const {
        CM_CHECK(!inputs.empty(), "missing input");
        return inputs.begin()->second;
    }
    Names data_inputs() const;
};
struct LogicalResult {
    Ports<TensorSpec> outputs, params, aux;
    Ports<Names> routes;
    Phase forward{"Forward"};
    bool operator==(const LogicalResult&) const = default;
};
struct BackwardContext {
    const InferContext& op;
    const LogicalResult& logical;
    const Names& need;
    const Names& dy;
    std::shared_ptr<const LogicalResult> result;
};
using BackwardResult = std::vector<Phase>;

struct PartitionContext {
    const BackwardContext& op;
    const Mesh& mesh;
    const Ports<LocalTensorSpec>& inputs;
    const LocalTensorSpec& x() const {
        CM_CHECK(!inputs.empty(), "missing input");
        return inputs.begin()->second;
    }
};
struct PartitionResult {
    Ports<LocalTensorSpec> outputs, params, aux;
    Ports<Layout> grad_layout;
    Ports<Names> grad_groups;
    std::string communication;
};
struct WorkloadContext {
    const PartitionContext& op;
    const PartitionResult& local;
    const Phase& phase;
    const InferContext& logical_op() const { return op.op.op; }
};
using WorkProfile = Phase;

// An internal cost component describes capabilities, never a graph edge.
struct Component {
    std::string capability;
    Json parameters;
};
using Composition = std::vector<Component>;

struct Op {
    virtual ~Op() = default;
    // The registered adapter may delegate individual methods to this implementation.
    virtual const Op& native_rule() const { return *this; }
    virtual LogicalResult infer(const InferContext&) const;
    virtual BackwardResult backward(const BackwardContext&) const;
    virtual PartitionResult partition(const PartitionContext&) const;
    virtual WorkProfile workload(const WorkloadContext&) const;
    // An adapter can retain one owning context for all phases of this invocation.
    using Profiler = std::function<WorkProfile(const Phase&)>;
    virtual Profiler bind_workload(const PartitionContext&, const PartitionResult&) const { return {}; }
};

struct Linear : Op {
    LogicalResult infer(const InferContext&) const override;
    BackwardResult backward(const BackwardContext&) const override;
    PartitionResult partition(const PartitionContext&) const override;
    WorkProfile workload(const WorkloadContext&) const override;
};

std::shared_ptr<Op> basic_op(const std::string& name);
std::shared_ptr<Op> backbone_op(const std::string& name);
std::shared_ptr<Op> boundary_op();
std::pair<LocalTensorSpec, Phase> transpose(const Schema&, const std::string& kind, const LocalTensorSpec& x,
                                            const LocalTensorSpec& grad, const Mesh&, const Phase&);

} // namespace costmodel::flow
