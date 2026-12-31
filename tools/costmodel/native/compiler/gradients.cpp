#include "compiler/passes.hpp"

namespace costmodel::flow {
namespace {

LocalTensorSpec gradient(LocalTensorSpec spec) {
    auto& dtype = spec.logical.dtype;
    if (dtype == "fp4" || dtype == "fp8") dtype = "bf16";
    std::erase_if(spec.layout, [](const auto& p) { return p.second == "P"; });
    return spec;
}

struct Contributions {
    std::vector<LocalId> refs;
    // The first contributing operand fixes the stable order of independent reductions.
    const Names* groups = nullptr;
};

class GradientBinding {
    DistributedIRBuilder& builder;
    Weights& weights;
    std::vector<Contributions> incoming;

    LocalId merge(LocalId target) {
        const auto& refs = incoming.at(target.index).refs;
        CM_CHECK(!refs.empty(), "no gradient source for ", builder.value(target).name);
        if (refs.size() == 1) return refs.front();
        const auto& spec = builder.value(refs.front()).spec;
        for (auto ref : refs) {
            CM_CHECK(builder.value(ref).spec == spec, "contributions for ", builder.value(target).name,
                     " disagree, missing explicit reduction");
        }
        auto result = builder.new_gradient(target, spec);
        builder.sum(target, refs, result);
        return result;
    }

    LocalId return_to_owner(LocalId owner, LocalId grad) {
        auto stage = builder.value(owner).spec.stage;
        if (stage == builder.value(grad).spec.stage) return grad;
        auto spec = builder.value(grad).spec;
        spec.stage = stage;
        auto received = builder.new_gradient(owner, std::move(spec));
        Phase send{"ReturnGrad." + builder.value(grad).name, {"Grad"}, {"Received"}};
        send.comm = {"SendRecv", "pp", builder.value(grad).bytes};
        builder.emit(owner, send, {{"Grad", grad}, {"Received", received}}, Period::Wgrad);
        return received;
    }

    LocalId contribute(const Node& op, const PartitionResult& local, const std::string& port) {
        const bool weight = op.params.contains(port);
        auto target = builder.lookup(weight ? op.params.at(port) : op.inputs.at(port));
        auto& parts = incoming.at(target.index);
        LocalTensorSpec spec;
        if (weight) {
            spec = local.params.at(port);
            spec.logical.dtype = "fp32";
            const auto& groups = local.grad_groups.at(port);
            if (!parts.groups) parts.groups = &groups;
            for (const auto& group : groups) spec.layout[group] = "P";
        } else {
            spec = gradient(builder.value(target).spec);
            if (local.grad_layout.contains(port)) spec.layout = local.grad_layout.at(port);
        }
        auto ref = builder.new_gradient(target, std::move(spec));
        parts.refs.push_back(ref);
        return ref;
    }

    void backward(NodeId id, const Plan& plan) {
        const auto& ir = builder.graph();
        const auto& op = ir.model->nodes.at(id.index);
        const auto& node = ir.nodes.at(id.index);
        auto refs = builder.replayed_ports(id);
        for (const auto& symbol : op.dy) {
            LocalId out = node.ports.at(symbol.substr(1));
            auto grad = merge(out);
            builder.gradient(out, grad);
            refs[symbol] = grad;
            if (op.schema->reverse.empty()) {
                CM_CHECK(ir.value(grad).spec == gradient(ir.value(out).spec), "gradient layout mismatch at ",
                         symbol, ", declare g/CopyTP");
            }
        }
        if (!op.schema->reverse.empty()) {
            // A boundary's physical transpose depends on the merged incoming gradient.
            auto x = node.ports.at("X");
            auto [dx, phase] = transpose(*op.schema, plan.local.communication, gradient(ir.value(x).spec),
                                         ir.value(refs.at("dY")).spec, ir.mesh, plan.backward.at(0));
            auto ref = builder.new_gradient(x, std::move(dx));
            refs["dX"] = ref;
            incoming.at(x.index).refs.push_back(ref);
            builder.emit(id, phase, refs, Period::Backward);
        } else {
            for (const auto& port : op.need) refs["d" + port] = contribute(op, plan.local, port);
            for (const auto& phase : plan.backward) {
                weights.bind_reads(id, node.stage, phase, refs, Period::Backward);
                builder.emit(id, phase, refs, Period::Backward);
            }
        }
        for (const auto& port : op.need) {
            CM_CHECK(ir.value(refs.at("d" + port)).storage, "missing gradient write for ", port);
        }
    }

public:
    GradientBinding(DistributedIRBuilder& b, Weights& w)
        : builder(b), weights(w), incoming(b.graph().values.size()) {}

    void run(const Plans& plans) {
        const auto& model = *builder.graph().model;
        for (const auto& key : model.seeds) {
            auto out = builder.lookup(key);
            auto seed = builder.new_gradient(out, gradient(builder.value(out).spec), true);
            incoming.at(out.index).refs.push_back(seed);
        }
        for (size_t i = plans.size(); i-- > 0;) {
            const auto& op = model.nodes.at(i);
            if (op.need.empty()) continue;
            try {
                backward(NodeId{i}, *plans.at(i));
            } catch (const Error& err) {
                CM_THROW(Error, op.path, ":", op.line, " (", op.op, "): ", err.what());
            }
        }
        for (const auto& key : model.inputs) {
            auto input = builder.lookup(key);
            if (incoming.at(input.index).refs.empty()) continue;
            auto grad = merge(input);
            CM_CHECK(builder.value(grad).spec == gradient(builder.value(input).spec), key,
                     ": unresolved input gradient, declare g or CopyTP");
            builder.gradient(input, grad);
        }
        for (const auto& key : model.owners) {
            auto owner = builder.lookup(key);
            auto& parts = incoming.at(owner.index);
            if (parts.refs.empty()) continue;
            for (auto& grad : parts.refs) grad = return_to_owner(owner, grad);
            CM_CHECK(parts.groups, "missing gradient groups for ", key);
            auto grad = weights.synchronize(owner, merge(owner), *parts.groups);
            builder.gradient(owner, grad);
        }
    }
};

} // namespace

void bind_gradients(DistributedIRBuilder& builder, Weights& weights, const Plans& plans) {
    GradientBinding(builder, weights).run(plans);
}

} // namespace costmodel::flow
