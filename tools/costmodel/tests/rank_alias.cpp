#include "rank/builder.hpp"

using namespace costmodel;

namespace {

struct GatherWithView : flow::Op {
    explicit GatherWithView(flow::Int parts) : parts(parts) {}
    flow::Int parts;

    flow::LogicalResult infer(const flow::InferContext& c) const override {
        flow::LogicalResult r;
        r.outputs = {{"Y", c.x()}, {"Side", c.x()}};
        r.forward.reads = {"X"};
        r.forward.writes = {"Y"};
        r.forward.aliases["Side"] = {"X"};
        return r;
    }

    flow::PartitionResult partition(const flow::PartitionContext& c) const override {
        auto r = Op::partition(c);
        r.outputs.at("Y") = r.outputs.at("Y").place("tp", "R");
        r.communication = "AllGather";
        return r;
    }

    flow::Phase workload(const flow::WorkloadContext& c) const override {
        auto p = c.phase;
        const auto& y = c.local.outputs.at("Y");
        auto bytes = flow::nbytes(y.size(c.op.mesh), y.logical.dtype);
        p.comm = {"AllGather", "tp", flow::divide(bytes, parts), parts};
        return p;
    }
};

void check(flow::Int parts) {
    const auto program = flow::Json::parse(R"({
        "entry":"Net","inputs":["@x"],"exports":["y","z"],"outputs":{"y":"Net/g:0","z":"Net/z:0"},
        "records":{},"communications":[],
        "flows":{"Net":{"layer":"Net","flow":"Net","inputs":["@x"],"outputs":["Net/g:0","Net/z:0"],"wires":{}}},
        "operators":[
            {"path":"Net/l","line":1,"op":"Linear","args":{"out":8,"tp":"column"},"inputs":["@x"]},
            {"path":"Net/g","line":2,"op":"GatherWithView","args":{},"inputs":["Net/l:0"]},
            {"path":"Net/z","line":3,"op":"SiLU","args":{},"inputs":["Net/g:1"]}
        ]})");
    flow::Registry registry;
    registry.add({.name = "GatherWithView", .outputs = {"Y", "Side"}, .group = "tp",
                  .collective_forward = {"AllGather"}}, std::make_shared<GatherWithView>(parts));
    Workload workload;
    workload.microbatches = {{{2}, 2, {{"x", {{"shape", {1, 2, 8}}}}}}};
    auto models = flow::ModelIRBuilder(registry).build_many(
        program, workload.logical_inputs(), flow::GradientTargets{flow::Names{}}, flow::Json::object());
    ParallelCandidate candidate{"test", flow::Mesh({{"tp", 2}}), {"a", "b"}, {}, {0}};
    auto machine = std::make_shared<HardwareModel>();
    for (auto id : {"a", "b"})
        machine->devices.push_back({id, {}, 1024, 1, {{"TensorCore.bf16xbf16.fp32", 16},
                                                       {"CUDA.fp32", 4}, {"Special.Exp.fp32", 4}}, 4});
    machine->links = {{"a", "b", "forward", 8, 4}, {"b", "a", "reply", 8, 4}};
    for (bool cache : {false, true}) {
        models.cache = cache;
        RequestContext ctx;
        ctx.hardware = index_hardware(machine);
        auto q = derive(ctx, models, workload, candidate);
        for (Index rank = 0; rank < 2; ++rank) {
            std::vector<Index> publications;
            Index origin = rank::absent, consumer = rank::absent;
            for (Index i = 0; i < q->phases.size(); ++i) {
                const auto& phase = q->phases[i];
                if (phase.rank != rank) continue;
                const auto& name = q->identities[phase.instance];
                if (name.find("Net/l") != std::string::npos) origin = i;
                if (name.find("Net/z") != std::string::npos) consumer = i;
                if (name.ends_with("#writeback")) publications.push_back(i);
            }
            CM_CHECK(publications.size() == Index(parts));
            const auto& read = q->phases.at(consumer);
            const auto& source = q->phases.at(origin).writes.at(0);
            CM_CHECK(read.reads.size() == 1 && read.reads[0].allocation == source.allocation &&
                     read.reads[0].version == source.version && read.reads[0].value != source.value &&
                     read.reads[0].bytes == 16);
            for (auto id : publications) {
                const auto& write = q->phases[id];
                CM_CHECK(write.writes.size() == 1 && write.writes[0].allocation != source.allocation);
                CM_CHECK(std::ranges::find(read.predecessors, id) != read.predecessors.end());
            }
        }
    }
}

} // namespace

int main() {
    check(1);
    check(2);
}
