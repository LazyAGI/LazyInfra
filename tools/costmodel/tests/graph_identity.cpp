#include "predict.hpp"
#include "common/value_identity.hpp"

using namespace costmodel;

struct AliasingCompiler final : DistributedCompiler {
    Graph compile(const flow::ModelSet& graphs, std::shared_ptr<const Workload> workload,
                  std::shared_ptr<const HardwareModel> hardware, const ParallelCandidate& candidate,
                  Graph previous) const override {
        auto aliases = graphs;
        for (auto& model : aliases.models) model = flow::Model(model, model.get());
        return DistributedCompiler::compile(aliases, {workload, workload.get()}, {hardware, hardware.get()},
                                            candidate, std::move(previous));
    }
};

int main() {
    Graph graph;
    std::weak_ptr<const HardwareModel> device;
    std::weak_ptr<const Workload> load;
    std::weak_ptr<const flow::ModelIR> model;
    {
        PredictRequest request;
        request.program = flow::Json::parse(R"({
            "entry":"Layer", "inputs":["@x"], "exports":["y"], "outputs":{"y":"Layer/a:0"},
            "records":{}, "communications":[],
            "flows":{"Layer":{"layer":"Layer","flow":"Layer","inputs":["@x"],"outputs":["Layer/a:0"],"wires":{}}},
            "operators":[{"path":"Layer/a","line":1,"op":"Linear","args":{"out":4},"inputs":["@x"]}]
        })");
        auto hardware = std::make_shared<HardwareModel>();
        hardware->devices.push_back({"mock"});
        request.hardware = hardware;
        auto workload = std::make_shared<Workload>();
        workload->microbatches.push_back({{2}, 2, {{"x", {{"shape", {1, 2, 4}}}}}});
        request.workload = workload;
        request.search_space.push_back({"single", flow::Mesh{}});
        request.strategies.push_back(std::make_shared<MockStrategy>("single"));
        auto driver = CostModel::mock();
        driver.compiler = std::make_shared<AliasingCompiler>();
        auto prediction = driver.predict(request);
        graph = prediction.graphs.at(0);
        device = request.hardware;
        load = request.workload;
        model = prediction.models.at(0);
    }
    CM_CHECK(original(graph->hardware, device.lock()));
    CM_CHECK(original(graph->workload, load.lock()));
    CM_CHECK(original(graph->static_ir, graph->partitions.at(0)));
    CM_CHECK(original(graph->static_ir->model, model.lock()));
}
