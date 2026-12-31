#include "compiler/compiler.hpp"

using namespace costmodel::flow;

int main() {
    int a = 7;
    CM_CHECK_EQ(++a, 8);
    CM_CHECK_EQ(a, 8);
    Registry registry;
    ModelIRBuilder builder(registry);
    auto program = Json::parse(R"({
        "entry":"Layer", "inputs":["@x"], "exports":["y"], "outputs":{"y":"Layer/b:0"},
        "records":{}, "communications":[],
        "flows":{"Layer":{"layer":"Layer","flow":"Layer","inputs":["@x"],"outputs":["Layer/b:0"],"wires":{}}},
        "operators":[
            {"path":"Layer/a","line":1,"op":"Linear","args":{"out":8},"inputs":["@x"]},
            {"path":"Layer/b","line":2,"op":"Linear","args":{"out":8},"inputs":["Layer/a:0"]}
        ]})");
    auto graph =
        builder.build(program, {{"x", {{"shape", {1, 4, 8}}}}}, GradientTargets{std::nullopt, {"x"}});
    CM_CHECK_EQ(graph->nodes.size(), 2);
    CM_CHECK_EQ(graph->stats.infer.calls, 1);
    CM_CHECK_EQ(graph->stats.backward.calls, 1);
    CM_CHECK_EQ(graph->stats.workload.calls, 0);
    CM_CHECK(graph->nodes[0].logical == graph->nodes[1].logical);
    CM_CHECK(graph->nodes[0].weights != graph->nodes[1].weights);
    const auto restored = builder.load(graph->portable());
    CM_CHECK_EQ(restored->stats.infer.calls + restored->stats.backward.calls, 0);
    auto ir = distribute(graph, Mesh{}, Json::object());
    CM_CHECK_EQ(ir->stats.infer.calls + ir->stats.backward.calls, 0);
    CM_CHECK_EQ(ir->stats.partition.calls, 1);
    CM_CHECK_EQ(ir->stats.workload.calls, 3);
    CM_CHECK_EQ(ir->summary().at("compute").at("TensorCore.bf16xbf16.fp32"), 3072);
    CM_CHECK_EQ(ir->portable(), distribute(restored, Mesh{}, Json::object(), false)->portable());
    CM_CHECK_EQ(ir->stats.workload.callbacks, 0);
    auto independent = builder.load(graph->portable(), {}, false);
    CM_CHECK(independent->nodes[0].logical != independent->nodes[1].logical);
    auto compiled = distribute(independent, Mesh{}, Json::object());
    CM_CHECK_EQ(compiled->stats.partition.calls, 1);
    CM_CHECK_EQ(compiled->stats.workload.calls, 3);
    CM_CHECK(*compiled == *ir);
    CM_CHECK_EQ(compiled->section("phases"), ir->portable().at("phases"));
}
