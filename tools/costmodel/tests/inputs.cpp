#include "common/inputs.hpp"

#include <string_view>

using namespace costmodel;

namespace {

void rejects(auto action, const std::string& diagnostic) {
    try {
        action();
    } catch (const flow::Error& error) {
        CM_CHECK(std::string_view(error.what()).find(diagnostic) != std::string_view::npos, error.what());
        return;
    }
    CM_CHECK(false, "expected input error containing ", diagnostic);
}

void malformed_specs() {
    using flow::Json;
    const Microbatch valid{{1}, 1, {{"source", {{"shape", {1, 2, 4}}}}}};
    Workload workload{"diagnostic", {valid, valid}};
    for (const auto& bad : {Json::object(), Json{{"shape", {1, "S", 4}}},
                            Json{{"shape", {1, 2, 4}}, {"dtype", true}}}) {
        workload.microbatches[1].inputs["source"] = bad;
        rejects([&] { validate_inputs(workload); }, "microbatch 1");
        rejects([&] { validate_inputs(workload); }, "source");
    }
    workload.microbatches[1] = valid;
    CM_CHECK_EQ(validate_inputs(workload).tokens_per_step, 2);
}

void model_capacity() {
    const auto program = flow::Json::parse(R"({
        "entry":"Net", "inputs":["@x"], "exports":["y"], "outputs":{"y":"Net/out:0"},
        "records":{}, "communications":[],
        "flows":{"Net":{"layer":"Net","inputs":["@x"],"outputs":["Net/out:0"],"wires":{}}},
        "operators":[
            {"path":"Net/copy","line":1,"op":"CopyTP","args":{},"inputs":["@x"]},
            {"path":"Net/out","line":2,"op":"PatchConv","args":{"out":4},"inputs":["Net/copy:0"]}
        ]})");
    flow::Registry registry;
    Microbatch batch{{1, 1}, 2, {{"x", {{"shape", {"B", 4}}}}}, {{"B", 2}}};
    auto workload = std::make_shared<Workload>("input", std::vector{batch});
    PredictRequest request{program};
    request.workload = workload;
    RequestContext context;
    prepare_models(request, registry, context);
    CM_CHECK_EQ(context.inputs.tokens_per_step, 2);
    batch.sequence_lengths = {4, 4};
    batch.effective_tokens = 8;
    auto invalid = validate_inputs({"input", {batch}});
    rejects([&] { match_inputs(invalid, context.models); }, "microbatch 0");
    match_inputs(context.inputs, context.models);
}

void registry_compatibility() {
    const auto program = flow::Json::parse(R"({
        "entry":"Net", "inputs":["@x","@guide"], "exports":["y"], "outputs":{"y":"Net/map:0"},
        "records":{}, "communications":[],
        "flows":{"Net":{"layer":"Net","inputs":["@x","@guide"],"outputs":["Net/map:0"],"wires":{}}},
        "operators":[{"path":"Net/map","line":1,"op":"Blend","args":{"gain":1},"inputs":["@x","@guide"]}]
    })");
    auto batch = [](int length) {
        flow::Json spec = {{"shape", {1, length, 4}}};
        return Microbatch{{1}, 1, {{"x", spec}, {"guide", spec}}};
    };
    Workload work{"blend", {batch(2), batch(3)}};
    const auto inputs = validate_inputs(work);
    const flow::GradientTargets goals{flow::Names{}};
    auto rule = std::make_shared<flow::Op>();
    flow::Schema schema{.name = "Blend", .options = {{"gain", 1}}, .inputs = {"X", "Guide"}};
    flow::Registry registry;
    registry.add(schema, rule);
    flow::ModelIRBuilder builder(registry);
    const auto first = builder.build(program, inputs.logical[0].inputs, goals);
    auto second = [&](const flow::Schema& s, std::shared_ptr<flow::Op> impl) {
        flow::Registry other;
        other.add(s, std::move(impl));
        return flow::ModelIRBuilder(other).build(program, inputs.logical[1].inputs, goals);
    };
    const auto compatible = second(schema, rule);
    match_inputs(inputs, {{first, compatible}, {0, 1}, true});
    auto check = [&](const flow::Model& other) {
        rejects([&] { match_inputs(inputs, {{first, other}, {0, 1}, false}); }, "different ModelIR");
        rejects([&] { builder.build_many(program, {inputs.logical[1]}, goals,
                                         flow::Json::object(), {other}); }, "incompatible rule");
    };
    check(second(schema, std::make_shared<flow::Op>()));
    auto metadata = schema;
    metadata.metadata = {1};
    auto reduced = second(metadata, rule);
    CM_CHECK_EQ(compatible->nodes[0].forward.reads.size(), 2);
    CM_CHECK_EQ(reduced->nodes[0].forward.reads.size(), 1);
    check(reduced);
    schema.options["gain"] = 1.0;
    check(second(schema, rule));
}

} // namespace

int main() {
    malformed_specs();
    model_capacity();
    registry_compatibility();
}
