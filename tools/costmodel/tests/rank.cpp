#include "rank/builder.hpp"

using namespace costmodel;

namespace {

const auto program = flow::Json::parse(R"({
    "entry":"Net","inputs":["@x"],"exports":["a","b"],"outputs":{"a":"Net/a:0","b":"Net/b:0"},
    "records":{},"communications":[],
    "flows":{"Net":{"layer":"Net","flow":"Net","inputs":["@x"],"outputs":["Net/a:0","Net/b:0"],"wires":{}}},
    "operators":[
        {"path":"Net/u","line":1,"op":"Linear","args":{"out":8,"tp":"column"},"inputs":["@x"]},
        {"path":"Net/a","line":2,"op":"AllGather","args":{"axis":"feature"},"inputs":["Net/u:0"]},
        {"path":"Net/v","line":3,"op":"Linear","args":{"out":8,"tp":"column"},"inputs":["@x"]},
        {"path":"Net/b","line":4,"op":"AllGather","args":{"axis":"feature"},"inputs":["Net/v:0"]}
    ]})");

struct Fixture {
    flow::Registry registry;
    std::shared_ptr<Workload> work = std::make_shared<Workload>();
    std::shared_ptr<HardwareModel> machine = std::make_shared<HardwareModel>();
    ParallelCandidate candidate{"test", flow::Mesh({{"tp", 2}}), {"a", "b"}, {}, {0, 0}};

    Fixture() {
        work->microbatches.assign(2, {{2}, 2, {{"x", {{"shape", {1, 2, 8}}}}}});
        for (auto id : {"a", "b"})
            machine->devices.push_back({id, {}, 1024, 1, {{"TensorCore.bf16xbf16.fp32", 16}}, 4});
        machine->links = {{"a", "b", "fast", 8, 4}, {"a", "b", "direct", 4, 0}, {"b", "a", "reply", 5, 0}};
    }

    flow::ModelSet build(const flow::Json& definition) {
        return flow::ModelIRBuilder(registry).build_many(
            definition, work->logical_inputs(), flow::GradientTargets{flow::Names{}}, flow::Json::object());
    }
};

void prices() {
    Fixture f;
    auto models = f.build(program);
    Needs reference;
    for (bool cache : {false, true}) {
        models.cache = cache;
        for (auto rate : {16, 4}) {
            auto h = std::make_shared<HardwareModel>(*f.machine);
            h->devices.back().ops_per_ns.begin()->second = rate;
            RequestContext ctx;
            Offers frame;
            ctx.offers = &frame;
            ctx.workers = 2;
            auto g = compile_rank(ctx, models, f.work, h, f.candidate);
            auto q = matched(ctx, models, *f.work, f.candidate);
            CM_CHECK(q && q->ranks.size() == 2 && q->messages.size() == 8);
            for (auto& r : q->ranks)
                CM_CHECK(r.W == 128 && r.N == 64 && r.U == 48 && r.hbm == 640 &&
                         r.compute.at("TensorCore.bf16xbf16.fp32") == 512);
            if (!reference) reference = q;
            CM_CHECK(same_requirements(*reference, *q));
            CM_CHECK_EQ(ctx.report.calls.at("pattern.Linear"), cache ? 1 : 8);
            CM_CHECK_EQ(ctx.report.calls.at("price.Linear"), cache ? (rate == 16 ? 1 : 2) : 8);
            CM_CHECK_EQ(ctx.report.cache_hits["pattern.Linear"], cache ? 7 : 0);
            CM_CHECK_EQ(ctx.report.cache_hits["price.Linear"], cache ? (rate == 16 ? 7 : 6) : 0);
            verify_rank(ctx, models, *f.work, f.candidate, g, reference);

            auto stale = std::make_shared<DistributedIR>(*g);
            stale->phases.at(2).reads.at(0).version++;
            bool rejected = false;
            try {
                verify_rank(ctx, models, *f.work, f.candidate, stale, q);
            } catch (const flow::Error&) {
                rejected = true;
            }
            CM_CHECK(rejected);
            ctx.workers = 1;
            auto repeated = compile_rank(ctx, models, f.work, h, f.candidate, g);
            CM_CHECK(repeated.get() != g.get() && repeated->phases.data() != g->phases.data());
            verify_rank(ctx, models, *f.work, f.candidate, repeated, reference);
            for (size_t i = 0; i < g->phases.size(); ++i) {
                CM_CHECK(g->phases[i].profile == repeated->phases[i].profile);
                CM_CHECK(g->phases[i].resources == repeated->phases[i].resources);
            }
            CM_CHECK_EQ(ctx.report.calls.at("partition"), cache ? 1 : 2);
            CM_CHECK_EQ(ctx.report.calls.at("price.Linear"), cache ? (rate == 16 ? 1 : 2) : 16);
        }
    }
    RequestContext ctx;
    ctx.hardware = index_hardware(f.machine);
    ctx.constraints = SearchConstraints{{}, {}, Exact(1) / 3, 10};
    auto q = derive(ctx, models, *f.work, f.candidate);
    CM_CHECK_EQ(q->ranks.front().B, 32);
    f.candidate.estimated_bytes_by_rank = {208, 208};
    auto g = compile_rank(ctx, models, f.work, f.machine, f.candidate);
    CM_CHECK_EQ(g->ranks.front().capacity_bytes, 992);
    CM_CHECK_EQ(route(ctx, "a", "b", 16)->resource_id, "direct");
    CM_CHECK_EQ(route(ctx, "a", "b", 32)->resource_id, "direct");
    CM_CHECK_EQ(route(ctx, "a", "b", 64)->resource_id, "fast");
}

struct Varying : flow::Linear {
    int mode = 0;
    mutable size_t calls = 0;
    flow::Phase workload(const flow::WorkloadContext& c) const override {
        ++calls;
        if (mode < 0) throw flow::PartitionError("indivisible");
        auto p = Linear::workload(c);
        p.workspace = mode;
        return p;
    }
};

void callbacks() {
    Fixture f;
    f.work->microbatches.resize(1);
    f.candidate.replica_by_microbatch.resize(1);
    auto custom = std::make_shared<Varying>();
    auto schema = *f.registry.lookup("Linear").schema;
    schema.name = "Instrumented";
    f.registry.add(schema, custom, flow::Workload);
    auto source = program;
    source["operators"][0]["op"] = "Instrumented";
    auto models = f.build(source);
    f.machine->links.pop_back();
    for (bool cache : {false, true}) {
        models.cache = cache;
        for (int start : {0, -1}) {
            RequestContext ctx;
            auto attempt = [&](int mode) {
                custom->mode = mode;
                auto before = custom->calls;
                try {
                    compile_rank(ctx, models, f.work, f.machine, f.candidate);
                } catch (const CandidateRejected& e) {
                    CM_CHECK(custom->calls == before + 1 && e.attempts.size() == 1,
                             "custom calls ", custom->calls - before, " attempts ", e.attempts.size(),
                             " ", e.what());
                    return true;
                } catch (const flow::Error& e) {
                    CM_CHECK(custom->calls == before + 1 && std::string(e.what()).find("changed") != std::string::npos);
                    return false;
                }
                CM_THROW(flow::Error, "graph passed with a missing route");
            };
            CM_CHECK(attempt(start));
            f.candidate.candidate_id += "x";
            CM_CHECK(attempt(start));
            CM_CHECK(!attempt(start == 0 ? -1 : 0));
            CM_CHECK(!attempt(64));
            CM_CHECK_EQ(ctx.report.calls.at("partition"), 4);
        }
    }
}

void spans() {
    flow::LocalValue v;
    v.local = {8192, 8192};
    v.strides = {1, 8192};
    v.elements = flow::prod(v.local);
    auto spans = rank::full_spans(v, 0, false);
    CM_CHECK(spans.size() == 1 && spans.front().lo == 0 && spans.front().hi == (1ULL << 30));
    v.local = {2, 2};
    v.elements = 4;
    v.strides = {0, 1};
    CM_CHECK_EQ(rank::full_spans(v, 0, false).size(), 2);
    try {
        rank::full_spans(v, 0, true);
    } catch (const CandidateRejected&) {
        return;
    }
    CM_THROW(flow::Error, "overlapping writes accepted");
}

} // namespace

int main() {
    prices();
    callbacks();
    spans();
}
