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

void corrections() {
    Fixture f;
    for (auto id : {"c", "d"}) {
        auto device = f.machine->devices.front();
        device.device_id = id;
        f.machine->devices.push_back(device);
    }
    f.registry.add({"RankCausal", {{"head", nullptr}, {"causal", true}}, {"Q", "KV", "Index"}, {"Y"}, {"Index"}},
                   f.registry.lookup("SparseAttention").rule);
    auto run = [&](const std::string& op, flow::Json args, flow::Json inputs, Index length,
                   flow::Mesh mesh, const std::vector<Index>& replicas) {
        auto source = program;
        auto ports = op == "RankCausal" ? flow::Names{"@q", "@kv", "@i"} : flow::Names{"@x"};
        source["inputs"] = source["flows"]["Net"]["inputs"] = ports;
        source["operators"] = {{{"path", "Net/u"}, {"line", 1}, {"op", op}, {"args", args}, {"inputs", ports}}};
        if (op == "HashEmbedding")
            source["operators"].push_back({{"path", "Net/f"}, {"line", 1}, {"op", "f"},
                                           {"args", flow::Json::object()}, {"inputs", {"Net/u:0"}}});
        if (op == "Linear") source["communications"] = {{"grad", "AllReduce", "dp", "Wgrad"}};
        std::string output = op == "HashEmbedding" ? "Net/f:0" : "Net/u:0";
        source["exports"] = {"y"};
        source["outputs"] = {{"y", output}};
        source["flows"]["Net"]["outputs"] = {output};
        f.work->microbatches.assign(replicas.size(), {{length}, length, inputs});
        flow::GradientTargets goals;
        if (op == "RankCausal") goals.targets = flow::Names{};
        auto models = flow::ModelIRBuilder(f.registry).build_many(source, f.work->logical_inputs(), goals,
                                                                  flow::Json::object());
        ParallelCandidate candidate{"correct", mesh, {}, {}, replicas};
        RequestContext ctx;
        ctx.hardware = index_hardware(f.machine);
        auto reference = derive(ctx, models, *f.work, candidate);
        models.cache = false;
        RequestContext independent;
        independent.hardware = ctx.hardware;
        auto actual = derive(independent, models, *f.work, candidate);
        CM_CHECK(same_requirements(*reference, *actual));
        return actual;
    };
    auto check = [](Needs need, Quantity quantity, int estimate, std::vector<int> deltas, size_t count = 1) {
        size_t found = 0;
        for (const auto& group : need->adjustments) {
            if (group.quantity != quantity) continue;
            ++found;
            CM_CHECK_EQ(group.members.size(), deltas.size());
            Big total = 0;
            for (size_t r = 0; r < deltas.size(); ++r) {
                const auto& member = group.members[r];
                CM_CHECK_EQ(need->phases.at(member.phase).rank, r);
                CM_CHECK(member.estimate == estimate && member.delta == deltas[r]);
                total += deltas[r];
            }
            CM_CHECK(group.estimate == estimate * deltas.size() && group.delta == total);
            CM_CHECK(group.expected == group.estimate + total);
        }
        CM_CHECK_EQ(found, count);
    };
    auto attention = run("RankCausal", {{"head", 4}},
                         {{"q", {{"shape", {1, 4, 4}}, {"sequence_parallel", true}}},
                          {"kv", {{"shape", {1, 4, 4}}}},
                          {"i", {{"shape", {1, 4, 4}}, {"dtype", "i32"}, {"sequence_parallel", true}}}},
                         4, flow::Mesh({{"tp", 2}, {"sp", true}}), {0});
    check(attention, Quantity::causal_pairs, 7, {-4, 0});
    for (bool empty : {false, true}) {
        Index length = empty ? 3 : 7;
        auto vocab = run("HashEmbedding", {{"rows", empty ? 1 : 5}, {"dim", empty ? 4 : 3},
                                            {"tp", "vocab"}, {"pad", true}},
                         {{"x", {{"shape", {1, length, 1}}, {"dtype", "i32"}}}},
                         length, flow::Mesh({{"tp", 2}}), {0});
        check(vocab, Quantity::vocabulary_elements, empty ? 6 : 11, {empty ? 6 : 4, empty ? -6 : -5}, 2);
    }
    auto ring = run("Linear", {{"out", 5}}, {{"x", {{"shape", {1, 3}}, {"batch", false}}}},
                    1, flow::Mesh({{"dp", 4}}), {0, 1, 2, 3});
    check(ring, Quantity::reduction_bytes, 90, {-2, -2, 2, 2});
    check(ring, Quantity::reduction_additions, 12, {0, -1, -1, -1});
}

void verify_routes() {
    Fixture f;
    f.work->microbatches.resize(128, f.work->microbatches.front());
    f.candidate.replica_by_microbatch.resize(128, 0);
    auto models = f.build(program);
    for (int choices : {1, 256}) {
        f.machine->links.clear();
        for (int i = 0; i < choices; ++i) {
            f.machine->links.push_back({"a", "b", "out" + std::to_string(i), 4, i});
            f.machine->links.push_back({"b", "a", "in" + std::to_string(i), 4, i});
        }
        for (bool cache : {false, true}) {
            models.cache = cache;
            RequestContext ctx;
            Offers frame;
            ctx.offers = &frame;
            auto graph = compile_rank(ctx, models, f.work, f.machine, f.candidate);
            auto q = matched(ctx, models, *f.work, f.candidate);
            CM_CHECK_EQ(q->messages.size(), 512);
            // Equal link rates still have two distinct directions and two
            // writeback positions, shared by both projections and all batches.
            CM_CHECK_EQ(ctx.report.calls.at("price.AllGather"), cache ? 4 : 1024);
            for (int attempt = 1; attempt <= 2; ++attempt) {
                verify_rank(ctx, models, *f.work, f.candidate, graph, q);
                CM_CHECK_EQ(ctx.report.calls.at("verify_route"), attempt * (cache ? 2 : 512));
            }
        }
    }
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
            f.candidate.candidate_id = "first";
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
                    std::string error = e.what();
                    CM_CHECK(custom->calls == before + 1 && error.find("callback changed") != std::string::npos);
                    for (auto field : {"first", "second", "Forward"})
                        CM_CHECK(error.find(field) != std::string::npos, error);
                    auto delta = start < 0 ? "indivisible -> success" :
                                 mode < 0 ? "success -> indivisible" : "workspace 0 -> 64";
                    CM_CHECK(error.find(delta) != std::string::npos, error);
                    return false;
                }
                CM_THROW(flow::Error, "graph passed with a missing route");
            };
            CM_CHECK(attempt(start));
            f.candidate.candidate_id = "second";
            CM_CHECK(attempt(start));
            CM_CHECK(!attempt(start == 0 ? -1 : 0));
            CM_CHECK(!attempt(64));
            CM_CHECK_EQ(ctx.report.calls.at("partition"), 4);
        }
    }
}

void length_reads() {
    Fixture f;
    Prediction report;
    auto other = *f.work;
    other.microbatches[0].sequence_lengths[0] = 1;
    LengthReads evaluate(report.calls, "evaluate");
    CM_CHECK(!same_workload(*f.work, other));
    {
        LengthReads build(report.calls, "build");
        CM_CHECK_EQ(f.work->logical_inputs().size(), 2);
    }
    other.microbatches[0].sequence_lengths[0] = 2;
    CM_CHECK(same_workload(*f.work, other));
    CM_CHECK_EQ(report.calls.at("length_reads.build.walk"), 4);
    CM_CHECK_EQ(report.calls.at("length_reads.evaluate.compare"), 6);
}

void input_lifetime() {
    Fixture f;
    auto models = f.build(program);
    for (bool cache : {false, true}) {
        models.cache = cache;
        RequestContext ctx;
        std::weak_ptr<const Workload> owner;
        {
            auto w = std::make_shared<const Workload>(*f.work);
            owner = w;
            compile_rank(ctx, models, w, f.machine, f.candidate);
            auto alias = std::shared_ptr<const Workload>(f.machine, w.get());
            bool rejected = false;
            try {
                compile_rank(ctx, models, alias, f.machine, f.candidate);
            } catch (const flow::Error&) {
                rejected = true;
            }
            CM_CHECK(rejected, "accepted an unrelated owner at the same address");
        }
        CM_CHECK(!owner.expired(), "lost validated workload");
        compile_rank(ctx, models, f.work, f.machine, f.candidate);
        CM_CHECK(owner.expired(), "obsolete workload still retained");

        // An unowned argument to derive is valid only for that call.
        Workload borrowed = *f.work;
        derive(ctx, models, borrowed, f.candidate);
        borrowed.microbatches.back().inputs["x"]["shape"][2] = 999;
        bool mismatch = false;
        try {
            derive(ctx, models, borrowed, f.candidate);
        } catch (const flow::Error& e) {
            mismatch = std::string(e.what()).find("microbatch 1") != std::string::npos;
        }
        CM_CHECK(mismatch, "borrowed workload escaped its call");
    }
}

void pending_eviction() {
    rank::Memo<int> cache;
    Prediction report;
    auto ready = [&](int key) {
        return cache.get(std::to_string(key), true, report, "memo", [=] { return std::make_shared<int>(key); });
    };
    for (int i = 0; i < 100; ++i) ready(i);
    // The callback owns an outstanding promise. Reclamation must skip it
    // without losing the rest of the table, including subsequent chunks.
    auto made = cache.get("pending", true, report, "memo", [&] {
        cache.evict();
        return std::make_shared<int>(101);
    });
    for (int i = 0; i < 100; ++i) CM_CHECK_EQ(*ready(i), i);
    CM_CHECK_EQ(report.calls.at("memo"), 201);
    auto reused = cache.get("pending", true, report, "memo", [] { return std::make_shared<int>(102); });
    CM_CHECK(made == reused);
}

void recover_materialization() {
    Fixture f;
    auto op = std::make_shared<Varying>();
    auto schema = *f.registry.lookup("Linear").schema;
    schema.name = "Retained";
    f.registry.add(schema, op, flow::Workload);
    auto source = program;
    source["operators"][0]["op"] = schema.name;
    auto models = f.build(source);
    models.cache = true;
    RequestContext ctx;
    Offers frame;
    ctx.offers = &frame;
    auto reference = compile_rank(ctx, models, f.work, f.machine, f.candidate);
    auto need = matched(ctx, models, *f.work, f.candidate);
    auto calls = op->calls;
    auto& ledger = process_ledger();
    std::weak_ptr<const WorkProfile> evictable;
    {
        BudgetScope budget;
        evictable = ctx.rank->prices.get("evictable", true, ctx.report, "price", [] {
            auto profile = std::make_shared<WorkProfile>();
            profile->demands.reserve(8192);
            return profile;
        });
    }
    auto usage = ledger.usage();
    auto occupied = ledger.reserve(usage.limit - usage.live - usage.pending);
    auto graph = materialize(ctx, *need, f.work, f.machine, f.candidate);
    CM_CHECK(evictable.expired() && graph != reference);
    CM_CHECK_EQ(graph->phases.size(), reference->phases.size());
    verify_rank(ctx, models, *f.work, f.candidate, graph, need);
    CM_CHECK(calls && calls == op->calls);
}

void direct_budget() {
    Fixture f;
    auto models = f.build(program);
    RequestContext ctx;
    ctx.hardware = index_hardware(f.machine);
    auto& ledger = process_ledger();
    auto usage = ledger.usage();
    auto occupied = ledger.reserve(usage.limit - usage.live - usage.pending);
    auto denied = [](auto call) {
        try {
            call();
        } catch (const HostLimit&) {
            return true;
        }
        return false;
    };
    CM_CHECK(denied([&] { derive(ctx, models, *f.work, f.candidate); }));
    CM_CHECK(denied([&] { index_hardware(*f.machine); }));
    CM_CHECK(denied([&] { index_hardware(f.machine); }));
    CM_CHECK(denied([&] { compile_rank(ctx, models, f.work, f.machine, f.candidate); }));
    CM_CHECK(!BudgetScope::current());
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
    verify_routes();
    corrections();
    callbacks();
    length_reads();
    pending_eviction();
    recover_materialization();
    direct_budget();
    input_lifetime();
    spans();
}
