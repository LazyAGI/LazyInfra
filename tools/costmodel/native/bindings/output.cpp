#include "bindings/convert.hpp"
#include "bindings/publish.hpp"
#include "common/request.hpp"

#include <fstream>

namespace costmodel {
namespace {

using flow::Json;

std::string hex_integer(boost::multiprecision::cpp_int value) {
    if (value < 0) return "-" + boost::multiprecision::cpp_int(-value).str(0, std::ios_base::hex);
    return value.str(0, std::ios_base::hex);
}

Json rational(const Exact& value) {
    return Json::array({hex_integer(numerator(value)), hex_integer(denominator(value))});
}

Json optional_time(const std::optional<TimeNs>& value) { return value ? rational(*value) : Json(nullptr); }

template <class T> Json nullable(const std::optional<T>& value) { return value ? Json(*value) : Json(nullptr); }

Json accesses(const std::vector<Access>& accesses) {
    auto rows = Json::array();
    for (auto& a : accesses)
        rows.push_back(Json::array({a.value, a.allocation, a.version, a.offset, a.bytes}));
    return rows;
}

struct Emit {
    std::function<void(const std::string&)> line;

    void operator()(const Json& row) const { line(row.dump()); }

    // PartitionedIR already provides a row-wise encoding for its largest tables.
    // Retaining a second full tree here can exceed the report's memory budget.
    void partition(Index id, Index model, const flow::PartitionedIR& ir) const {
        auto row = Json::array({"partition", id, model}).dump();
        row.back() = ',';
        row += ir.dump();
        row += ']';
        line(row);
    }
};

void emit_inputs(const auto& g, const Emit& emit) {
    if (g.hardware) {
        emit({"hardware", g.hardware->mock});
        for (const auto& d : g.hardware->devices) {
            auto rates = Json::object();
            for (const auto& [name, rate] : d.ops_per_ns) rates[name] = rational(rate);
            emit({"device", d.device_id, nullable(d.nvlink_domain), d.available_bytes, d.sm_count,
                  rates, rational(d.hbm_bytes_per_ns)});
        }
        for (const auto& e : g.hardware->links)
            emit({"link", e.source, e.destination, e.resource_id, rational(e.bytes_per_ns), rational(e.latency_ns)});
    }
    if (g.workload) {
        emit({"workload", g.workload->workload_id});
        for (const auto& m : g.workload->microbatches)
            emit({"microbatch", m.sequence_lengths, m.effective_tokens, m.inputs, m.symbols});
    }
}

void emit_candidate(const ParallelCandidate& c, const Emit& emit) {
    emit({"candidate", c.candidate_id, c.mesh.portable(), c.device_by_rank, c.stage_by_layer,
          c.replica_by_microbatch, c.estimated_bytes_by_rank, optional_time(c.estimated_step_ns),
          c.policy, c.rejection});
}

void emit_graph(const DistributedIR& g, const Emit& emit) {
    if (g.candidate) emit_candidate(*g.candidate, emit);
    for (auto& r : g.ranks) emit({"rank", r.device, r.capacity_bytes});
    for (auto& r : g.resources) emit({"resource", r.key, int(r.kind), rational(r.capacity)});
    for (auto& profile : g.profiles) {
        auto demands = Json::array();
        for (auto& d : profile.demands) demands.push_back({int(d.kind), rational(d.amount)});
        emit({"profile", rational(profile.launch_ns), profile.workspace_bytes, demands});
    }
    for (auto& a : g.allocations) emit({"allocation", a.rank, a.bytes, a.persistent});
    for (auto& p : g.phases)
        emit({"phase", p.rank, p.logical_id, p.profile, p.resources, p.predecessors,
              accesses(p.reads), accesses(p.writes)});
    for (auto& e : g.exchanges) emit({"exchange", e.communicator, e.kind, e.endpoints});
}

void emit_result(const SimulationResult& result, Index graph, const Emit& emit) {
    const auto& plan = *result.plan;
    emit({"plan", graph, plan.plan_id, plan.strategy, plan.mock});
    for (const auto& s : plan.submissions) emit({"submission", s.phase, s.stream, s.waits});
    emit({"result", int(result.status), optional_time(result.step_ns), result.peak_bytes,
          result.diagnostic, result.mock, result.timeline.size()});
    for (const auto& e : result.timeline)
        emit({"event", rational(e.at_ns), e.rank, e.phase, e.kind,
              nullable(e.resource), nullable(e.allocation), rational(e.amount)});
}

auto emit_models(const std::vector<flow::Model>& models, const Emit& emit) {
    std::unordered_map<flow::Model, Index> indices;
    for (size_t i = 0; i < models.size(); ++i) {
        const auto& model = models[i];
        CM_CHECK(owned(model), "missing report model ", i);
        auto [entry, added] = indices.try_emplace(model, i);
        if (added) emit({"model", i, i, model->portable()});
        else emit({"model", i, entry->second, nullptr});
    }
    return indices;
}

// A preassembled mock request may have no source files or feasible graphs.
// Stream its immutable data before dispatch; external callbacks stay in the
// archived launch command and must not be executed to collect metadata.
void archive_request(const PredictRequest& request, const std::string& file) {
    BudgetScope budget;
    budget.bind_account(budget.ledger.open());
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(file, std::ios::binary);
    Emit emit{[&](const std::string& row) { out << row << '\n'; }};
    emit({"request", request.batch_size, request.cache, request.goals.portable()});
    out << "[\"program\"," << request.program << ',' << request.arguments << "]\n";
    emit_models(request.models, emit);
    emit_inputs(request, emit);
    for (const auto& candidate : request.search_space) emit_candidate(candidate, emit);
    for (const auto& strategy : request.strategies) {
        const auto* mock = dynamic_cast<const MockStrategy*>(strategy.get());
        if (mock) emit({"strategy", mock->name});
        else emit({"strategy", nullptr});
    }
    out.close();
}

// One deterministic pass over the report. Indices preserve sharing across models,
// partitions, graphs and the three result views, without serializing raw addresses.
void rows(const Prediction& q, const Emit& emit) {
    emit({"prediction", q.elapsed_ns, q.stage_ns, q.cache_hits, q.cache_misses, q.mock, q.cache,
          q.by_microbatch, q.batch_sizes, q.calls});
    auto models = emit_models(q.models, emit);
    std::unordered_map<std::shared_ptr<const flow::PartitionedIR>, Index> partitions;
    std::unordered_map<Graph, Index> graphs;
    std::unordered_map<Result, Index> results;
    for (size_t i = 0; i < q.graphs.size(); ++i) {
        const auto& g = q.graphs[i];
        CM_CHECK(owned(g) && graphs.emplace(g, i).second, "missing or duplicate report graph ", i);
        if (!i) emit_inputs(*g, emit);
        std::vector<Index> parts;
        for (const auto& ir : g->partitions) {
            CM_CHECK(owned(ir) && owned(ir->model), "missing report partition");
            auto [it, added] = partitions.try_emplace(ir, partitions.size());
            if (added) emit.partition(it->second, models.at(ir->model), *ir);
            parts.push_back(it->second);
        }
        emit({"graph", i, g->candidate_id, g->workload_id, parts, g->by_microbatch, g->mock});
        emit_graph(*g, emit);
    }
    for (const auto& o : q.outcomes) {
        emit({"outcome", o.order, o.candidate_id, o.stage, o.reason, nullable(o.strategy_index), bool(o.result)});
        if (o.result) {
            CM_CHECK(owned(o.result) && results.emplace(o.result, o.order).second, "invalid report result");
            check_observation(*o.result);
            emit_result(*o.result, graphs.at(o.result->plan->graph), emit);
        }
    }
    for (const auto& e : q.ranking.feasible)
        emit({"feasible", results.at(e.result), rational(e.tokens_per_second)});
    for (const auto& [id, e] : q.ranking.best_by_candidate)
        emit({"winner", id, results.at(e.result), rational(e.tokens_per_second)});
    for (auto& result : q.ranking.rejected) emit({"rejected", results.at(result)});
    emit({"end", q.outcomes.size(), q.graphs.size()});
}

void write_prediction(const Prediction& q, const std::string& file) {
    BudgetScope budget;
    budget.bind_account(budget.ledger.open());
    {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(file, std::ios::binary);
        rows(q, Emit{[&](const std::string& row) { out << row << '\n'; }});
        out.close();
    }
    std::ifstream in(file, std::ios::binary);
    std::string line;
    rows(q, Emit{[&](const std::string& row) {
        CM_CHECK(std::getline(in, line) && !in.eof() && line == row, "prediction readback failed");
    }});
    CM_CHECK(in.peek() == EOF && in.eof() && !in.bad(), "trailing or damaged prediction data");
    in.close();
    CM_CHECK(!in.fail(), "prediction readback close failed");
}

} // namespace

void bind_output(py::module_& m) {
    m.def("_predict_prepared", [](const CostModel& driver, const PredictRequest& request, Index prepare) {
        Prediction result;
        {
            py::gil_scoped_release release;
            result = driver.predict(request);
        }
        BudgetScope budget;
        result.stage_ns["prepare"] = prepare;
        result.calls["prepare"] = 1;
        result.elapsed_ns = count_sum(result.elapsed_ns, prepare);
        return binding::publish(std::move(result));
    });
    m.def("_archive_request", &archive_request, py::call_guard<py::gil_scoped_release>());
    m.def("_write_prediction", &write_prediction, py::call_guard<py::gil_scoped_release>());
}

} // namespace costmodel
