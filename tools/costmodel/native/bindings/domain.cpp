#include "bindings/domain.hpp"
#include "bindings/publish.hpp"
#include "bindings/storage.hpp"
#include "bindings/convert.hpp"
#include "common/budget.hpp"
#include "planning/search.hpp"
#include "simulation/evaluation.hpp"

namespace costmodel {

// Only top-level Python reservations may enter the extractor. The ledger lock
// has been released by the time we get here, and conversion has not started.
Ticket binding::reserve_input(Bytes bytes, py::object cache) {
    try {
        return reserve(bytes);
    } catch (const HostLimit&) {
        static thread_local bool evicting = false;
        if (evicting) throw;
        struct Recovery {
            Recovery() { evicting = true; }
            ~Recovery() { evicting = false; }
        } recovery;
        if (cache.is_none()) {
            // The extractor is optional. Never load it on the refusal path.
            py::handle module = PyDict_GetItemString(PyImport_GetModuleDict(), "costmodel._capacity");
            if (!module) throw;
            auto budget = py::getattr(module, "Budget", py::none());
            cache = py::getattr(budget, "cache", py::none());
        }
        if (cache.is_none()) throw;
        for (auto remaining = py::len(cache); remaining; --remaining) {
            const bool removed = cache.attr("evict")().cast<bool>();
            try {
                return reserve(bytes);
            } catch (const HostLimit&) {
                if (!removed || remaining == 1) throw;
            }
        }
        throw;
    }
}

py::object binding::hold_input(Bytes bytes, py::object cache) {
    auto held = commit(reserve_input(bytes, std::move(cache)), bytes);
    if (BudgetScope::current()) return publish(std::move(held));
    return py::cast(std::move(held));
}

namespace binding {
namespace {

Bytes object_size(py::handle object) {
    auto header = PyObject_IS_GC(object.ptr()) ? 2 * sizeof(void*) : 0;
    return host_bytes(1, object.attr("__sizeof__")().cast<Bytes>(), header);
}

// Reserve transient and final copies together, then retain just the finished
// Python object and its capsule. Integer components also own a dictionary.
void attach_storage(py::handle value, Ticket& ticket, Bytes extra = 0) {
    auto bytes = host_bytes(1, object_size(value), host_bytes(1, extra, capsule_size));
    value.attr("_storage") = keep_storage(commit(split(ticket, bytes), bytes));
}

py::object copy_fraction(py::handle copies, const Exact& value) {
    const auto& num = value.backend().num();
    const auto& den = value.backend().denom();
    auto limbs = host_bytes(num.size(), 1, den.size());
    // CPython uses 30-bit digits in 32-bit words. Include the Fraction and
    // both integer headers, attribute dictionaries and conversion temporaries.
    auto ticket = split(BudgetScope::current()->ticket, host_bytes(limbs, 10 * sizeof(*num.limbs()), 1536));
    auto result = copies.attr("fraction")(py::cast(value));
    auto numerator = result.attr("numerator");
    auto denominator = result.attr("denominator");
    auto extra = host_bytes(1, object_size(numerator.attr("__dict__")), object_size(result));
    attach_storage(numerator, ticket, extra);
    attach_storage(denominator, ticket, object_size(denominator.attr("__dict__")));
    return result;
}

template<class Row>
py::object copy_table(py::object owner, const std::map<std::string, Row>& rows) {
    std::optional<BudgetScope> local;
    auto* scope = BudgetScope::current();
    if (!scope) scope = &local.emplace();
    auto copies = py::module_::import("costmodel._storage");
    // Allow room for old and new hash tables during growth. Keys and values
    // outlive the dictionary when extracted individually, so pay separately.
    auto capacity = split(scope->ticket, host_bytes(rows.size(), 128, 512));
    auto table = copies.attr("Table")();
    for (const auto& [text, row] : rows) {
        auto ticket = split(scope->ticket, host_bytes(text.size(), 8, 512));
        auto key = copies.attr("Key")(text);
        attach_storage(key, ticket);
        if constexpr (std::is_same_v<Row, Exact>) {
            table[key] = copy_fraction(copies, row);
        } else {
            // Borrow the evaluation from the ranking without copying its
            // exact score or creating another result and timeline.
            auto wrapper = keep_storage(sizeof(py::detail::instance) + 2 * sizeof(void*));
            BudgetScope registration(scope->account, reserve_registration(*scope, &row), scope->ledger);
            auto entry = py::cast(&row, py::return_value_policy::reference);
            if (entry.ref_count() == 1) {
                keep_reference(entry, owner);
                keep_reference(entry, wrapper);
            }
            table[key] = entry;
        }
    }
    attach_storage(table, capacity);
    return table;
}

} // namespace

template<> void expose(py::classh<Device>& cls, const char* name, std::map<std::string, Exact> Device::*member) {
    cls.def_property_readonly(name, [member](py::object owner) {
        return copy_table(owner, owner.cast<const Device&>().*member);
    });
}

template<> void expose(py::classh<Ranking>& cls, const char* name,
                       std::map<std::string, Evaluation> Ranking::*member) {
    cls.def_property_readonly(name, [member](py::object owner) {
        return copy_table(owner, owner.cast<const Ranking&>().*member);
    });
}

template<> void expose(py::classh<Evaluation>& cls, const char* name, Exact Evaluation::*member) {
    cls.def_property_readonly(name, [member](const Evaluation& row) {
        std::optional<BudgetScope> local;
        if (!BudgetScope::current()) local.emplace();
        return copy_fraction(py::module_::import("costmodel._storage"), row.*member);
    });
}

} // namespace binding

void bind_domain(pybind11::module_& m) {
    using namespace binding;
    py::classh<Lease>(m, "_HostLease").def_property_readonly("bytes", &Lease::bytes);
    m.def("_enable_host_quota", [](const std::string& path, bool dynamic) {
        process_ledger().share(path.c_str(), dynamic);
    }, py::arg("path"), py::arg("dynamic") = false);
    m.def("_reap_host_quota", [](const std::string& path) { process_ledger().reap(path.c_str()); });
    m.def("_hold", &hold_input, py::arg("bytes"), py::arg("cache") = py::none());
    m.def("_host_available", [] { return active_ledger().available(); });
    m.def("_host_usage", [] {
        auto usage = active_ledger().usage();
        return py::make_tuple(usage.limit, usage.live, usage.pending, usage.peak);
    });
    record(m, "Device", CM_FIELD(Device, device_id), CM_FIELD(Device, nvlink_domain),
           CM_FIELD(Device, available_bytes), CM_FIELD(Device, sm_count),
           CM_FIELD(Device, ops_per_ns), CM_FIELD(Device, hbm_bytes_per_ns));
    record(m, "Link", CM_FIELD(Link, source), CM_FIELD(Link, destination),
           CM_FIELD(Link, resource_id), CM_FIELD(Link, bytes_per_ns), CM_FIELD(Link, latency_ns));
    record(m, "HardwareModel", CM_FIELD(HardwareModel, devices), CM_FIELD(HardwareModel, links),
           CM_DEFAULT(HardwareModel, mock, false));
    record(m, "Measurement", CM_FIELD(Measurement, resource_id), CM_FIELD(Measurement, operation),
           CM_FIELD(Measurement, units), CM_FIELD(Measurement, elapsed_ns));
    m.def("token_capacity", &token_capacity<true>);
    m.def("_request_token_capacity", &token_capacity<>);
    record(m, "Microbatch", CM_FIELD(Microbatch, sequence_lengths), CM_FIELD(Microbatch, effective_tokens),
           CM_DEFAULT(Microbatch, inputs, py::dict()), CM_DEFAULT(Microbatch, symbols, py::dict()),
           CM_DEFAULT(Microbatch, format, "Padded"))
        .def(py::init([](RecordInput<py::object> lengths, flow::Json inputs, flow::Json symbols, std::string format) {
            auto sizes = field_value<std::vector<Index>>(std::move(lengths.input));
            const auto tokens = token_count(sizes);
            return construct(Microbatch{std::move(sizes), tokens, std::move(inputs), std::move(symbols),
                                        std::move(format)});
        }), py::arg("sequence_lengths"), py::kw_only(), py::arg("inputs") = py::dict(),
            py::arg("symbols") = py::dict(), py::arg("format") = "Padded");
    py::classh<flow::LogicalInput>(m, "LogicalInput")
        .def_readonly("inputs", &flow::LogicalInput::inputs)
        .def_readonly("symbols", &flow::LogicalInput::symbols);
    record(m, "Workload", CM_FIELD(Workload, workload_id), CM_FIELD(Workload, microbatches))
        .def("logical_inputs", &Workload::logical_inputs)
        .def_property_readonly("tokens_per_step", &Workload::tokens_per_step);
    record(m, "SearchConstraints", CM_FIELD(SearchConstraints, allowed_degrees),
           CM_FIELD(SearchConstraints, domain_local_axes), CM_FIELD(SearchConstraints, state_bytes_per_parameter),
           CM_FIELD(SearchConstraints, reserve_bytes_per_rank));
    record(m, "ParallelCandidate", CM_FIELD(ParallelCandidate, candidate_id),
           CM_FIELD(ParallelCandidate, mesh), CM_DEFAULT(ParallelCandidate, device_by_rank, py::tuple()),
           CM_DEFAULT(ParallelCandidate, stage_by_layer, py::dict()),
           CM_DEFAULT(ParallelCandidate, replica_by_microbatch, py::tuple()),
           CM_DEFAULT(ParallelCandidate, estimated_bytes_by_rank, py::tuple()),
           CM_DEFAULT(ParallelCandidate, estimated_step_ns, py::none()),
           CM_DEFAULT(ParallelCandidate, policy, py::dict()), CM_DEFAULT(ParallelCandidate, rejection, ""));

    bind_runtime(m);
    record(m, "Evaluation", CM_FIELD(Evaluation, result), CM_FIELD(Evaluation, tokens_per_second));
    record(m, "Ranking", CM_FIELD(Ranking, feasible), CM_FIELD(Ranking, best_by_candidate),
           CM_FIELD(Ranking, rejected));
    record(m, "Prediction", CM_FIELD(Prediction, ranking), CM_FIELD(Prediction, elapsed_ns),
           CM_FIELD(Prediction, stage_ns), CM_FIELD(Prediction, cache_hits),
           CM_FIELD(Prediction, cache_misses), CM_DEFAULT(Prediction, mock, false),
           CM_DEFAULT(Prediction, cache, true), CM_DEFAULT(Prediction, models, py::tuple()),
           CM_DEFAULT(Prediction, by_microbatch, py::tuple()), CM_DEFAULT(Prediction, graphs, py::tuple()),
           CM_DEFAULT(Prediction, outcomes, py::tuple()), CM_DEFAULT(Prediction, batch_sizes, py::tuple()),
           CM_DEFAULT(Prediction, calls, py::dict()));
}

}  // namespace costmodel
