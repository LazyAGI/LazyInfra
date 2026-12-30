#include <bit>
#include <sys/resource.h>
#include <pybind11/stl.h>

#include "simulation/sequence.hpp"
#include "bindings/service_input.hpp"
#include "records/result.hpp"
#include "bindings/value_io.hpp"
#include "bindings/exact_io.hpp"

namespace costmodel {
namespace sim {

using namespace py::literals;
using Wall = std::chrono::steady_clock;


void record_actions(py::dict options, const ClockStats& stats, const ActionProfile& actions) {
    options["clock"] = py::dict("issued"_a=stats.schedules, "valid"_a=stats.valid,
                                "updates"_a=stats.updates, "stale"_a=stats.stale,
                                "batches"_a=stats.batches, "simultaneous"_a=stats.simultaneous,
                                "cancelled"_a=stats.cancels, "timers"_a=stats.timers,
                                "instant"_a=stats.instant, "heap_peak"_a=stats.peak);
    if (!options.contains("profile") || !options["profile"].cast<bool>()) return;
    auto counter = [](const Action& action) {
        return py::dict("calls"_a=action.calls, "ns"_a=action.nanoseconds);
    };
    options["actions"] = py::dict("submit"_a=counter(actions.submit), "admit"_a=counter(actions.admit),
                                  "instant"_a=counter(actions.instant), "advance"_a=counter(actions.advance),
                                  "estimate"_a=counter(actions.estimate));
}

namespace {

using Tuple = py::tuple;
Id get(const py::dict& source, const char* key, Id fallback = NO_ID) {
    return source.contains(key) ? source[key].cast<Id>() : fallback;
}
std::vector<SlotNeed> slots(py::handle source) {
    std::vector<SlotNeed> result;
    for (auto [key, value] : source.cast<Pairs>()) result.push_back({key, value});
    return result;
}

class Importer {
    Input& run;
    Arithmetic math;
    Demands demands(py::handle source) {
        Demands items;
        for (auto item : source) {
            auto pair = py::cast<Tuple>(item);
            items.push_back({pair[0].cast<Id>(), read_exact(math, pair[1])});
        }
        return items;
    }
    Step step(Tuple v) {
        auto number = [&](size_t i) { return read_exact(math, v[i]); };
        return {static_cast<Part>(v[0].cast<Id>()), number(1),
                Service{demands(v[2]), number(3), number(4), number(5), v[6].cast<Id>(), v[7].cast<Id>(),
                        {v[8].cast<Id>(), v[9].cast<int64_t>(), v[10].cast<Id>()},
                        v[11].cast<bool>(), v.size() > 13 ? v[13].cast<Id>() : NO_ID, number(12)}};
    }
    void read_profile(Profile& p, py::dict d) {
        p.extra = get(d, "extra", 0);
        p.host_error = get(d, "host_error");
        p.bind_error = get(d, "bind_error");
        p.request_error = get(d, "request_error");
        p.publish_error = get(d, "publish_error");
        if (d.contains("slots")) p.slots = slots(d["slots"]);
        if (d.contains("joint")) p.shared = slots(d["joint"]);
        if (d.contains("activity")) p.activity = d["activity"].cast<Ids>();
        if (d.contains("grid")) {
            auto v = d["grid"].cast<Tuple>();
            p.grid = Grid{v[0].cast<Id>(), v[1].cast<Id>(), v[2].cast<Id>(), v[3].cast<Id>(),
                v[4].cast<Id>(), v[5].cast<Id>(), v[6].cast<Id>(), v[7].cast<Id>(),
                v[8].cast<bool>(), v[9].cast<bool>(), v[10].cast<Usage>(), v[11].cast<Ids>()};
            p.grid->whole_work = v.size() > 12 && v[12].cast<bool>();
            p.grid->uniform_cta = v.size() > 13 && v[13].cast<bool>();
        }
        if (d.contains("variants")) {
            for (auto value : d["variants"]) {
                auto v = py::cast<Tuple>(value);
                Variant variant{v[2].cast<Id>(), v[4].cast<Id>()};
                for (auto item : v[3]) variant.steps.push_back(step(py::cast<Tuple>(item)));
                p.variants.emplace(Pair{v[0].cast<Id>(), v[1].cast<Id>()}, std::move(variant));
            }
        }
    }

    void read_hardware(py::dict data) {
        auto& hw = run.hardware;
        hw.staging = get(data,"staging");
        hw.strict = data["strict"].cast<bool>();
        hw.capacities = demands(data["capacity"]);
        hw.loads = demands(data["loads"]);
        for (auto [id, amount] : data["slots"].cast<Pairs>()) hw.limits[id] = amount;
        for (auto costs : data["costs"].cast<std::vector<std::array<Id,5>>>())
            hw.costs[costs[0]] = {costs[1],costs[2],costs[3],costs[4]};
        for (auto item : data["calibrations"]) {
            auto v = py::cast<Tuple>(item);
            Calibration combo{v[0].cast<Id>(), v[1].cast<Id>(), read_exact(math, v[2]),
                              read_exact(math, v[3]), {}, v[5].cast<std::string>()};
            for (auto item : v[4]) {
                auto m = py::cast<Tuple>(item);
                combo.members.push_back({{m[0].cast<Id>(), m[1].cast<int64_t>(), m[2].cast<Id>()},
                                         demands(m[3]), read_exact(math, m[4]), read_exact(math, m[5])});
            }
            hw.calibrations.push_back(std::move(combo));
        }
        for (auto item : data["machines"]) {
            auto v = py::cast<Tuple>(item);
            Id id = v[0].cast<Id>();
            hw.devices.emplace(id, Device{v[1].cast<Id>(), v[2].cast<Id>(), v[3].cast<Id>(), v[4].cast<Id>(),
                                      v[5].cast<bool>(), v[6].cast<Usage>(), v[7].cast<Usage>()});
        }
        for (auto item : data["pools"]) {
            auto v = py::cast<Tuple>(item);
            Id device = v[0].cast<Id>(), domain = v[1].cast<Id>();
            auto& pool = hw.pools.emplace_back(Pool{device, domain, v[2].cast<Id>(), v[3].cast<Id>(),
                         v[4].cast<Id>(), v[5].cast<Id>(), v[7].cast<Id>()});
            for (auto policy : v[6]) {
                auto p = py::cast<std::array<Id,11>>(policy);
                pool.policies.emplace(p[0], PoolPolicy{
                    p[1], p[2], p[3], p[4], p[5], bool(p[6]), bool(p[7]), bool(p[8]), bool(p[9]), bool(p[10])});
            }
        }
        for (auto item : data["initial_cache"]) {
            auto v = py::cast<Tuple>(item);
            auto& partition = hw.cache[v[0].cast<Id>()];
            for (auto line : v[1].cast<std::vector<std::array<Id,8>>>())
                partition.push_back({{line[0], line[1], line[2], line[3], line[4], line[5]}, line[6], line[7]});
        }
    }

public:
    Importer(Input& input, Budget& budget, py::dict data, py::dict stats)
        : run(input), math(budget) {
        auto options = data["options"].cast<py::dict>();
        auto& seq = run.sequence;
        auto& meta = run.meta;
        run.plan.rows = data["rows"].cast<std::shared_ptr<columns::BoundRows>>();
        require(bool(run.plan.rows), "missing bound rows");
        run.profiling = stats["profile"].cast<bool>();
        run.observation = stats["observe"].cast<std::string>();
        run.full_rates = stats["full_rates"].cast<bool>();
        run.fixed = data["fixed"].cast<bool>();
        run.local = data["local"].cast<bool>();
        run.tags = data["tags"].cast<std::vector<std::string>>();
        run.window_failure = options["window"].cast<bool>();
        seq.period = get(data,"period");
        require(seq.period && seq.period != NO_ID, "empty updates");
        seq.cycles = get(data,"cycles");
        seq.index = get(data,"index");
        seq.drain = data["drain"].cast<bool>();
        if (auto cancel = get(data,"cancel"); cancel != NO_ID) seq.cancel_ns = cancel;
        meta.size = columns::product(run.n(), seq.size());
        require(meta.size && meta.size < NO_ID/8, "sequence size");
        meta.templates = get(data,"templates");
        meta.multi = data["multi"].cast<bool>();
        meta.isolated = data["isolated"].cast<bool>();
        meta.empty_boundary = options["empty_boundary"].cast<bool>();
        seq.compressed = options["compressed"].cast<bool>();
        meta.local = options["local"].cast<bool>();
        auto journal = options["journal"].cast<std::string>();
        auto destination = options["destination"].cast<std::string>();
        require(journal == "none" || journal == "legacy" || journal == "extended", "journal mode");
        require(destination == "mapped" || destination == "memory", "result destination");
        meta.recording.detail = options["detail"].cast<bool>();
        run.stage_totals = options["summary"].cast<bool>();
        meta.summary = run.stage_totals && !meta.recording.detail;
        meta.recording.journal = journal == "legacy" ? JournalMode::legacy :
                                 journal == "extended" ? JournalMode::extended : JournalMode::none;
        meta.recording.destination = destination == "mapped" ? Destination::mapped : Destination::memory;
        auto caps = data["limits"].cast<std::array<Id,3>>();
        if (caps[0] != NO_ID) seq.limits.resident = caps[0];
        if (caps[1] != NO_ID) seq.limits.events = caps[1];
        if (caps[2] != NO_ID) seq.limits.time_ns = caps[2];
        if (!data["window"].is_none()) {
            auto v = data["window"].cast<Tuple>();
            run.window = Window{v[0].cast<Id>(),v[1].cast<Id>(),v[2].cast<Id>(),v[3].cast<Id>(),
                                read_exact(math,v[4])};
            const auto& w = run.window;
            require(w.period && w.stable && w.timed && w.cap && math.compare(w.spread,{}) >= 0,
                    "invalid steady window");
        }
        read_hardware(data);
        columns::ValueBuilder fields(budget);
        run.doc = ValueWriter(fields).write(data["documents"]);
        run.imported = fields.seal();
        auto doc = run.doc;
        meta.plan = doc.get("plan");
        run.plan.fingerprint = meta.plan.text();
        meta.source = doc.get("source");
        meta.sequence = doc.get("sequence");
        meta.work = doc.get("work");
        meta.sequence_key = doc.get("sequence_key");
        meta.slots = doc.get("limits");
        meta.capacities = doc.get("capacities");
        meta.machines = doc.get("machines");
        meta.unmatched = doc.get("unmatched");
        meta.ranks = doc.get("ranks");
        auto cap = meta.sequence.get("limits").get("host_bytes");
        if (cap.tag() == columns::Tag::integer) seq.limits.host_bytes = cap.number();
        auto profiles = doc.get("profiles");
        require(profiles.size() == py::len(data["settings"]), "service metadata");
        budget.check("simulation.profiles", columns::product(profiles.size(),sizeof(Profile)));
        run.profiles.reserve(profiles.size());
        for (auto item : data["settings"]) {
            auto fields = profiles.item(run.profiles.size());
            auto& profile = run.profiles.emplace_back();
            profile.fields = fields;
            read_profile(profile, py::cast<py::dict>(item));
        }
        for (auto entry : data["overrides"].cast<std::vector<std::array<Id,3>>>()) {
            auto [attempt,ordinal,profile] = entry;
            require(attempt < seq.period && ordinal < run.n() && profile < profiles.size(),
                    "invalid override");
            require(run.alternatives.emplace(Pair{attempt,ordinal},profile).second, "duplicate override");
        }
        Id bytes = columns::product(run.profiles.size(),sizeof(Profile));
        run.imported->layout([&](auto, const auto& col){ bytes = add(bytes,col.bytes()); });
        stats["input_bytes"] = bytes;
        stats["profiles"] = run.profiles.size();
        stats["overrides"] = run.alternatives.size();
    }
};

// Poll the same process high-water mark as RunBudget. A historical
// peak above the threshold is inconclusive unless it grew in this run.
bool rss_exceeded(Id baseline, Id limit) {
    rusage usage{};
    if (getrusage(RUSAGE_SELF,&usage) != 0) return true;
    Id peak = usage.ru_maxrss;
#ifndef __APPLE__
    peak = columns::product(peak,1024);
#endif
    if (peak <= limit) return false;
    if (peak != baseline) return true;
    try {
        Id current = columns::resident_bytes();
        return !current || current > limit;
    } catch (const std::runtime_error&) {
        return true;
    }
}

py::object replay(py::dict data, py::object stop_at, py::dict stats) {
    auto policy = data["options"].cast<py::dict>();
    auto guard = policy["budget"].cast<py::dict>();
    Budget budget{get(guard,"limit"), get(guard,"pending"), get(guard,"reserve")};
    budget.check("simulation.input");
    Input input(budget);
    auto limit = data.attr("get")("sequence_budget");
    auto resumed = Wall::now();
    double spent = 0;
    bool callback_clock = false;
    if (!limit.is_none()) {
        using Limits = std::tuple<bool,Id,Id,Id,double>;
        auto [expired,seconds,bytes,baseline,elapsed] = limit.attr("resume")().cast<Limits>();
        spent = elapsed;
        resumed = Wall::now();
        input.wall_seconds = seconds;
        input.rss_bytes = bytes;
        input.budget_exhausted = [=,&resumed,&spent,&callback_clock,first=true](bool final) mutable {
            if (expired) return true;
            // Preparation and the last boundary provide clock readings at
            // the adapter. Poll between them using the native steady clock.
            double elapsed = spent;
            if (!first && !(final && callback_clock))
                elapsed += std::chrono::duration<double>(Wall::now()-resumed).count();
            first = false;
            return elapsed > seconds || rss_exceeded(baseline,bytes);
        };
    }
    try {
        Importer importer(input, budget, data, stats);
    } catch (const py::cast_error& exc) {
        return contracts().attr("Failure")("INVALID_INPUT","simulation","native input","actual"_a=exc.what());
    }
    Stop custom;
    Id callbacks = 0;
    Wall::duration stop_time{};
    if (!stop_at.is_none() && !input.window.period) {
        custom = [&](Value boundary) {
            auto start = Wall::now();
            bool stop;
            {
                py::gil_scoped_acquire gil;
                ++callbacks;
                stop = py::bool_(stop_at(read_value(boundary))).cast<bool>();
                if (!limit.is_none()) {
                    // Rebase at the callback boundary. Python's elapsed
                    // interval already includes the entire callback.
                    callback_clock = true;
                    spent = limit.attr("active_seconds")().cast<double>();
                    resumed = Wall::now();
                }
            }
            stop_time += Wall::now()-start;
            return stop;
        };
    }
    Metrics result{};
    Wall::time_point start, end;
    records::Handle handle;
    {
        py::gil_scoped_release release;
        input.index();
        start = Wall::now();
        handle = execute(budget,input,result,std::move(custom));
        end = Wall::now();
    }
    auto ns = [](auto duration) { return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count(); };
    stats["begin_ns"] = ns(start.time_since_epoch());
    stats["end_ns"] = ns(end.time_since_epoch());
    stats["stop_ns"] = ns(stop_time);
    stats["kernel_ns"] = ns(end-start-stop_time);
    stats["callbacks"] = callbacks;
    stats["changes"] = result.changes;
    stats["output_bytes"] = handle->store().metrics().at("written_bytes");
    stats["peak"] = budget.peak;
    stats["allocated"] = budget.allocated;
    record_actions(stats,result.clock,result.actions);
    stats["dependencies"] = py::dict("ports"_a=result.dependencies.ports,
                                      "immediate"_a=result.dependencies.immediate,
                                      "delivered"_a=result.dependencies.delivered,
                                      "retries"_a=result.dependencies.retries);
    stats["rates"] = py::dict("visited"_a=result.rates.visited, "priced"_a=result.rates.priced,
                               "batches"_a=result.rates.batches);
    stats["exact"] = py::dict("promotions"_a=result.wide,"max_bits"_a=result.bits,
                               "wide_ns"_a=result.wide_ns);
    // Sealing may itself grow the process high-water mark. Finish the
    // adapter check before the next batch member can affect this result.
    if (!limit.is_none() && handle->meta().get("failure").tag() == columns::Tag::null) {
        auto failure = limit.attr("failure")();
        if (!failure.is_none()) return failure;
    }
    return py::cast(std::move(handle));
}

py::tuple simulate(py::list batch, py::dict stats) {
    stats["calls"] = stats["calls"].cast<Id>() + 1;
    py::tuple results(batch.size());
    for (size_t i = 0; i < batch.size(); ++i) {
        auto enter = Wall::now().time_since_epoch();
        auto item = batch[i].cast<py::tuple>();
        py::dict options = item[2].cast<py::dict>();
        try {
            if (py::isinstance<py::dict>(item[0]))
                results[i] = replay(item[0].cast<py::dict>(), item[1], options);
            else results[i] = item[0];
        } catch (const std::invalid_argument& exc) {
            results[i] = contracts().attr("Failure")("INVALID_INPUT","simulation","native input","actual"_a=exc.what());
        } catch (const std::overflow_error& exc) {
            results[i] = contracts().attr("Failure")("INVALID_INPUT","simulation","numeric range","actual"_a=exc.what());
        } catch (const std::ios_base::failure& exc) {
            results[i] = contracts().attr("Failure")("INCOMPLETE","storage","simulation.observe",
                                                     "actual"_a=exc.what());
        } catch (const std::system_error& exc) {
            results[i] = contracts().attr("Failure")("INCOMPLETE","storage","simulation.record",
                                                     "actual"_a=exc.what());
        } catch (const columns::MemoryLimit& exc) {
            results[i] = contracts().attr("Failure")("INCOMPLETE","host_memory",exc.point,
                                                     "actual"_a=exc.limit,"required"_a=exc.required);
        } catch (const std::bad_alloc&) {
            results[i] = contracts().attr("Failure")("INCOMPLETE","host_memory","SimulationRun");
        }
        using Ns = std::chrono::nanoseconds;
        options["enter_ns"] = std::chrono::duration_cast<Ns>(enter).count();
        options["exit_ns"] = std::chrono::duration_cast<Ns>(Wall::now().time_since_epoch()).count();
    }
    return results;
}

}  // namespace
}  // namespace sim

void bind_simulation(py::module_& module) {
    // A frontier node contains the key and launch, a chain link and a hash.
    // Forecast its pool size class. Actual chunk growth is checked separately.
    using Entry = decltype(sim::Input::frontier)::value_type;
    module.attr("_launch_node_bytes") = std::bit_ceil(sizeof(Entry) + sizeof(void*) + sizeof(size_t));
    module.def("service_input", &sim::service_input);
    module.def("simulate", &sim::simulate);
    module.def("run_options", [](bool packed, bool compact, bool bindings, columns::Id frames,
                                 bool drain, bool theory, const py::dict& limits) {
        using namespace py::literals;
        std::optional<columns::Budget> budget;
        if (limits.size()) {
            budget = columns::Budget{limits["limit"].cast<columns::Id>(),limits["pending"].cast<columns::Id>(),
                                     limits["reserve"].cast<columns::Id>()};
        }
        auto run = sim::legacy_options(packed,compact,bindings,frames,drain,theory,budget);
        bool journal = run.recording.journal == sim::JournalMode::legacy;
        return py::dict("compressed"_a=run.compressed,"local"_a=run.local,
                        "window"_a=run.window,"empty_boundary"_a=journal,
                        "detail"_a=run.recording.detail,"summary"_a=!run.recording.detail,
                        "journal"_a=journal ? "legacy" : "none","destination"_a="memory",
                        "budget"_a=py::dict("limit"_a=run.host.limit,"pending"_a=run.host.pending,
                                            "reserve"_a=run.host.reserve));
    });
}

}  // namespace costmodel
