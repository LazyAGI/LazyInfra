// Source tests compile these probes in a separate extension.
#include <atomic>
#include <condition_variable>
#include <mutex>

#include "bindings/column.hpp"
#include "bindings/exact_io.hpp"
#include <pybind11/stl.h>

#include "simulation/execution.hpp"
#include "records/facts.hpp"
#include "records/result.hpp"
#include "bindings/value_io.hpp"
#include "memory_probe.hpp"

namespace costmodel {
namespace {

using namespace py::literals;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

int64_t timestamp() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count();
}

struct Cancelled {
    int64_t now;
};

class Cancellation {
    std::atomic_bool requested_ = false;

public:
    void cancel() { requested_.store(true, std::memory_order_release); }
    void checkpoint(int64_t now) const {
        if (requested_.load(std::memory_order_acquire)) throw Cancelled{now};
    }
};

// Keep Python owners and wrapping in the caller. Native work returns a C++
// value; exception unwinding also leaves the release scope before translation.
template<class Run, class Wrap>
py::object invoke(Run run, Wrap wrap) {
    try {
        auto result = [&] {
            py::gil_scoped_release release;
            return run();
        }();
        return wrap(std::move(result));
    } catch (const Cancelled& stopped) {
        return contracts().attr("Failure")("INCOMPLETE", "cancelled", std::to_string(stopped.now),
                                            py::arg("actual") = stopped.now);
    } catch (const std::bad_alloc&) {
        return contracts().attr("Failure")("INCOMPLETE", "host_memory", "SimulationRun");
    }
    // Other exceptions reach pybind11 with the GIL held and are never
    // classified as a model rejection.
}

inline py::tuple write_ratio(const Exact& value) {
    auto fraction = value.rational();
    return py::make_tuple(write_integer(numerator(fraction)), write_integer(denominator(fraction)));
}

class Handshake {
    std::mutex mutex_;
    std::condition_variable response_;
    std::atomic<int64_t> entered_ = 0;
    int64_t answered_ = 0;

public:
    int64_t returned = 0;
    bool gil_on_return = false;

    int64_t entered() const { return entered_.load(); }
    int64_t answered() const { return answered_; }

    void acknowledge() {
        std::lock_guard lock(mutex_);
        if (!entered()) throw std::logic_error("native scope has not started");
        answered_ = timestamp();
        response_.notify_one();
    }

    uint64_t work(std::span<const std::byte> bytes, const Cancellation& token,
                  std::string_view fault) {
        std::unique_lock lock(mutex_);
        entered_ = timestamp();
        if (!response_.wait_for(lock, 5s, [&] { return answered_ != 0; }))
            throw std::runtime_error("GIL handshake timed out");
        token.checkpoint(0);
        if (fault == "memory") throw std::bad_alloc();
        if (fault == "internal") throw std::logic_error("native probe failure");
        uint64_t total = 0;
        for (auto byte : bytes) total += std::to_integer<unsigned>(byte);
        return total;
    }
};

py::object exercise(Handshake& gate, const Column& column, const Cancellation& token,
                    const std::string& fault) {
    struct OnReturn {
        Handshake& gate;
        ~OnReturn() {
            gate.gil_on_return = PyGILState_Check();
            gate.returned = timestamp();
        }
    } check{gate};
    auto run = [&gate, data=column.bytes(), &token, &fault] {
        return gate.work(data, token, fault);
    };
    return invoke(run, [](uint64_t result) { return py::int_(result); });
}

py::dict calculate(py::handle first, py::handle second, py::handle third) {
    Arithmetic arithmetic;
    auto a = read_exact(arithmetic, first);
    auto b = read_exact(arithmetic, second);
    auto c = read_exact(arithmetic, third);
    auto mul_add = arithmetic.add(arithmetic.mul(a, b), c);
    auto result = py::dict(
        "a"_a=write_ratio(a), "b"_a=write_ratio(b), "c"_a=write_ratio(c),
        "mul_add"_a=write_ratio(mul_add), "diff"_a=write_ratio(arithmetic.sub(a, b)),
        "compare"_a=arithmetic.compare(a, b), "ceil"_a=write_ratio(arithmetic.ceil(a)),
        "deadline"_a=write_ratio(arithmetic.add(c, arithmetic.ceil(mul_add))));
    if (!b.zero()) result["quotient"] = write_ratio(arithmetic.div(a, b));
    result["stats"] = py::dict("wide_ops"_a=arithmetic.wide_ops, "wide_ns"_a=arithmetic.wide_ns,
                               "wide_values"_a=arithmetic.wide_values, "max_bits"_a=arithmetic.max_bits);
    return result;
}

struct FactPage : records::FactPage {
    using Id = columns::Id;
    using Kind = records::Kind;
    using Fact = records::Fact;
    static constexpr Id version = 1;
    Id begin_;

    FactPage(columns::Budget& budget, Id begin, Id instances, std::span<const Fact> rows)
        : records::FactPage(budget, begin, instances, rows), begin_(begin) {}

    Id size() const { return time_.size(); }
    Fact at(Id i) const {
        Id ref = instance_[i];
        return {time_[i], begin_+i, ref ? std::optional(ref-1) : std::nullopt,
                {Kind(kind_[i]), payload_[i]}};
    }
};

void bind_execution_probes(py::module_& module) {
    using namespace py::literals;
    using namespace columns;
    module.def("frame_key", [](Id cycles, Id period, Id number) {
        require(period <= 4096, "probe period");
        sim::Sequence sequence{0, cycles, period};
        auto frame = sequence.frame(number);
        return py::make_tuple(frame.cycle, frame.attempt);
    });
    auto ids = [](auto range) {
        py::list result;
        for (Id row : range) result.append(row);
        return py::tuple(result);
    };
    module.def("parents", [ids](const BaseRows& base, Id i) { return ids(base.graph.parents(i)); });
    module.def("readers", [ids](const BaseRows& base, Id i) { return ids(base.graph.readers(i)); });
    module.def("successors", [ids](const BoundRows& view, Id i) { return ids(view.plan.successors(i)); });
    module.def("sync_cost", [](const BoundRows& rows, Id i, std::array<Id, 4> unit) {
        return rows.plan.sync_cost(i, {unit[0], unit[1], unit[2], unit[3]});
    });
    module.def("issuer", [](const BoundRows& plan, Id i) { return plan.issuer(i); });
    module.def("root", [](const BaseRows& base, std::string_view name) {
        return read_value(base.root(name));
    });
    module.def("service", [](const BaseRows& base, Id i) { return read_value(base.service(i)); });
    module.def("row_ids", [](std::shared_ptr<BoundRows> rows, std::string fingerprint,
                             Id sequence, Id cycle, Id attempt, Id row) {
        sim::ExecutionPlan plan{std::move(rows), std::move(fingerprint)};
        sim::FrameKey frame{cycle, attempt};
        auto instance = [](sim::Instance id) {
            py::object key = id.instruction ? py::cast(*id.instruction) : py::make_tuple("row", id.row);
            return py::make_tuple(id.plan, id.sequence, id.frame.cycle, id.frame.attempt,
                                  id.wave, key);
        };
        py::object provides = py::none();
        if (auto& keys = plan.base().identities) {
            auto outputs = keys->outputs(row);
            py::tuple ids(outputs.size());
            for (Id i = 0; i < outputs.size(); ++i) ids[i] = py::int_(outputs[i]);
            provides = std::move(ids);
        }
        auto parents = plan.base().graph.parents(row);
        py::tuple inputs(parents.size());
        for (Id i = 0; i < inputs.size(); ++i) {
            std::optional<Id> output;
            if (auto& keys = plan.base().identities) output = keys->input(parents, i);
            inputs[i] = py::make_tuple(instance(plan.instance(sequence, frame, parents[i])), output);
        }
        return py::make_tuple(instance(plan.instance(sequence, frame, row)), provides, inputs);
    });
    py::class_<FactPage, std::shared_ptr<FactPage>>(module, "FactPage", py::module_local())
        .def("__len__", &FactPage::size)
        .def("at", [](const FactPage& page, Id i) {
            auto fact = page.at(i);
            return py::make_tuple(fact.time_ns, fact.ordinal, records::names[Id(fact.detail.kind)],
                                  fact.instance, fact.detail.row);
        })
        .def("column", [](std::shared_ptr<FactPage> page, std::string_view name) {
            const Dense* found = nullptr;
            page->layout([&](auto key, const Dense& column) {
                if (key == name) found = &column;
            });
            if (!found) throw py::key_error(std::string(name));
            return ReadOnly{page, found->view()};
        });
    module.def("fact_page", [](Id version, Id start, Id instances, py::sequence rows) {
        require(version == FactPage::version, "event version");
        require(rows.size() <= FactPage::capacity, "event page range");
        std::vector<records::Fact> facts;
        facts.reserve(rows.size());
        for (auto value : rows) {
            auto [time, ordinal, kind, instance, payload] =
                value.cast<std::tuple<Id, Id, std::string, std::optional<Id>, Id>>();
            auto code = std::ranges::find(records::names, kind);
            require(code != std::end(records::names), "event kind");
            facts.push_back({time, ordinal, instance, {records::Kind(code-records::names), payload}});
        }
        py::gil_scoped_release release;
        auto budget = sim::RunOptions{}.host;
        return std::make_shared<FactPage>(budget, start, instances, facts);
    });
}

// The test writer and the installed reader live in separate shared libraries.
// Transfer sealed bytes so that mappings are tracked by the reader's RSS ledger.
py::object reopen(const records::Result& result, bool mapped) {
    py::gil_scoped_acquire acquire;
    auto& store = result.store();
    py::list blocks;
    for (columns::Id i = 0; i <= store.pages(); ++i) {
        auto block = store.get(i);
        blocks.append(py::bytes(block.data.data(), block.data.size()));
    }
    return py::module_::import("_lazyinfra_costmodel").attr("open_result")(blocks, mapped);
}

}  // namespace

PYBIND11_MODULE(_costmodel_probes, module) {
    py::module_::import("_lazyinfra_costmodel");
    bind_memory_probe(module);
    py::class_<Cancellation>(module, "Cancellation", py::module_local())
        .def(py::init<>())
        .def("cancel", &Cancellation::cancel);
    module.def("record_replay",[](py::object record, bool mapped, bool measure) {
        using namespace records;
        Budget budget;
        ValueBuilder builder(budget);
        auto run = ValueWriter(builder).write(record);
        sim::Recording mode;
        if (mapped) mode.destination=sim::Destination::mapped;
        py::gil_scoped_release release;
        auto start = timestamp();
        Writer writer(budget,mode);
        if (measure) writer.measure();
        auto changes=run.get("changes");
        Builder tags(budget);
        auto labels=tags.tuple({tags.text("compute")});
        for (Id i=0; i<changes.size(); ++i) {
            auto c=changes.item(i);
            require(i==c.get("ordinal").number(), "D08 fact ordinal");
            if (c.get("kind").text()=="register") writer.activity(c.get("instance"),labels);
            writer.event(c.get("time_ns").number(),kind_of(c.get("kind").text()),
                         c.get("instance"),c.get("detail"));
        }
        auto boundaries=run.get("boundaries"), signals=run.get("signals");
        for (Id i=0; i<boundaries.size(); ++i) writer.boundary(boundaries.item(i));
        if (!run.get("index").size())
            for (Id i=0; i<signals.size(); ++i) writer.signal(signals.key(i),signals.item(i).number());
        if (measure) {
            Id total=0;
            for (Id i=0; i<changes.size(); ++i) total+=canonical::encode(changes.item(i)).size();
            std::array<Id,3> expected{total,canonical::encode(run.get("index")).size(),
                                    canonical::encode(boundaries).size()};
            require(expected==writer.measured(), "D08 logical quota");
        }
        auto result=writer.finish(run);
        return std::make_pair(reopen(*result, mapped),timestamp()-start);
    }, "record"_a,"mapped"_a,"measure"_a=false);
    module.def("record_sample",[](columns::Id n, bool mapped, bool detail) {
        using namespace records;
        Budget budget;
        sim::Recording mode{detail,sim::JournalMode::legacy,
                            mapped ? sim::Destination::mapped : sim::Destination::memory};
        py::gil_scoped_release release;
        Writer writer(budget,mode);
        Builder values(budget);
        auto zero=values.integer(0), nil=values.null(), plan=values.text("sample");
        auto key=values.record("costmodel.contracts.InstructionId",{
            {"rank",zero},{"stage",values.text("fwd")},{"layer",nil},{"operation",values.text("x")},
            {"call",zero},{"block",nil},{"purpose",values.text("compute")}});
        auto execution=values.record("costmodel.contracts.ExecutionId",{
            {"config",plan},{"sequence",zero},{"cycle",zero},{"attempt",zero},
            {"microbatch",nil},{"instruction",key}});
        auto start=timestamp();
        for (Id i=0; i<n; ++i) {
            writer.journal(i,i,Kind::ready);
            if (detail) {
                auto& page=writer.draft();
                writer.event(i,Kind::ready,execution,page.fields({{"value",page.integer(i)}}));
            }
        }
        auto digest=writer.journal_digest();
        auto record=writer.finish(values.fields({{"plan",plan},{"sequence",zero},
            {"source",values.text("synthetic")},{"peaks",values.map()},
            {"stats",values.fields({{"event_digest",values.text(digest)}})},
            {"time_ns",values.integer(n)},{"failure",nil}}));
        return std::make_pair(reopen(*record, mapped),timestamp()-start);
    }, "n"_a,"mapped"_a,"detail"_a);
    module.def("record_journal",[](const std::vector<std::tuple<columns::Id,columns::Id,std::string>>& rows) {
        using namespace records;
        Budget budget;
        Writer writer(budget,{false,sim::JournalMode::legacy});
        for (const auto& [time,row,name] : rows) writer.journal(time,row,kind_of(name));
        return std::make_pair(writer.counts(),writer.journal_digest());
    });
    bind_execution_probes(module);
    py::class_<Handshake>(module, "Handshake", py::module_local())
        .def(py::init<>())
        .def_property_readonly("entered", &Handshake::entered)
        .def_property_readonly("answered", &Handshake::answered)
        .def_readonly("returned", &Handshake::returned)
        .def_readonly("gil_on_return", &Handshake::gil_on_return)
        .def("acknowledge", &Handshake::acknowledge)
        .def("exercise", &exercise);
    module.def("calculate", &calculate);
}

}  // namespace costmodel
