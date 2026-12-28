#pragma once

#include "records/projection_values.hpp"
#include "bindings/value_io.hpp"

namespace costmodel::sim {

// The allocator fixtures have no instruction graph. Use the same symbol
// dictionary and D08 projection as a run, with integer reader tokens.
struct PoolNames final : ProjectionInput {
    columns::ValueBuilder names;
    Value values;

    PoolNames(Budget& budget, py::tuple labels) : names(budget) {
        values = ValueWriter(names).write(labels);
        meta.summary = false;
    }
    Value symbol(Id id) const override { return values.item(id); }
    Value signal(Builder& b, Id id) const override { return id == NO_ID ? b.null() : b.integer(id); }
    Value storage(Builder& b, Id) const override { return b.null(); }
    Id acquire(Id) const override { return NO_ID; }
    Value port(Id) const override { throw std::logic_error("no ports"); }
    Value execution(Builder&, Id) const override { throw std::logic_error("no owner"); }
    Value services(Id) const override { throw std::logic_error("no services"); }
    Value error(Builder&, Id, Id) const override { throw std::logic_error("no error table"); }
    RowInfo row(Builder&, Id) const override { throw std::logic_error("no instructions"); }
    UpdateInfo frame(Builder&, Id, bool) const override { throw std::logic_error("no updates"); }
};

struct PoolProbe {
    std::shared_ptr<Budget> budget = std::make_shared<Budget>();
    std::shared_ptr<PoolNames> names;
    Memory memory{*budget};

    PoolProbe(Id capacity, py::tuple labels, std::vector<bool> ideal)
        : names(std::make_shared<PoolNames>(*budget, labels)) {
        memory.domain(0, 0, capacity);
        for (Id i = 0; i < ideal.size(); ++i) {
            memory.pool(0, 0, i + 2, {.ideal = ideal[i]});
        }
    }
    py::object reserve(Id size, Id pool, Ids accesses) {
        MemoryRequest request{.size = size, .pool = pool + 2, .kind = 1, .accesses = std::move(accesses)};
        auto reservation = memory.reserve_group(std::span(&request, 1));
        Builder b(*budget);
        return read_value(projection::Encode{b, *names}.reservation(reservation));
    }
    bool release(Id pool, Id segment, Id block, Id generation, std::optional<Id> access) {
        return memory.release({0, 0, pool + 2, segment, block, generation}, 0, access.value_or(NO_ID));
    }
    py::object snapshot(Id now) const {
        Builder b(*budget);
        return read_value(projection::Encode{b, *names}.memory(memory.snapshot(0, 0, now), b.tuple({})));
    }
};

}  // namespace costmodel::sim

namespace costmodel {

inline void bind_memory_probe(py::module_& module) {
    using sim::PoolProbe;
    py::class_<PoolProbe>(module, "Memory")
        .def(py::init<sim::Id, py::tuple, std::vector<bool>>())
        .def("reserve", &PoolProbe::reserve)
        .def("release", &PoolProbe::release)
        .def("snapshot", &PoolProbe::snapshot)
        .def("copy", [](const PoolProbe& probe) { return std::make_unique<PoolProbe>(probe); })
        .def_property_readonly("peak", [](const PoolProbe& probe) { return probe.memory.peak(0, 0); });
}

}  // namespace costmodel
