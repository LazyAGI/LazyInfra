// Static repeat adapter. Only immutable plan rows are factored. Every physical
// row owns a dependency token and competes on the same Clock as other devices.
#include <pybind11/stl.h>
#include <sstream>
#include "bindings/exact_io.hpp"
#include "simulation/physics.hpp"

namespace costmodel {
namespace sim {
namespace {
using namespace py::literals;
using Index = std::vector<Id>;
using Stamp = std::array<Id, 4>;
using Price = std::array<Id, 4>;
using Change = std::array<Id, 3>;

template<class T>
py::bytes binary(const std::vector<T>& data) {
    return py::bytes(reinterpret_cast<const char*>(data.data()), data.size()*sizeof(T));
}

struct Row {
    Id rank, profile, tag;
    Index parents, global, acquire, release, profile_by_copy;
};
struct Buffer {
    Id rank, size, uses;
    Index bytes_by_copy;
    Id bytes(Id copy) const {
        return bytes_by_copy.empty() ? size : bytes_by_copy[copy];
    }
};
struct Queue {
    Index order;
    Id position = 0, pending = 0, live = 0, peak = 0;
};

struct Repeat : Physics {
    Id width, copies, count, depth, resources, slots;
    Id shared_from = NO_ID, ranks_per_node = 1;
    std::vector<Task> profiles;
    std::vector<Row> rows;
    std::vector<Buffer> buffers;
    std::vector<Queue> queues;
    std::vector<Index> teams;
    Index team, remaining;
    std::vector<Port> ports;
    std::vector<Stamp> times;
    std::vector<Change> memory, blocks;
    std::vector<Price> prices;
    std::map<std::string, Id> speeds;

    Repeat(Budget& budget, py::dict input, Id n, Id repeat, Id ranks)
        : Physics(budget, n*repeat), width(ranks), copies(repeat), count(n),
          depth(input["depth"].cast<Id>()), resources(py::len(input["capacity"])),
          slots(py::len(input["slots"])), queues(width*copies), team(n*repeat, NO_ID),
          times(n*repeat) {
        if (input.contains("node_resources")) {
            auto layout = input["node_resources"].cast<std::pair<Id, Id>>();
            shared_from = layout.first;
            ranks_per_node = layout.second;
            require(shared_from < resources && ranks_per_node, "invalid node resources");
        }
        auto dev = input["device"].cast<py::tuple>();
        Device device{dev[0].cast<Id>(), dev[1].cast<Id>(), dev[2].cast<Id>(), dev[3].cast<Id>(),
                      dev[4].cast<bool>(), dev[5].cast<Usage>(), dev[6].cast<Usage>()};
        for (Id rank = 0; rank < queues.size(); ++rank) {
            arbiter.device(rank, device);
            Id j = 0;
            for (auto amount : input["capacity"]) {
                if (j < shared_from || rank % ranks_per_node == 0)
                    capacity(rank*resources+j, read_exact(clock.math, amount));
                ++j;
            }
            j = 0;
            for (auto amount : input["slots"])
                arbiter.capacity(rank*slots+j++, amount.cast<Id>());
        }
        for (auto item : input["profiles"]) {
            auto p = item.cast<py::tuple>();
            Task task{0, 0};
            for (auto [id, amount] : p[0].cast<std::vector<std::pair<Id, Id>>>()) {
                require(id < slots, "unknown slot");
                task.slots.push_back({id, amount});
            }
            if (!p[1].is_none()) {
                auto grid = p[1].cast<py::tuple>();
                task.grid = Grid{0, grid[0].cast<Id>(), grid[1].cast<Id>(), grid[2].cast<Id>(),
                    grid[3].cast<Id>(), 0, grid[4].cast<Id>(), NO_ID, grid[5].cast<bool>(), grid[6].cast<bool>()};
            }
            for (auto step : p[2]) {
                auto spec = step.cast<py::tuple>();
                Service service;
                for (auto entry : spec[2]) {
                    auto value = entry.cast<py::tuple>();
                    service.demands.push_back({value[0].cast<Id>(), read_exact(clock.math, value[1])});
                }
                task.steps.push_back({static_cast<Part>(spec[0].cast<Id>()),
                                      read_exact(clock.math, spec[1]), std::move(service)});
            }
            profiles.push_back(std::move(task));
        }
        for (auto item : input["rows"]) {
            auto spec = item.cast<py::tuple>();
            auto& row = rows.emplace_back(Row{spec[0].cast<Id>(), spec[1].cast<Id>(), spec[2].cast<Id>(),
                                              spec[3].cast<Index>(), spec[4].cast<Index>()});
            require(row.rank < width && row.profile < profiles.size(), "invalid repeat row");
            for (auto id : row.parents) require(id < n, "invalid parent");
            for (auto id : row.global) require(id < n, "invalid barrier");
        }
        if (input.contains("profile_rows")) {
            for (auto item : input["profile_rows"]) {
                auto [id, ids] = item.cast<std::pair<Id, Index>>();
                auto& target = rows.at(id).profile_by_copy;
                require(target.empty() && ids.size() == copies, "invalid replica profile count");
                for (Id profile : ids) require(profile < profiles.size(), "invalid replica profile");
                target = std::move(ids);
            }
        }
        auto order = input["order"].cast<Index>();
        require(order.size() == n, "invalid repeat order");
        for (Id copy = 0; copy < copies; ++copy)
            for (Id i : order)
                queues[copy*width+rows.at(i).rank].order.push_back(copy*n+i);
        for (auto item : input["groups"]) {
            auto spec = item.cast<py::tuple>();
            Id period = spec[0].cast<Id>();
            require(period && copies % period == 0, "invalid group period");
            auto members = spec[1].cast<Index>();
            for (Id copy = 0; copy < copies; copy += period) {
                auto& group = teams.emplace_back();
                for (Id i : members) {
                    Id row = copy*n+i;
                    require(i < period*n && team.at(row) == NO_ID, "conflicting collective");
                    team[row] = teams.size()-1;
                    group.push_back(row);
                }
            }
        }
        Index initial;
        for (auto item : input["storage"]) {
            auto spec = item.cast<py::tuple>();
            auto rank = spec[0].cast<Id>();
            auto bytes = spec[1].cast<Id>();
            auto readers = spec[3].cast<Index>();
            Id id = buffers.size();
            require(rank < width, "invalid memory device");
            buffers.push_back({rank, bytes, readers.size()});
            if (spec[2].is_none()) {
                initial.push_back(id);
            } else {
                rows.at(spec[2].cast<Id>()).acquire.push_back(id);
            }
            for (auto consumer : readers) rows.at(consumer).release.push_back(id);
        }
        if (input.contains("storage_bytes")) {
            for (auto item : input["storage_bytes"]) {
                auto [id, sizes] = item.cast<std::pair<Id, Index>>();
                auto& target = buffers.at(id).bytes_by_copy;
                require(target.empty() && sizes.size() == copies, "invalid replica storage sizes");
                target = std::move(sizes);
            }
        }
        // The storage stride is the final table size, including temporaries.
        for (Id copy = 0; copy < copies; ++copy) {
            for (Id id : initial) reserve(copy, id);
            for (auto& buffer : buffers) remaining.push_back(buffer.uses);
        }
        speeds["1/1"] = 0;
        prices.reserve(n*repeat);
    }

    void reserve(Id copy, Id id) {
        auto& buffer = buffers[id];
        auto rank = copy*width+buffer.rank;
        auto& queue = queues[rank];
        queue.live = add(queue.live, buffer.bytes(copy));
        queue.peak = std::max(queue.live, queue.peak);
        memory.push_back({clock.now, copy*buffers.size()+id, queue.live});
    }
    void before_start(Id row, const Admission*) override {
        auto& spec = rows[row%count];
        Id copy = row/count;
        --queues[copy*width+spec.rank].pending;
        for (auto id : spec.acquire) reserve(copy, id);
    }
    void released(Id row) override {
        Id copy = row/count;
        for (Id id : rows[row%count].release) {
            Id index = copy*buffers.size()+id;
            if (--remaining[index]) continue;
            auto& buffer = buffers[id];
            auto& queue = queues[copy*width+buffer.rank];
            require(queue.live >= buffer.bytes(copy), "release before allocation");
            queue.live -= buffer.bytes(copy);
            memory.push_back({clock.now, index, queue.live});
        }
    }
    bool running() override { return finishes < times.size(); }
    bool submit() override {
        for (auto& queue : queues) {
            while (queue.pending < depth && queue.position < queue.order.size()) {
                Id row = queue.order[queue.position++];
                ++queue.pending;
                auto& spec = rows[row%count];
                ports.clear();
                auto attach = [&](Id id) { ports.push_back({id, id}); };
                for (Id id : spec.parents) attach(row/count*count+id);
                for (Id id : spec.global)
                    for (Id copy = 0; copy < copies; ++copy) attach(copy*count+id);
                deps.join(row, row, ports);
                deps.submitted(row);
                times[row][0] = clock.now;
            }
        }
        return false;
    }
    std::span<const Id> group(Id row) override {
        if (team[row] == NO_ID) return {};
        return teams[team[row]];
    }
    Task describe(Id row) override {
        auto& spec = rows[row%count];
        Id profile = spec.profile_by_copy.empty() ? spec.profile : spec.profile_by_copy[row/count];
        Task task = profiles[profile];
        task.row = task.member = task.key = row;
        task.rank = row/count*width+spec.rank;
        task.barrier = team[row] != NO_ID;
        if (spec.tag != NO_ID) task.activity.push_back(spec.tag);
        if (task.grid) task.grid->device = task.rank;
        for (auto& need : task.slots) need.resource += task.rank*slots;
        for (auto& step : task.steps) {
            for (auto& demand : step.service.demands) {
                // Device operands are signed relative offsets, biased by width.
                auto offset = demand.resource/resources;
                auto local = offset+spec.rank;
                require(local >= width && local < width*2, "invalid resource rank");
                Id endpoint = task.rank+offset-width;
                Id port = demand.resource%resources;
                // Resolve the physical node after expanding the rank. A node may
                // span several template copies, each with independent queues.
                if (port >= shared_from) endpoint -= endpoint % ranks_per_node;
                demand.resource = endpoint*resources+port;
            }
        }
        return task;
    }
    void observe(Event event, Id row, Observation data) override {
        switch (event) {
        case Event::ready: times[row][1] = clock.now; break;
        case Event::start: times[row][2] = clock.now; break;
        case Event::finish: times[row][3] = clock.now; break;
        case Event::blocked:
            if (data.admission) blocks.push_back({clock.now, row, data.admission->resource.id});
            break;
        case Event::estimate: {
            Id speed = 0;
            if (!data.rate->speed.unit()) {
                std::ostringstream name;
                name << data.rate->speed;
                speed = speeds.try_emplace(name.str(), speeds.size()).first->second;
            }
            prices.push_back({clock.now, row, data.notice->due, speed});
            break;
        }
        default: break;
        }
    }
    void stall() override {
        std::ostringstream error;
        error << "repeat deadlock at " << clock.now << " ns after " << finishes << " rows";
        for (Id rank = 0; rank < width; ++rank) {
            auto& queue = queues[rank];
            error << " rank " << rank << " cursor " << queue.position;
            if (queue.position < queue.order.size()) error << " next " << queue.order[queue.position];
        }
        throw std::runtime_error(error.str());
    }
    py::dict output() {
        Index peaks, busy;
        for (Id rank = 0; rank < queues.size(); ++rank) {
            peaks.push_back(queues[rank].peak);
            busy.push_back(arbiter.sm_time(rank, clock.now));
        }
        std::vector<std::string> rates(speeds.size());
        for (auto& [name, id] : speeds) rates[id] = name;
        py::dict consumed;
        for (auto& [id, meter] : work) {
            std::ostringstream value;
            value << meter.consumed;
            consumed[py::int_(id)] = value.str();
        }
        return py::dict("step_ns"_a=clock.now, "peaks"_a=peaks, "sm_ns"_a=busy,
                        "times"_a=binary(times), "prices"_a=binary(prices), "speeds"_a=rates,
                        "memory"_a=binary(memory), "blocked"_a=binary(blocks), "consumed"_a=consumed,
                        "starts"_a=starts, "finishes"_a=finishes, "batches"_a=clock.stats.batches,
                        "stale"_a=clock.stats.stale, "updates"_a=clock.stats.updates);
    }
};
} // namespace

void bind_repeated(py::module_& module) {
    module.attr("repeated_variants") = 1;
    module.attr("repeated_node_resources") = 1;
    module.def("simulate_repeated", [](py::dict input) {
        Budget budget;
        budget.limit = input["limit"].cast<Id>();
        Id n = py::len(input["rows"]), repeat = input["repeat"].cast<Id>(), width = input["width"].cast<Id>();
        require(n && repeat && width && n <= NO_ID/repeat && width <= n, "invalid dimensions");
        budget.check("repeat.state", n*repeat*128);
        Repeat run(budget, input, n, repeat, width);
        try {
            py::gil_scoped_release release;
            sim::run(run.clock, run);
            run.flush();
        } catch (const Halt& halt) {
            throw std::runtime_error( halt.status + ": " + halt.reason + " at " + std::to_string(halt.location));
        }
        return run.output();
    });
}
} // namespace sim
} // namespace costmodel
