// With Boost headers on the include path, compile from tools/costmodel in Bash or Zsh.
// c++ -std=c++20 -Inative tests/physical.cpp native/simulation/{arbiter,memory,physics,rates}.cpp -o physical
// Closed plans exercise the same reactor with component and whole-graph rates.
#include "simulation/physics.hpp"

#include <iostream>
#include <sstream>

using namespace costmodel::sim;
using costmodel::Exact;
using costmodel::Arithmetic;

namespace {
using Ids = std::vector<Id>;
Exact number(Id n, Id d = 1) { return Arithmetic{}.make(n, d); }

Task operation(Id row, Id duration, Id amount = 0, Id rank = 0) {
    Task task{row, rank};
    task.activity = {Meter::compute};
    task.steps.push_back({Part::body, number(duration)});
    if (amount) task.steps.back().service.demands.push_back({0, number(amount)});
    return task;
}

MemoryRequest allocation(Id storage, Id size, Ids accesses = {}) {
    MemoryRequest request{size};
    request.ordinal = request.storage = storage;
    request.owner = accesses.empty();
    request.accesses = std::move(accesses);
    return request;
}

Device device() {
    return {2, 32, 64, 128, true, {64, 2, 4096, 1024, 2}, {32, 1, 4096, 1024, 1}};
}

struct Rig : Physics {
    std::vector<Task> tasks;
    std::map<Id, Ids> after;
    std::map<Id, std::pair<Id, Id>> changes;
    std::map<Id, Fetch> fetches;
    Ids joint;
    Guard checks;
    std::map<Id, Id> start, finish, publication;
    std::map<Id, std::map<Id, Exact>> prices;
    std::map<Id, Ids> placements;
    std::map<Id, Exact> interval_usage;
    std::map<Id, Id> live, peaks;
    std::map<Allocation, Id> allocations;
    std::map<Event, Id> count;
    std::map<Id, Id> arrivals;
    std::ostringstream log;
    bool issued = false;
    bool wave_lookup = false, missing_tail = false;

    Rig(Budget& budget, std::vector<Task> rows, bool full, bool detailed = true)
        : Physics(budget, rows.size(), detailed, full, nullptr, 0, detailed), tasks(std::move(rows)) {}

    bool running() override { return finishes < tasks.size(); }
    bool submit() override {
        if (issued) return false;
        issued = true;
        for (auto& task : tasks) {
            std::vector<Port> ports;
            for (Id signal : after[task.row]) ports.push_back({ports.size(), signal});
            deps.join(task.row, task.key, ports);
            deps.submitted(task.row);
        }
        return true;
    }
    std::span<const Id> group(Id row) override {
        if (std::ranges::find(joint, row) != joint.end()) return joint;
        return {};
    }
    Task describe(Id row) override { return tasks.at(row); }
    const Fetch* fetch(Id row) override {
        return fetches.contains(row) ? &fetches.at(row) : nullptr;
    }
    Guard prefetch(const Request&) override { return checks; }
    void lookup(Task& task, const Admission& admission) override {
        if (!wave_lookup) return;
        Id n = admission.placements.at(task.placement).issued;
        if (missing_tail && n != 4) throw Halt{"PENDING", "uncovered", task.row};
        task.steps = {{Part::launch, number(1)}, {Part::body, number(n)}, {Part::tail, number(1)}};
    }
    void on_timer(Id signal) override {
        if (!changes.contains(signal)) return;
        auto [resource, amount] = changes.at(signal);
        capacity(resource, number(amount));
    }
    void before_advance(Id due) override {
        require(due > clock.now, "clock stuck");
        interval_usage.clear();
        std::set<Resource> resources;
        for (const auto& task : tasks) {
            for (const auto& need : task.slots)
                resources.insert({ResourceClass::slot, need.resource});
            if (task.grid) resources.insert({ResourceClass::grid, task.grid->device});
        }
        for (auto resource : resources) {
            log << "lease " << clock.now << ' ' << due << ' ' << int(resource.kind) << ' ' << resource.id;
            if (resource.kind == ResourceClass::grid) log << " busy " << arbiter.busy(resource.id);
            else log << " free " << arbiter.free(resource.id);
            for (Id key : arbiter.owners(resource)) log << " holder " << key;
            log << '\n';
        }
        for (const auto& [row, flight] : flights()) {
            if (!flight.active) continue;
            const auto& progress = clock.progress(flight.token);
            for (auto [resource, amount] : flight.demands) {
                auto& total = interval_usage[resource];
                total = clock.math.add(total, clock.math.mul(amount, progress.speed));
            }
        }
        for (auto [resource, amount] : interval_usage) {
            require(clock.math.compare(amount, work.at(resource).capacity) <= 0, "excess bandwidth");
            log << "use " << clock.now << ' ' << due << ' ' << resource << ' ' << amount.rational() << '\n';
        }
    }
    void observe(Event kind, Id row, Observation data) override {
        ++count[kind];
        Id now = clock.now;
        log << "event " << now << ' ' << int(kind) << ' ' << row;
        if (kind == Event::start) start.emplace(row, now);
        if (kind == Event::finish) finish.emplace(row, now);
        if (kind == Event::publish) publication.emplace(row, now);
        if (kind == Event::phase) {
            const auto& flight = flights().at(row);
            log << " part " << int(flight.part()) << ' ' << clock.progress(flight.token).remaining.rational();
        }
        if (data.notice) log << " due " << data.notice->due << ' ' << data.notice->revision;
        if (data.rate) {
            prices[now].emplace(row, data.rate->speed);
            log << " speed " << data.rate->speed.rational() << " weight " << data.rate->weight.rational();
            for (auto d : data.rate->demands) log << " port " << d.resource << ' ' << d.amount.rational();
        }
        if (data.interval) {
            auto& interval = *data.interval;
            log << " interval " << interval.start << ' ' << interval.end << ' '
                << interval.speed.rational() << ' ' << interval.consumed.rational()
                << ' ' << interval.remaining.rational();
            for (auto d : flights().at(row).demands)
                log << " work " << d.resource << ' ' << clock.math.mul(interval.consumed, d.amount).rational();
        }
        if (data.admission) {
            log << ' ' << data.admission->status << ' ' << data.admission->reason;
            for (Id owner : data.admission->owners) log << " holder " << owner;
            if (kind == Event::residency) {
                const auto& placement = data.admission->placements.at(flights().at(row).task.placement);
                placements[row].push_back(placement.issued);
                for (Id lane : placement.positions) log << " sm " << lane;
            }
        }
        if (data.message) {
            const auto& message = *data.message;
            log << " message " << message.key << ' ' << message.payload << ' ' << message.wire;
            if (kind == Event::receive)
                require(arrivals.emplace(message.key, now).second, "duplicate receipt");
        }
        if (data.allocation) {
            auto aid = *data.allocation;
            auto& total = live[aid.device];
            if (kind == Event::allocate) {
                Id size = arbiter.memory.block(aid)->size;
                allocations.emplace(aid, size);
                total += size;
                peaks[aid.device] = std::max(peaks[aid.device], total);
            } else {
                total -= allocations.at(aid);
                allocations.erase(aid);
            }
            log << " allocation " << aid.device << ' ' << aid.segment << ' ' << aid.generation
                << " live " << total << " peak " << peaks[aid.device] << " signal " << data.signal;
        }
        log << '\n';
    }

    void pool(Id rank, Id bytes, bool blocking = false) {
        arbiter.memory.domain(rank, 0, bytes);
        arbiter.memory.pool(rank, 0, 0, {.blocking = blocking, .ideal = true});
    }
    void execute(const std::string& expected = {}) {
        try {
            run(clock, *this);
            require(expected.empty() && starts == finishes && flights().empty(), "drain");
            require(arbiter.stats.links == arbiter.stats.unlinks, "lease balance");
        } catch (const Halt& failure) {
            log << "failure " << failure.status << ' ' << failure.reason << ' ' << failure.location << '\n';
            require(failure.reason == expected, "unexpected failure");
        }
        flush();
        for (auto [device, peak] : peaks)
            require(peak == arbiter.memory.peak(device, 0), "physical peak");
        for (const auto& [resource, usage] : work)
            log << "integral " << resource << ' ' << usage.consumed.rational() << ' '
                << usage.available.rational() << '\n';
    }
};

void same(const Exact& value, Id n, Id d = 1) {
    require(!Arithmetic{}.compare(value, number(n, d)), "fraction mismatch");
}

template<class Check>
void compare(std::string name, std::vector<Task> rows, Check check) {
    std::string first;
    std::map<Id, Id> finished;
    for (bool full : {false, true}) {
        Budget budget;
        Rig rig(budget, rows, full);
        check(rig);
        std::cout << "case " << name << " full " << full << '\n' << rig.log.str();
        if (full) require(first == rig.log.str(), "local and full differ");
        else {
            first = rig.log.str();
            finished = rig.finish;
        }
    }
    Budget budget;
    Rig summary(budget, rows, false, false);
    check(summary);
    require(summary.finish == finished && !summary.count[Event::stale], "compact physical replay");
}

void timelines() {
    for (Id gate : {0, 1}) {
        auto copy = operation(1, 3);
        copy.activity = {Meter::copy};
        compare(gate ? "gate" : "independent", {operation(0, 6), copy}, [&](Rig& rig) {
            if (gate) rig.after[1] = {0};
            rig.execute();
            require(rig.finish.at(0) == 6 && rig.finish.at(1) == (gate ? 9 : 3), "wait gate");
        });
    }
    compare("share", {operation(0, 2, 10), operation(1, 4, 10)}, [](Rig& rig) {
        rig.capacity(0, number(10));
        rig.execute();
        require(rig.finish.at(0) == 4 && rig.finish.at(1) == 6, "20/40 bytes");
        same(rig.work.at(0).consumed, 60);
    });
    compare("uneven", {operation(0, 4, 10), operation(1, 4, 5)}, [](Rig& rig) {
        rig.capacity(0, number(10));
        rig.execute();
        same(rig.prices.at(0).at(0), 1, 2);
        same(rig.prices.at(0).at(1), 1);
    });
    auto a = operation(0, 2, 10), b = operation(1, 4, 10), c = operation(2, 6, 10);
    a.steps[0].service.owner = b.steps[0].service.owner = 7;
    compare("owner", {a, b, c}, [](Rig& rig) {
        rig.capacity(0, number(10));
        rig.execute();
        same(rig.prices.at(0).at(0), 1, 4);
        same(rig.prices.at(0).at(1), 1, 4);
        same(rig.prices.at(0).at(2), 1, 2);
        same(rig.work.at(0).consumed, 120);
    });
    a.steps[0].service.owner = b.steps[0].service.owner = NO_ID;
    b.steps[0].service.demands.push_back({1, number(10)});
    c.steps[0].service.demands[0].resource = 1;
    compare("bridge-raw", {a, b, c}, [](Rig& rig) {
        rig.capacity(0, number(8));
        rig.capacity(1, number(10));
        rig.execute();
        same(rig.prices.at(5).at(1), 4, 9);
        same(rig.prices.at(5).at(2), 5, 9);
    });
    // The normalized weights must all be one: solo demand/cap is 5/4 on X.
    a.steps[0].service.weight = b.steps[0].service.weight = number(5, 4);
    compare("bridge", {a, b, c}, [](Rig& rig) {
        rig.capacity(0, number(8));
        rig.capacity(1, number(10));
        rig.execute();
        same(rig.prices.at(0).at(0), 2, 5);
        same(rig.prices.at(0).at(1), 2, 5);
        same(rig.prices.at(0).at(2), 3, 5);
        same(rig.prices.at(5).at(1), 1, 2);
        same(rig.prices.at(5).at(2), 1, 2);
        same(rig.work.at(0).consumed, 60);
        same(rig.work.at(1).consumed, 100);
    });
    compare("repriced", {operation(0, 10, 10)}, [](Rig& rig) {
        rig.capacity(0, number(10));
        rig.changes = {{1, {0, 5}}, {2, {0, 10}}};
        rig.timer(1, 2);
        rig.timer(2, 6);
        rig.execute();
        require(rig.finish.at(0) == 12, "reprice");
        same(rig.work.at(0).consumed, 100);
        same(rig.work.at(0).available, 100);
    });
    compare("zero", {operation(0, 10, 10)}, [](Rig& rig) {
        rig.capacity(0, {});
        rig.changes = {{1, {0, 10}}};
        rig.timer(1, 3);
        rig.execute();
        require(rig.finish.at(0) == 13, "capacity restored");
        same(rig.work.at(0).consumed, 100);
    });
    compare("unresolved", {operation(0, 10, 10)}, [](Rig& rig) {
        rig.capacity(0, {});
        rig.execute("unresolved");
        require(!rig.clock.pending_count() && !rig.finishes, "zero speed");
    });
    compare("capacity", {operation(0, 10, 10)}, [](Rig& rig) {
        rig.execute("capacity");
    });
    std::vector<Task> rows;
    for (Id i = 0; i < 8; ++i) rows.push_back(operation(i, 2, 10, i));
    compare("simultaneous", rows, [](Rig& rig) {
        rig.capacity(0, number(10));
        for (Id i = 4; i < 8; ++i) rig.after[i] = {i-4};
        rig.execute();
        for (Id i = 0; i < 8; ++i) require(rig.finish.at(i) == (i < 4 ? 8 : 16), "atomic join/leave");
        same(rig.work.at(0).consumed, 160);
    });
}

void storage() {
    auto a = operation(0, 5), b = operation(1, 2);
    a.memory.push_back(allocation(1, 8, {0, 0}));
    b.memory.push_back(allocation(2, 8, {1}));
    compare("reuse", {a, b}, [](Rig& rig) {
        rig.pool(0, 8, true);
        rig.after[1] = {4};
        rig.timer(4, 1);
        rig.execute();
        require(rig.count[Event::blocked] == 1 && rig.start.at(1) == 5, "holder wait");
        require(rig.peaks.at(0) == 8 && rig.live.at(0) == 0, "same-tick reuse");
    });
    auto late = operation(1, 2);
    late.memory = {allocation(3, 8, {0})};
    compare("late", {operation(0, 1), late}, [](Rig& rig) {
        rig.pool(0, 8);
        rig.after[1] = {0};
        rig.execute();
        require(rig.count[Event::release] == 1 && !rig.live.at(0), "late release");
    });

    auto input = operation(0, 1000), output = operation(1, 4000);
    input.memory = {allocation(2, 32768, {0, 1})};
    output.memory = {allocation(3, 2048, {1})};
    for (Id bytes : {44031, 44032}) {
        compare("boundary"+std::to_string(bytes), {input, output}, [&](Rig& rig) {
            rig.pool(0, bytes);
            std::vector<MemoryRequest> weights{allocation(0, 1024), allocation(1, 8192)};
            auto result = rig.arbiter.memory.reserve_group(weights, false, 0);
            require(result.status == "START", "initial transaction");
            rig.track(result);
            rig.after[1] = {0};
            rig.execute(bytes == 44031 ? "physical" : "");
            if (bytes == 44031)
                require(rig.live.at(0) == 41984 && !rig.arbiter.held(1), "failed output");
            else require(rig.peaks.at(0) == 44032 && rig.finish.at(1) == 5000, "one byte edge");
        });
    }

    for (Id mode : {0, 1, 2, 3}) {
        compare("prefetch"+std::to_string(mode), {a}, [&](Rig& rig) {
            rig.pool(0, 16);
            rig.fetches[0] = {4, {5}};
            rig.timer(4, 1);
            rig.timer(5, 3);
            rig.checks.staging_bytes = mode == 1 ? 7 : 8;
            if (mode == 2) rig.checks.limits[{0, 0}] = 7;
            Probe probe{{1}};
            probe.request.memory = {allocation(4, mode == 3 ? 9 : 8)};
            rig.checks.probes.push_back(probe);
            rig.execute();
            require(rig.start.at(0) == (mode ? 3 : 1), "prefetch start");
            require(rig.count[Event::fallback] == (mode ? 1 : 0), "fallback");
            require(rig.count[Event::reserve] == (mode ? 0 : 1), "prefetch reservation");
            require(rig.peaks.at(0) == 8 && !rig.live.at(0), "shadow isolation");
        });
    }
}

void transport() {
    auto send = operation(0, 2, 10), receive = operation(1, 3, 0, 1);
    send.channel = Message{0, 0, 1, 15, 20, 10, 11};
    send.posted = 1;
    send.slots = {{0, 1}, {1, 1}, {2, 1}};
    send.activity = {Meter::comm};
    send.steps.push_back({Part::tail, number(1)});
    receive.receive = 0;
    auto direct = operation(2, 2, 10, 1);
    direct.channel = Message{1, 2, 2, 17, 20, 12, 13};
    direct.posted = direct.row;
    direct.receive = 1;
    direct.slots = {{3, 1}};
    direct.activity = {Meter::copy};
    compare("channels", {send, receive, direct, operation(3, 1), operation(4, 1)}, [](Rig& rig) {
        rig.capacity(0, number(10));
        for (Id id = 0; id < 4; ++id) rig.arbiter.capacity(id, 1);
        rig.after = {{1, {10}}, {3, {10}}, {4, {11}}};
        rig.execute();
        require(rig.messages.sent == 2 && rig.messages.received == 2, "one arrival per message");
        require(rig.messages.payload == 32 && rig.messages.wire == 40, "payload and wire");
        require(rig.arrivals.at(0) == 8 && rig.arrivals.at(1) == 4, "receive times");
        require(rig.publication.at(10) == 5 && rig.publication.at(11) == 8, "safe vs readable");
        require(rig.start.at(3) == 5 && rig.start.at(4) == 8, "endpoint gates");
        require(rig.publication.at(12) == 4 && rig.publication.at(13) == 4, "direct completion");
        same(rig.work.at(0).consumed, 40);
    });
    auto first = operation(0, 2, 10), second = operation(1, 4, 10, 1);
    first.wait = 2;
    first.record = 1;
    first.barrier = second.barrier = true;
    first.slots = second.slots = {{0, 1}};
    first.steps.push_back({Part::tail, number(4)});
    second.steps.insert(second.steps.begin(), {Part::launch, number(1)});
    auto third = operation(2, 1);
    third.slots = {{0, 1}};
    compare("joint", {first, second, third}, [](Rig& rig) {
        rig.joint = {0, 1};
        rig.capacity(0, number(10));
        rig.arbiter.capacity(0, 2);
        rig.execute();
        require(rig.start.at(0) == 0 && rig.start.at(1) == 0, "joint admission");
        require(rig.finish.at(0) == 11 && rig.finish.at(1) == 10, "slowest tail and record");
        require(rig.start.at(2) == 11 && rig.count[Event::release_lease] == 1, "joint lease");
        same(rig.work.at(0).consumed, 60);
    });
    auto fused = operation(0, 4), comm = operation(1, 6), work = operation(2, 2);
    fused.activity = {Meter::compute, Meter::comm};
    comm.activity = {Meter::comm};
    compare("activity", {fused, comm, work}, [](Rig& rig) {
        rig.execute();
        auto& meter = rig.meters.at(0);
        require(meter.fused == 4 && meter.crossed == 4 && meter.exposed == 2, "activity integral");
    });
}

void resident() {
    auto wave = operation(0, 0);
    wave.grid = Grid{0, 10, 31, 7, 127};
    wave.wait = 2;
    wave.record = 1;
    compare("waves", {wave}, [](Rig& rig) {
        rig.wave_lookup = true;
        rig.arbiter.device(0, device());
        rig.execute();
        require(rig.placements.at(0) == Ids{4, 4, 2}, "waves");
        require(rig.starts == 1 && rig.finish.at(0) == 15, "wait/launch once, tail/record once");
        require(!rig.arbiter.busy(0) && rig.arbiter.sm_time(0, 15) == 30, "SM integral");
    });
    compare("missing-tail", {wave}, [](Rig& rig) {
        rig.wave_lookup = rig.missing_tail = true;
        rig.arbiter.device(0, device());
        rig.execute("uncovered");
        require(!rig.deps.published(0), "missing service before publish");
    });
    auto interrupted = wave;
    for (Id at : {0, 1, 7}) {
        interrupted.pause = {9, at, 1, 2};
        compare("pause-wave"+std::to_string(at), {interrupted}, [](Rig& rig) {
            rig.wave_lookup = true;
            rig.arbiter.device(0, device());
            rig.execute();
            require(rig.placements.at(0) == Ids{4, 4, 2} && rig.finish.at(0) == 18, "resume current wave");
            require(rig.count[Event::saved] == 1 && rig.count[Event::resumed] == 1, "one pause per launch");
        });
    }
    wave.grid->threads = 33;
    compare("nonresident", {wave}, [](Rig& rig) {
        rig.arbiter.device(0, device());
        rig.execute("nonresident");
        require(!rig.starts && !rig.arbiter.busy(0), "failed grid must not occupy SM");
    });
    auto a = operation(0, 4), b = operation(1, 6);
    a.grid = b.grid = Grid{0, 3, 32, 8};
    compare("residency", {a, b}, [](Rig& rig) {
        rig.arbiter.device(0, device());
        rig.execute();
        require(rig.start.at(1) == 4 && rig.finish.at(1) == 10, "SM holder");
    });
    a.grid->remaining = 1;
    compare("shared-device", {a, b}, [](Rig& rig) {
        rig.joint = {0, 1};
        rig.arbiter.device(0, device());
        rig.execute();
        require(rig.placements.at(0) == Ids{1} && rig.placements.at(1) == Ids{3}, "joint grid order");
    });
    auto paused = operation(0, 9, 10), competing = operation(1, 3);
    paused.slots = competing.slots = {{0, 1}};
    paused.memory = {allocation(0, 8, {0})};
    paused.pause = {9, 3, 1, 2};
    competing.priority = 1;
    compare("yield", {paused, competing}, [](Rig& rig) {
        rig.pool(0, 8);
        rig.capacity(0, number(10));
        rig.arbiter.capacity(0, 1);
        rig.after[1] = {7};
        rig.timer(7, 1);
        rig.execute();
        require(rig.start.at(1) == 4 && rig.finish.at(1) == 7, "yield after save");
        require(rig.finish.at(0) == 15 && rig.count[Event::release] == 1, "retain paused storage");
        same(rig.work.at(0).consumed, 90);
    });
    for (Pause pause : {Pause{9, 0, 1, 2}, Pause{9, 3, 0, 0}, Pause{9, 3, 1, 2}}) {
        auto task = operation(0, 9, 10);
        task.slots = {{0, 1}};
        task.memory = {allocation(0, 8, {0})};
        task.pause = pause;
        compare("pause"+std::to_string(pause.at)+std::to_string(pause.save), {task}, [&](Rig& rig) {
            rig.pool(0, 8);
            rig.capacity(0, number(5));
            rig.arbiter.capacity(0, 1);
            rig.execute();
            require(rig.count[Event::saved] == 1 && rig.count[Event::resumed] == 1, "switch");
            require(rig.finish.at(0) == 18+pause.save+pause.restore, "saved progress");
            require(rig.count[Event::allocate] == 1 && rig.count[Event::release] == 1, "pause storage");
            require(rig.arbiter.stats.links == 2 && rig.arbiter.free(0) == 1, "reacquired slots");
            same(rig.work.at(0).consumed, 90);
        });
    }
}

void overflow_positions() {
    Budget budget;
    Arbiter arbiter(budget);
    auto machine = device();
    machine.count = 10;
    arbiter.device(0, machine);
    require(arbiter.admit({0, {}, {{0, 8, 32}}}, 0).started(), "inline positions");
    arbiter.release(0, 1);

    Request request{1, {}, {{0, 13, 32}}};
    budget.limit = 1;
    try {
        arbiter.admit(request, 1);
        throw std::logic_error("unchecked position overflow");
    } catch (const costmodel::columns::MemoryLimit& failure) {
        require(std::string_view(failure.point) == "arbiter.positions", "wrong placement limit");
    }
    require(!arbiter.held(1) && !arbiter.busy(0), "overflow rolled back");
    budget.limit = NO_ID;
    auto retry = arbiter.admit(request, 1);
    Ids expected{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2};
    require(std::ranges::equal(retry.placements.at(0).positions, expected), "overflow position order");
    arbiter.release(1, 2);
    require(!arbiter.busy(0), "overflow released");
}

void grid_limits() {
    Budget budget;
    Arbiter arbiter(budget);
    arbiter.device(0, device());
    auto one = arbiter.admit({0, {}, {{0, 1, 31, 7, 129}}}, 0);
    require(one.placements.at(0).usage == Usage{31, 1, 256, 256, 1}, "rounding");
    Grid grid{0, 4, 32};
    grid.calibrated = {1, 2};
    auto subset = arbiter.admit({1, {}, {grid}}, 0);
    require(std::ranges::equal(subset.placements.at(0).positions, Ids{0, 1}), "calibrated wave");
    arbiter.release(1, 1);
    grid.cooperative = true;
    auto waiting = arbiter.admit({2, {}, {grid}}, 1);
    require(waiting.status == "WAIT" && waiting.owners == Ids{0}, "cooperative blocked");
    grid.remaining = 5;
    require(arbiter.admit({2, {}, {grid}}, 1).reason == "cooperative", "cooperative rejected");
    grid.cooperative = false;
    grid.exclusive = true;
    grid.grid_peak = 1;
    grid.sm_count = 1;
    auto exclusive = arbiter.admit({2, {}, {grid}}, 1);
    auto& placement = exclusive.placements.at(0);
    require(std::ranges::equal(placement.positions, Ids{1}) && placement.issued == 5, "grid peak on idle SM");
    arbiter.release(2, 2);
    arbiter.release(0, 2);
    for (auto row : arbiter.lanes(0)) require(row == Usage{}, "SM accounting");
}

void memberships() {
    for (Id n : {8, 16, 32}) {
        Budget budget;
        Arbiter arbiter(budget);
        arbiter.capacity(0, n);
        for (Id key = 0; key < n; ++key)
            require(arbiter.admit({key, {{0, 1}}}, 0).started(), "attach");
        auto wait = arbiter.admit({n, {{0, 1}}}, 0);
        require(wait.status == "WAIT" && wait.owners.size() == n, "holder enumeration");
        for (Id offset = 0; offset < n; ++offset) arbiter.release((offset*5)%n, 1);
        const auto& stats = arbiter.stats;
        require(stats.links == n && stats.unlinks == n && stats.scans == n, "linear holder operations");
        require(arbiter.free(0) == n, "slot restoration");
        std::cout << "members " << n << ' ' << stats.links << ' ' << stats.unlinks << ' '
                  << stats.scans << '\n';
    }
}

void rollback() {
    Budget budget;
    Arbiter arbiter(budget);
    arbiter.capacity(0, 2);
    for (Id id : {0, 1}) {
        arbiter.device(id, device());
        arbiter.memory.domain(id, 0, 8);
        arbiter.memory.pool(id, 0, 0, {.ideal = true});
    }
    Request group{0, {{0, 2}}, {{0, 4, 32}, {1, 4, 32}}, {allocation(1, 8), allocation(2, 9)}};
    Id observed = 0;
    arbiter.memory.observe([&](const MemorySnapshot& snap) {
        require(arbiter.held(0) && !arbiter.free(0) && arbiter.busy(snap.device) == 2, "atomic observer");
        ++observed;
    });
    group.memory.back().device = 1;
    auto result = arbiter.admit(group, 0);
    require(result.reason == "physical" && !arbiter.held(0) && arbiter.free(0) == 2, "slot rollback");
    require(!observed && !arbiter.busy(0) && !arbiter.busy(1), "SM rollback");
    group.memory.back().size = 8;
    auto retry = arbiter.admit(group, 1);
    require(observed == 2 && retry.started() && retry.reservation->allocations.size() == 2, "retry");
    for (auto aid : retry.reservation->allocations) {
        require(aid.generation == 1 && aid.segment == 0 && !aid.block, "generation rollback");
        std::cout << "retry " << aid.device << ' ' << aid.generation << ' ' << aid.segment << ' '
                  << arbiter.busy(aid.device) << ' ' << arbiter.free(0) << '\n';
    }
    arbiter.release(0, 2);
    require(!arbiter.busy(0) && !arbiter.busy(1) && arbiter.free(0) == 2, "reclamation");
}

void malformed() {
    Budget budget;
    Messages matcher(budget);
    Message message{0, 1, 2, 15, 20};
    auto rejected = [](auto fn, const char* expected) {
        try { fn(); }
        catch (const Halt& stop) {
            require(stop.status == "REJECTED" && stop.reason == expected, "invalid failure");
            std::cout << "rejected " << stop.reason << '\n';
            return;
        }
        throw std::logic_error("unexpected message success");
    };
    rejected([&] { matcher.arrive(2, 0); }, "arrival");
    rejected([&] { matcher.send(2, message, 2); }, "match");
    rejected([&] { matcher.send(1, message, 3); }, "match");
    matcher.send(1, message, 2);
    rejected([&] { matcher.send(1, message, 2); }, "match");
    require(matcher.arrive(2, 0) == message, "matching arrival");
    rejected([&] { matcher.arrive(2, 0); }, "arrival");
}

}  // namespace

int main() {
    try {
        timelines();
        storage();
        transport();
        resident();
        grid_limits();
        overflow_positions();
        memberships();
        rollback();
        malformed();
    } catch (const Halt& stop) {
        std::cerr << stop.status << ' ' << stop.reason << ' ' << stop.location << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
