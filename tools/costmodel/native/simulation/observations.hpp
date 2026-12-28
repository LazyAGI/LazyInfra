#pragma once

#include <charconv>
#include <fstream>

#include "simulation/physics.hpp"

namespace costmodel {

// Keep the original file buffer and error boundary. Only the numeric
// conversion changes: small fields can be rendered without locale facets.
class ObservationText {
    std::ofstream file_;

public:
    void open(const std::string& path) {
        file_.exceptions(std::ios_base::badbit | std::ios_base::failbit);
        file_.open(path);
    }

    bool is_open() const { return file_.is_open(); }
    void close() { file_.close(); }

    ObservationText& operator<<(char value) {
        if (file_.rdbuf()->sputc(value) == std::char_traits<char>::eof())
            file_.setstate(std::ios_base::badbit);
        return *this;
    }

    ObservationText& operator<<(std::string_view text) {
        auto count = static_cast<std::streamsize>(text.size());
        if (file_.rdbuf()->sputn(text.data(), count) != count)
            file_.setstate(std::ios_base::badbit);
        return *this;
    }

    ObservationText& operator<<(const char* text) { return *this << std::string_view(text); }
    ObservationText& operator<<(signed char value) { return *this << static_cast<char>(value); }
    ObservationText& operator<<(unsigned char value) { return *this << static_cast<char>(value); }
    ObservationText& operator<<(bool value) { return *this << (value ? '1' : '0'); }

    template<std::integral T>
    ObservationText& operator<<(T value) {
        char digits[std::numeric_limits<T>::digits10 + 3];
        auto result = std::to_chars(std::begin(digits), std::end(digits), value);
        return *this << std::string_view(digits, result.ptr-digits);
    }

    ObservationText& operator<<(const Exact& value) {
        if (auto s = value.small()) return *this << s->num << '/' << s->den;
        file_ << value;
        return *this;
    }
};

}  // namespace costmodel

namespace costmodel::sim {

// Optional, append-only physical observations. The reader translates interned
// resource IDs with the immutable input tables and compares per-clock batches.
class Observations {
    ObservationText out_;
    std::vector<Id> generations_;
    Arithmetic math_;
    std::map<Id,Id> resources_, devices_;
    std::map<Resource,Id> slots_;
    Id external(const std::map<Id,Id>& table, Id key) const {
        return table.contains(key) ? table.at(key) : key;
    }

    void rates(const Demands& demands) {
        for (const auto& [resource, amount] : demands) out_ << ' ' << external(resources_,resource) << ' ' << amount;
    }

public:
    Observations(const std::string& path, Id ranks) {
        if (path.empty()) return;
        generations_.resize(ranks);
        out_.open(path);
    }

    explicit operator bool() const { return out_.is_open(); }

    void labels(const Demands& capacity, std::map<Id,Id> devices,
                const std::map<Resource,Id>& order) {
        for (auto& [key,amount] : capacity) resources_.emplace(key,resources_.size());
        devices_ = std::move(devices);
        auto memory = order.at({ResourceClass::memory,0});
        for (auto [key,position] : order)
            slots_[key] = position-(position > memory);
    }

    Id slot(Resource resource) const {
        return slots_.contains(resource) ? slots_.at(resource) : resource.id;
    }

    void finish() {
        if (*this) out_.close();
    }

    template<class... Values>
    void line(Id time, std::string_view kind, Values... values) {
        out_ << time << ' ' << kind;
        ((out_ << ' ' << values), ...);
        out_ << '\n';
    }

    void join(Id now, Id row, const columns::Plan& plan, const Dependencies& deps) {
        out_ << now << " waiting " << row;
        for (Id parent : plan.predecessors(row)) out_ << ' ' << parent;
        out_ << " |";
        for (Id parent : plan.predecessors(row))
            if (!deps.published(parent)) out_ << ' ' << parent;
        out_ << '\n';
    }

    void acquire(Id now, const Request& request, const Admission& decision,
                 Id rank, int64_t priority, Id ready) {
        out_ << now << " acquire " << request.key << ' ' << rank << ' ' << priority << ' ' << ready;
        auto slots = request.slots;
        for (auto& need : slots) need.resource = slot({ResourceClass::slot,need.resource});
        std::ranges::sort(slots, {}, &SlotNeed::resource);
        for (auto slot : slots) out_ << ' ' << slot.resource << ' ' << slot.amount;
        out_ << " |";
        for (const auto& placement : decision.placements) {
            out_ << ' ' << external(devices_,placement.device) << ' ' << placement.first << ' ' << placement.issued;
            for (Id amount : placement.usage) out_ << ' ' << amount;
            for (Id position : placement.positions) out_ << ' ' << position;
        }
        out_ << '\n';
    }

    void allocate(Id now, const Block& block) {
        const auto& id = block.allocation;
        generations_.at(id.device) = id.generation;
        out_ << now << " reserve " << block.storage << ' ' << id.device << ' ' << id.segment
             << ' ' << id.generation << ' ' << block.size << ' ' << block.owner;
        for (Id signal : block.accesses) out_ << ' ' << signal;
        out_ << '\n';
    }

    void retire(Id now, const Allocation& id, Id signal, Id pending, bool owner, bool freed) {
        line(now, "retire", id.device, id.segment, id.generation, signal, freed,
             pending, owner, generations_.at(id.device));
    }

    void retire(Id now, const Allocation& id, Id signal, const Block* remaining) {
        retire(now, id, signal, remaining ? remaining->accesses.size() : 0,
               remaining && remaining->owner, !remaining);
    }

    void blocked(Id now, Id row, Id reason, const Admission& decision) {
        out_ << now << " blocked " << row << ' ' << reason;
        for (Id owner : decision.owners) out_ << ' ' << owner;
        out_ << '\n';
    }

    void settle(Id now, std::span<const Id> finished, const Dependencies& deps) {
        if (!deps.fresh.empty()) {
            out_ << now << " signals";
            for (Id signal : deps.fresh) out_ << ' ' << signal;
            out_ << " |";
            for (const auto& item : deps.wakes)
                out_ << ' ' << item.row << ' ' << item.port << ' ' << item.signal;
            out_ << '\n';
        }
        out_ << now << " depart";
        for (Id row : finished) out_ << ' ' << row;
        out_ << " |";
        for (Id signal : deps.fresh) if (signal >= deps.size()) out_ << ' ' << signal;
        out_ << '\n';
    }

    void stage(Id now, const InFlight& flight) {
        const auto& step = flight.task.steps.at(flight.index);
        out_ << now << " phase " << flight.task.row << ' ' << Id(step.part)
             << ' ' << step.duration << ' ' << step.service.weight << ' ' << step.service.cap
             << ' ' << step.service.shared_cap << ' ' << (flight.index+1 < flight.task.steps.size());
        rates(step.service.demands);
        out_ << '\n';
    }

    void price(const Notice& due, const Rate& rate, const Progress& progress) {
        out_ << progress.origin << " price " << due.execution << ' ' << progress.remaining << ' '
             << rate.speed << ' ' << due.due << ' ' << due.revision;
        rates(rate.demands);
        out_ << '\n';
    }

    void interval(Id row, const Interval& part, const Demands& demands) {
        out_ << part.end << " interval " << row << ' ' << part.start << ' ' << part.speed
             << ' ' << math_.add(part.consumed, part.remaining) << ' ' << part.remaining
             << ' ' << part.remaining.zero();
        for (const auto& [resource, amount] : demands)
            out_ << ' ' << external(resources_,resource) << ' ' << amount << ' ' << math_.mul(amount, part.speed)
                 << ' ' << math_.mul(amount, part.consumed);
        out_ << '\n';
    }
};

}  // namespace costmodel::sim
