#pragma once

#include "records/projection_input.hpp"

namespace costmodel::sim {

struct Launch;

class Projection {
    struct State;
    std::unique_ptr<State> state_;
public:
    Projection(Budget&, records::Writer&, const ProjectionInput&);
    ~Projection();
    using Text = std::string_view;
    using Kind = records::Kind;
    void emit(Id, Kind, Id);
    void emit(Id, Kind, Id, Id);
    void emit(Id, Kind, Id, Id, const Launch&);
    void emit(Id, Kind, Id, Id, Id, bool immediate = false);
    void emit(Id, Kind, Id, const Ids&);
    void emit(Id, Kind, Id, const Exact&);
    void emit(Id, Kind, Id, const Notice&);
    void emit(Id, Kind, Id, const Notice&, const Exact&);
    void emit(Id, Kind, Id, Id, const Exact&, const Demands&);
    void emit(Id, Kind, Id, Id, Id, Id, const Exact&, const Exact&, const Exact&, const Demands&);
    void emit(Id, Kind, Id, const MemorySnapshot&, const Ids&);
    void emit(Id, Kind, Id, const Block&);
    void emit(Id, Kind, Id, const Allocation&);
    void service(Id, const Launch&, Id, std::span<const Line>, const Placement*);
    void emit(Id, Kind, Id, const Placement&);
    void emit(Id, Kind, Id, const Admission&);
    void emit(Id, Kind, Id, const Admission&, const Ids&);
    void emit(Id, Kind, Id, const Admission&, const Slots&, const Ids&);
    void emit(Id, Kind, Id, const Admission&, Id, bool, const Slots&, const Claim*);

    Value boundary(Id now, Id frame, Id time, const Ids& times, const Snapshot&);
    bool checkpoint(Id now, Text kind, Id row, std::span<const Notice> heap, const Ids& owners, Id& total);
    void recover(Id row, const Launch&, Dependencies&, bool lease, bool stalled);
    void recover_block(Id row, const Admission&, bool host);
    void stall(Id now, const Pairs& tails, const Waits&, const Ids& owners);
    void budget_failure(Id seconds, Id bytes);
    void halt(Id now, Text reason, Id row, Id value);
    void binding_error(Id now, Text reason, Id row, Value actual, Value required);
    void initial_error(Id now, const Reservation&, Id storage);
    void error(Id now, const Halt&, const Ids& owners);
    records::Handle finish(Id now, const Totals&, const Waits&, const LinesByDevice&);
};

}  // namespace costmodel::sim
