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
    void emit(Id, Text, Id);
    void emit(Id, Text, Id, Id);
    void emit(Id, Text, Id, Id, Id);
    void emit(Id, Text, Id, const Ids&);
    void emit(Id, Text, Id, const Exact&);
    void emit(Id, Text, Id, const Notice&);
    void emit(Id, Text, Id, const Notice&, const Exact&);
    void emit(Id, Text, Id, Id, const Exact&, const Demands&);
    void emit(Id, Text, Id, Id, Id, Id, const Exact&, const Exact&, const Exact&, const Demands&);
    void emit(Id, Text, Id, const MemorySnapshot&, const Ids&);
    void emit(Id, Text, Id, const Block&);
    void emit(Id, Text, Id, const Allocation&);
    void emit(Id, Text, Id, const std::vector<Line>&, const std::vector<Line>&, Id);
    void emit(Id, Text, Id, const Placement&);
    void emit(Id, Text, Id, const Admission&);
    void emit(Id, Text, Id, const Admission&, const Ids&);
    void emit(Id, Text, Id, const Admission&, const Slots&, const Ids&);
    void emit(Id, Text, Id, const Admission&, Id, bool, const Slots&, const std::vector<MemoryRequest>&);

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
