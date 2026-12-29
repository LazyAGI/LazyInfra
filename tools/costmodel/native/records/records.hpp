#pragma once

#include <map>
#include <utility>

#include "common/canonical.hpp"
#include "common/exact.hpp"
#include "simulation/execution.hpp"
#include "records/facts.hpp"

namespace costmodel::records {

using columns::Tag;
using columns::Value;
using columns::Values;
using columns::ValueBuilder;
using std::string_view;
using Pairs = std::vector<std::pair<Value, Value>>;
using Fields = std::vector<std::pair<string_view, Value>>;
using JournalCounts = std::array<Id, 11>;
static_assert(Id(Kind::receive)+1 == JournalCounts{}.size());

struct Length {
    static constexpr Id envelope = canonical::prefix.size()+1;
    Id size = 0;
    void update(string_view piece) { size = add(size,piece.size()); }
};

bool less(Value a, Value b);  // contracts.sort_key
Kind kind_of(string_view name);

// Values borrowed from another dictionary are adopted on insertion.
// Fields are sorted as map keys, records keep declaration order.
class Builder {
    ValueBuilder data_;
    Value nil_;
    struct Copy {
        Id dictionary = 0, source = columns::NO_ID, destination = columns::NO_ID;
    };
    std::vector<Copy> copied_;
public:
    explicit Builder(Budget& budget, bool journal=false) : data_(budget), nil_(data_.insert(Tag::null)) {
        if (journal) {
            constexpr size_t slots = 4096;
            try {
                auto allocation = budget.allocate("D08.copies", slots*sizeof(Copy));
                copied_.resize(slots);
            } catch (const columns::MemoryLimit&) {
                // Always allow the uncached encoder on small host budgets.
            }
        }
    }
    Value at(Id id) const { return data_.at(id); }
    Value null() const { return nil_; }
    Value boolean(bool b) { return data_.insert(Tag::boolean, b ? "true" : "false"); }
    Value integer(Id n) { return data_.insert(Tag::integer, std::to_string(n)); }
    Value integer(const Integer& n) { return data_.insert(Tag::integer, n.str()); }
    Value signed_integer(int64_t n) { return data_.insert(Tag::integer, std::to_string(n)); }
    Value text(string_view s) { return data_.insert(Tag::text, s); }
    Value ratio(const Rational& q, bool integral = false);
    Value copy(Value v);
    Value tuple(std::span<const Value> values);
    Value tuple(std::initializer_list<Value> values) { return tuple(std::span(values)); }
    Value map(Pairs pairs = {});
    // Page-local alternating IDs. The producer checks strict canonical key order.
    Value map_ids(std::span<const Id> ids, bool ordered_unique);
    Value fields(Fields fields = {});
    Value record(string_view type, const Fields& fields);
    std::shared_ptr<const Values> seal() { return data_.seal(); }
};

class Result;
using Handle = std::shared_ptr<Result>;

class Writer {
    struct State;
    std::unique_ptr<State> state_;
public:
    Writer(Budget& budget, sim::Recording mode);
    ~Writer();
    // The draft lives until a 256-event page closes. External values need
    // only be alive for each call. Retain longer-lived state in a private Builder.
    Builder& draft();
    // Explicit journal stream, independent of visible D08 changes.
    void journal(Id now, Id row, Kind kind);
    void journal(Id now, const sim::Signal& signal, Kind kind);
    std::string journal_digest() const;
    JournalCounts counts() const;
    // Only projected changes. Publish adds detail.signal to the signal table.
    // In summary mode execution-specific changes are suppressed.
    void event(Id now, Kind kind, Value execution, Value detail);
    void activity(Value execution, Value body_tags);
    void signal(Value key, Id time);
    void boundary(Value data);
    Id size() const;
    void measure();  // before the first event, only for logical host quotas
    std::array<Id,3> measured() const;  // trace, index, checkpoints
    // Required fields: plan, sequence, source, peaks, stats, time_ns, failure.
    Handle finish(Value meta);
};

}  // namespace costmodel::records
