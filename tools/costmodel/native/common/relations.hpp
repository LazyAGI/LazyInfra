#pragma once

#include "common/dense.hpp"

namespace costmodel::columns {

inline void require(bool valid, const char* detail) {
    if (!valid) throw std::invalid_argument(detail);
}

// The common case merges two target-ordered segments and one stream link.
// A bound schedule can add a segment of gates. Input order is preserved when
// reading predecessors; only the reverse direction compares delivery keys.
struct Relations {
    std::array<Slice, 3> parts;
    Id link;
    const Dense* keys;
    const Dense* repeated = nullptr;

    struct Cursor {
        std::array<Slice, 3> parts;
        Id link;
        const Dense* keys;
        const Dense* repeated;
        unsigned selected = 3;
        Id value = NO_ID;

        void select() {
            selected = 3;
            value = link;
            for (unsigned j = 0; j < parts.size(); ++j) {
                if (!parts[j].size()) continue;
                Id next = parts[j][0];
                if (!keys) {
                    selected = j;
                    value = next;
                    return;
                }
                auto key = [&](Id row) {
                    return std::pair(keys->size() ? (*keys)[row] : row, row);
                };
                if (value == NO_ID || key(next) < key(value)) {
                    selected = j;
                    value = next;
                }
            }
        }
        Id operator*() const { return value; }
        void operator++() {
            Id previous = value;
            do {
                if (selected == 3) link = NO_ID;
                else ++parts[selected].first;
                if (repeated && selected == 0) {
                    while (parts[0].size() && (*repeated)[parts[0].first]) ++parts[0].first;
                }
                select();
            } while (keys && value == previous);
        }
        bool operator!=(std::default_sentinel_t) const { return value != NO_ID; }
    };
    Cursor begin() const {
        Cursor cursor{parts, link, keys, repeated};
        cursor.select();
        return cursor;
    }
    std::default_sentinel_t end() const { return {}; }
};

class Graph {
    Dense offset_, parents_, reads_, out_, targets_, readers_, keys_;
    Dense ordered_start_, ordered_, repeated_;
    Dense logical_start_, logical_;

    // Named read ports may use their producers in a different order than
    // the logical dependency list. Store only non-identity permutations.
    void logical_order(Budget& budget, Input rows, Input items) {
        if (!rows.size) {
            require(!items.size, "logical coverage");
            return;
        }
        logical_start_ = Dense(budget, size(), items.size);
        logical_ = Dense(budget, items);
        Dense marked(budget, size(), rows.size);
        Id cursor = 0;
        for (Id j = 0; j < rows.size; ++j) {
            Id row = rows[j];
            require(row < size() && (!j || rows[j-1] < row), "logical row");
            require(cursor < items.size, "logical span");
            logical_start_.set(row, cursor+1);
            Id count = items[cursor++];
            require(count && count <= items.size - cursor, "logical span");
            Id unique = 0;
            for (Id p : parents(row)) {
                if (marked[p] != j+1) ++unique;
                marked.set(p, j+1);
            }
            require(unique == count, "logical count");
            for (Id n = 0; n < count; ++n) {
                Id p = items[cursor++];
                require(p < size() && marked[p] == j+1, "logical producer");
                marked.set(p, 0);
            }
        }
        require(cursor == items.size, "logical coverage");
    }

    bool ordered(Id row) const {
        auto monotone = [&](Slice segment) {
            for (Id j = 1; j < segment.size(); ++j)
                if (keys_[segment[j]] < keys_[segment[j-1]]) return false;
            return true;
        };
        return monotone(readers(row)) && monotone(controls(row));
    }

    void order_delivery(Budget& budget) {
        Id total = 0, longest = 0;
        for (Id i = 0; i < size(); ++i) {
            if (ordered(i)) continue;
            Id count = out_[i+1] - out_[i];
            total += count;
            longest = std::max(longest, count);
        }
        if (!total) return;
        ordered_start_ = Dense(budget, size(), total, 4);
        ordered_ = Dense(budget, total, size(), 4);
        auto scratch = allocate<Id>(budget, longest, "delivery.sort");
        Id pos = 0;
        for (Id i = 0; i < size(); ++i) {
            if (ordered(i)) continue;
            ordered_start_.set(i, pos + 1);
            Id count = out_[i+1] - out_[i];
            for (Id j = 0; j < count; ++j) scratch[j] = targets_[out_[i] + j];
            std::sort(scratch.begin(), scratch.begin() + count, [&](Id a, Id b) {
                return std::pair(keys_[a], a) < std::pair(keys_[b], b);
            });
            for (Id j = 0; j < count; ++j) ordered_.set(pos++, scratch[j]);
        }
    }

public:
    Graph(Budget& budget, Input offset, Input parents, Input reads, Input sort_keys = {},
          bool ordered_ports = false, Input logical_rows = {}, Input logical_ids = {})
        : offset_(budget, offset, 4), parents_(budget, parents, 4), reads_(budget, reads),
          out_(budget, add(reads.size, 1), parents.size, 4),
          targets_(budget, parents.size, reads.size, 4), readers_(budget, reads.size, 0),
          keys_(budget, sort_keys) {
        require(offset.size == add(size(), 1) && offset[0] == 0 &&
                offset[size()] == parents.size, "CSR offsets");
        require(!sort_keys.size || sort_keys.size == size(), "delivery keys");
        {
            Dense seen(budget, size(), size(), 4);
            for (Id row = 0; row < size(); ++row) {
                Id first = offset[row], last = offset[row+1];
                require(first <= last && last <= parents.size && reads[row] <= last - first,
                        "CSR read prefix");
                for (Id j = first; j < last; ++j) {
                    Id source = parents[j];
                    require(source < size() && source != row, "parent row");
                    if (seen[source] == row + 1) {
                        // An ordered operand can read the same backing twice.
                        // Keep every access and publish the completion only once.
                        require(ordered_ports, "use signal ports for repeated sources");
                        if (!repeated_.size()) repeated_ = Dense(budget, parents.size, 1);
                        repeated_.set(j, 1);
                    }
                    seen.set(source, row + 1);
                    out_.set(source+1, out_[source+1] + 1);
                    if (j - first < reads[row]) {
                        Id count = readers_[source] + 1;
                        readers_.grow(budget, count);
                        readers_.set(source, count);
                    }
                }
            }
        }
        {
            Dense cursor(budget, size(), parents.size, 4);
            for (Id i = 0; i < size(); ++i) {
                out_.set(i+1, add(out_[i], out_[i+1]));
                cursor.set(i, out_[i]);
            }
            // Two linear passes reuse the same cursor for reads then controls.
            for (bool data : {true, false}) {
                for (Id i = 0; i < size(); ++i) {
                    Id middle = offset[i] + reads[i];
                    Id first = data ? offset[i] : middle;
                    Id last = data ? middle : offset[i+1];
                    for (Id j = first; j < last; ++j) {
                        Id source = parents[j];
                        targets_.set(cursor[source], i);
                        cursor.set(source, cursor[source] + 1);
                    }
                }
            }
        }
        if (sort_keys.size) order_delivery(budget);
        logical_order(budget, logical_rows, logical_ids);
        budget.check("graph.seal");
    }
    Id size() const { return reads_.size(); }
    Slice parents(Id i) const { return {&parents_, offset_[i], offset_[i+1]}; }
    std::pair<Slice, const Dense*> logical(Id i) const {
        Id start = logical_start_.size() ? logical_start_[i] : 0;
        if (start) return {{&logical_, start, start+logical_[start-1]}, nullptr};
        return {parents(i), repeated()};
    }
    Slice readers(Id i) const {
        Id first = out_[i];
        return {&targets_, first, first + readers_[i]};
    }
    Slice controls(Id i) const { return {&targets_, out_[i] + readers_[i], out_[i+1]}; }
    const Dense& keys() const { return keys_; }
    const Dense* repeated() const { return repeated_.size() ? &repeated_ : nullptr; }
    Relations successors(Id i) const {
        Id start = ordered_start_.size() ? ordered_start_[i] : 0;
        if (start) {
            Slice sorted{&ordered_, start-1, start-1 + out_[i+1] - out_[i]};
            return {{sorted, {}, {}}, NO_ID, &keys_};
        }
        Slice data = readers(i);
        Slice control{&targets_, data.last, out_[i+1]};
        return {{data, control, {}}, NO_ID, &keys_};
    }
    const Dense& reads() const { return reads_; }
    const Dense& reader_count() const { return readers_; }
    template<class F> void layout(F visit) const {
        visit("offset", offset_);
        visit("parents", parents_);
        visit("reads", reads_);
        visit("out_offset", out_);
        visit("target", targets_);
        visit("read_count", readers_);
        visit("sort_key", keys_);
        visit("delivery_start", ordered_start_);
        visit("delivery", ordered_);
        if (repeated_.size()) visit("repeated", repeated_);
        if (logical_.size()) {
            visit("logical_start", logical_start_);
            visit("logical", logical_);
        }
    }
};

}  // namespace costmodel::columns
