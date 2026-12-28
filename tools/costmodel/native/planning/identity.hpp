#pragma once

#include <map>
#include <numeric>
#include <optional>
#include <string>

#include "planning/columns.hpp"

namespace costmodel::columns {

using Fields = std::map<std::string, Input, std::less<>>;

inline Input optional(const Fields& fields, std::string_view name) {
    auto entry = fields.find(name);
    return entry == fields.end() ? Input{} : entry->second;
}

enum class KeyType : uint8_t { instruction, output, storage, domain, value };

// Keys are opaque reversible bytes, never hashes or addresses. Every ID is
// scoped to this base. The ordering of the dictionary is independent of D01
// sort order and of the order used to deliver signals.
class Identities {
    Dense types_, offsets_, bytes_, instructions_, waves_;
    Dense starts_, outputs_, inputs_;
    std::optional<Dense> exceptions_;

    static void check_offsets(const Dense& offsets, Id size, Id count) {
        require(offsets.size() == add(size, 1) && offsets[0] == 0 &&
                offsets[size] == count, "key offsets");
        for (Id i = 0; i < size; ++i)
            require(offsets[i] <= offsets[i+1], "key order");
    }

    void validate(Budget& budget, const Graph& graph) const {
        check_offsets(offsets_, types_.size(), bytes_.size());
        check_offsets(starts_, graph.size(), outputs_.size());
        require(bytes_.width() == 1 && types_.view().maximum() <= Id(KeyType::value),
                "key encoding");
        Id count = exceptions_ ? exceptions_->size() : graph.size();
        require(instructions_.size() == count && waves_.size() == graph.size() &&
                waves_.view().maximum() <= 1, "key coverage");

        auto order = allocate<Id>(budget, types_.size(), "key.order");
        std::iota(order.begin(), order.end(), Id{0});
        auto key = [&](Id i) { return std::pair(types_[i], bytes(i)); };
        std::ranges::sort(order, {}, key);
        for (Id i = 1; i < order.size(); ++i)
            require(key(order[i-1]) != key(order[i]), "duplicate dictionary key");
        std::fill(order.begin(), order.end(), 0);
        for (Id i = 0; i < count; ++i) {
            if (exceptions_) {
                Id row = (*exceptions_)[i];
                require(row < graph.size() && (!i || row > (*exceptions_)[i-1]), "key row order");
            }
            Id id = instructions_[i];
            check(id, KeyType::instruction);
            require(!order[id], "duplicate instruction");
            order[id] = 1;
        }
        Id total = 0;
        for (Id row = 0; row < graph.size(); ++row) {
            for (Id output : outputs(row)) {
                check(output, KeyType::output);
                require(order[output] != row+1, "duplicate output");
                order[output] = row+1;
            }
            total = add(total, graph.parents(row).size());
        }
        require(total == inputs_.size(), "input coverage");
        for (Id row = 0; row < graph.size(); ++row) {
            auto parents = graph.parents(row);
            for (Id j = 0; j < parents.size(); ++j)
                require(provides(parents[j], input(parents, j)), "missing producer signal");
        }
    }

public:
    static constexpr Id version = 1;
    static std::unique_ptr<const Identities> seal(Budget& budget, const Fields& data,
                                                   const Graph& graph) {
        auto first = data.lower_bound("key_");
        if (first == data.end() || !first->first.starts_with("key_")) return {};
        auto schema = optional(data, "key_version");
        require(schema.size == 1 && schema[0] == version, "key version");
        constexpr std::string_view names[] = {"type", "offset", "bytes", "instruction",
                                               "wave_valid", "start", "output", "input"};
        for (auto name : names)
            require(data.contains("key_" + std::string(name)), "missing key column");
        auto count = std::count_if(first, data.end(), [](const auto& item) {
            return item.first.starts_with("key_");
        });
        require(size_t(count) == std::size(names)+1+data.contains("key_row"), "unknown key column");
        budget.check("key.seal", sizeof(Identities));
        return std::make_unique<Identities>(budget, data, graph);
    }

    Identities(Budget& budget, const Fields& data, const Graph& graph)
        : types_(budget, data.at("key_type")), offsets_(budget, data.at("key_offset")),
          bytes_(budget, data.at("key_bytes")), instructions_(budget, data.at("key_instruction")),
          waves_(budget, data.at("key_wave_valid")), starts_(budget, data.at("key_start")),
          outputs_(budget, data.at("key_output")), inputs_(budget, data.at("key_input")) {
        if (data.contains("key_row")) exceptions_.emplace(budget, data.at("key_row"));
        validate(budget, graph);
    }

    void check(Id id, KeyType type) const {
        require(id < types_.size() && types_[id] == Id(type), "key type");
    }
    std::string_view bytes(Id id) const {
        Id first = offsets_[id], end = offsets_[id+1];
        if (first == end) return {};
        return {reinterpret_cast<const char*>(bytes_.view().data + first), end-first};
    }
    std::optional<Id> instruction(Id row) const {
        if (!exceptions_) return instructions_[row];
        Id first = 0, last = exceptions_->size();
        while (first < last) {
            Id mid = first + (last-first)/2;
            if ((*exceptions_)[mid] < row) first = mid+1;
            else last = mid;
        }
        if (first < exceptions_->size() && (*exceptions_)[first] == row)
            return instructions_[first];
        return std::nullopt;
    }
    bool has_wave(Id row) const { return waves_[row]; }
    Slice outputs(Id row) const { return {&outputs_, starts_[row], starts_[row+1]}; }
    bool provides(Id row, Id output) const {
        for (Id id : outputs(row)) if (id == output) return true;
        return false;
    }
    // Align with raw parent CSR, never the deduplicated predecessor view.
    Id input(Slice parents, Id position) const {
        require(position < parents.size(), "input position");
        return inputs_[parents.first + position];
    }
    template<class F> void layout(F visit) const {
        visit("key_type", types_);
        visit("key_offset", offsets_);
        visit("key_bytes", bytes_);
        visit("key_instruction", instructions_);
        if (exceptions_) visit("key_row", *exceptions_);
        visit("key_wave_valid", waves_);
        visit("key_start", starts_);
        visit("key_output", outputs_);
        visit("key_input", inputs_);
    }
};

}  // namespace costmodel::columns
