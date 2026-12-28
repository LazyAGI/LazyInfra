#pragma once

#include "planning/annotations.hpp"
#include "common/canonical.hpp"
#include "bindings/value_io.hpp"

namespace costmodel {

class PlanDraft {
    using Id = columns::Id;
    using Value = columns::Value;
    columns::Budget budget_;
    columns::ValueBuilder values_;
    std::vector<Id> rows_, profiles_;
    std::unordered_map<Id, Id> index_;
    bool open_ = true;

    // Bound Python references to one import page even for a large storage
    // or message table. Dictionary ID equality is still global to this plan.
    Value table(py::handle obj) {
        using columns::Tag;
        if (py::isinstance(obj, contracts().attr(attribute_name("FrozenMap")))) {
            std::vector<Id> items;
            auto count = columns::product(py::len(obj), 2);
            budget_.check("plan.map", columns::product(count, sizeof(Id)));
            items.reserve(count);
            auto rows = obj.attr(attribute_name("_rows"))();
            std::unique_ptr<ValueWriter> writer;
            for (auto pair : rows) {
                if (items.size() % 8192 == 0) writer = std::make_unique<ValueWriter>(values_);
                auto item = py::reinterpret_borrow<py::tuple>(pair);
                items.push_back(writer->write(item[0]).id);
                items.push_back(writer->write(item[1]).id);
            }
            return values_.insert(Tag::map, {}, items);
        }
        if (PyTuple_Check(obj.ptr()) && py::len(obj) > 4096) {
            std::vector<Id> children;
            budget_.check("plan.sequence", columns::product(py::len(obj), sizeof(Id)));
            children.reserve(py::len(obj));
            std::unique_ptr<ValueWriter> writer;
            for (auto item : obj) {
                if (children.size() % 4096 == 0) writer = std::make_unique<ValueWriter>(values_);
                children.push_back(writer->write(item).id);
            }
            return values_.insert(Tag::tuple, {}, children);
        }
        if (py::isinstance(obj, contracts().attr(attribute_name("SnapshotView"))))
            return table(obj.attr(attribute_name("snapshot"))());
        if (py::hasattr(obj, attribute_name("__dataclass_fields__"))) {
            auto type = py::type::of(obj);
            std::vector<Id> children;
            for (auto field : contracts().attr(attribute_name("_fields"))(type)) {
                auto name = py::reinterpret_borrow<py::object>(field);
                children.push_back(values_.insert(Tag::text, name.cast<std::string_view>()).id);
                children.push_back(table(obj.attr(name)).id);
            }
            auto name = contracts().attr(attribute_name("_record_key"))(type).cast<std::string>();
            return values_.insert(Tag::record, name, children);
        }
        return ValueWriter(values_).write(obj);
    }

public:
    explicit PlanDraft(columns::Budget budget) : budget_(budget), values_(budget_) {}

    py::list extend(py::tuple rows, py::tuple services) {
        columns::require(open_ && rows.size() <= 4096 && rows.size() == services.size(),
                         "instruction batch");
        open_ = false;
        budget_.check("plan.extend", columns::product(rows.size(), 1024));
        ValueWriter writer(values_);
        py::list indices;
        for (Id i = 0; i < rows.size(); ++i) {
            auto row = writer.write(rows[i]);
            auto service = writer.write(services[i]);
            auto [entry, added] = index_.try_emplace(service.id, profiles_.size());
            if (added) {
                profiles_.push_back(service.id);
            }
            rows_.push_back(row.id);
            indices.append(entry->second);
        }
        open_ = true;
        return indices;
    }

    std::shared_ptr<columns::Annotations> seal(py::object roots, py::tuple profiles) {
        columns::require(open_ && (rows_.empty() || profiles.empty()), "closed annotations");
        open_ = false;
        for (Id start = 0; start < profiles.size(); start += 4096) {
            ValueWriter writer(values_);
            for (Id i = start; i < std::min<Id>(start+4096, profiles.size()); ++i)
                profiles_.push_back(writer.write(profiles[i]).id);
        }
        std::vector<Id> entries;
        for (auto key : roots) {
            entries.push_back(values_.insert(columns::Tag::text, key.cast<std::string_view>()).id);
            entries.push_back(table(roots[key]).id);
        }
        Id root = values_.insert(columns::Tag::map, {}, entries).id;
        decltype(index_){}.swap(index_);
        py::gil_scoped_release release;
        auto owner = values_.seal();
        return std::make_shared<columns::Annotations>(budget_, owner, root, rows_, profiles_);
    }
};

// D05.v1 field order is supplied by the canonical record schema. Large
// fields stream directly from the sealed dictionary and key columns.
inline std::string plan_digest(const columns::BaseRows& base, py::object header) {
    auto budget = base.budget;
    columns::ValueBuilder builder(budget);
    auto record = ValueWriter(builder).write(header);
    py::gil_scoped_release release;
    canonical::Sha256 hash;
    hash.update(canonical::prefix);
    hash.update(R"(["record",)");
    canonical::write_quote(hash, record.text());
    hash.update(",[");
    for (columns::Id n = 0; n < record.size(); ++n) {
        hash.update(n ? ",[" : "[");
        auto name = record.key(n).text();
        canonical::write_quote(hash, name);
        hash.update(",");
        if (name == "order") {
            hash.update(R"(["list",[)");
            for (columns::Id i = 0; i < base.size(); ++i) {
                if (i) hash.update(",");
                canonical::write(hash, base.field(i, "id"));
            }
            hash.update("]]");
        } else if (name == "storage" || name == "messages" || name == "exchanges") {
            canonical::write(hash, base.root(name));
        } else {
            canonical::write(hash, record.item(n));
        }
        hash.update("]");
    }
    hash.update("]]]");
    return hash.hex();
}

inline py::object maybe_read(columns::Value value) {
    return value ? read_value(value) : py::none();
}

}  // namespace costmodel
