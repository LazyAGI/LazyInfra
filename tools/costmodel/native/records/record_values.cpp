#include <cmath>
#include <locale.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif
#include "records/record_values.hpp"

namespace costmodel::records {

// std::stod rejects finite subnormals on ERANGE. Older macOS deployments
// lack floating-point from_chars.
double floating_key(string_view input) {
    static const std::unique_ptr<std::remove_pointer_t<locale_t>,decltype(&freelocale)>
        locale(newlocale(LC_NUMERIC_MASK,"C",nullptr),freelocale);
    require(bool(locale), "numeric locale");
    std::string text(input);
    char* end;
    auto value = strtod_l(text.c_str(),&end,locale.get());
    require(!text.empty() && end==text.c_str()+text.size() && std::isfinite(value), "floating key");
    return value;
}

bool less(Value a, Value b) { return compare(a,b) < 0; }

Value replace(Builder& b, Value value, const Fields& changes) {
    Fields items;
    items.reserve(value.size());
    for (Id i = 0; i < value.size(); ++i) {
        auto name = value.key(i).text();
        Value item = value.item(i);
        for (auto& [k, replacement] : changes)
            if (name == k) item = replacement;
        items.emplace_back(name, item);
    }
    return b.record(value.text(), items);
}

Kind kind_of(string_view name) {
    auto position = std::ranges::find(names, name);
    require(position != std::end(names), "event kind");
    return Kind(position-std::begin(names));
}

Value Builder::ratio(const Rational& q, bool integral) {
    auto num = integer(numerator(q));
    if (integral && denominator(q) == 1) return num;
    return data_.insert(Tag::rational, {}, std::array{num.id, integer(denominator(q)).id});
}

Value Builder::copy(Value v) {
    if (v.store == nil_.store) return v;
    require(bool(v), "missing record value");
    Copy* entry = nullptr;
    if (!copied_.empty()) {
        auto slot = (v.store->identity()*131 + v.id) % copied_.size();
        entry = &copied_[slot];
        if (entry->dictionary == v.store->identity() && entry->source == v.id)
            return data_.at(entry->destination);
    }
    bool keyed = v.tag() == Tag::record || v.tag() == Tag::map;
    auto children = data_.child_buffer(columns::product(v.size(), keyed ? 2 : 1));
    for (Id i = 0; i < v.size(); ++i) {
        if (keyed) children.push_back(copy(v.key(i)).id);
        children.push_back(copy(v.item(i)).id);
    }
    auto result = data_.insert(v.tag(), v.text(), children);
    if (entry) *entry = {v.store->identity(), v.id, result.id};
    return result;
}

Value Builder::tuple(std::span<const Value> values) {
    auto ids = data_.child_buffer(values.size());
    for (auto value : values) ids.push_back(copy(value).id);
    return data_.insert(Tag::tuple, {}, ids);
}

Value Builder::map(Pairs pairs) {
    auto order=[](const auto& a, const auto& b) { return less(a.first,b.first); };
    if (!std::is_sorted(pairs.begin(),pairs.end(),order))
        std::stable_sort(pairs.begin(),pairs.end(),order);
    auto ids = data_.child_buffer(columns::product(pairs.size(), 2));
    for (auto [key,value] : pairs) {
        auto k = copy(key);
        auto v = copy(value);
        // Python assignment retains the spelling of the first equal key.
        auto match = ids.size();
        for (auto pos = ids.size(); pos && !compare(at(ids[pos-2]),k); pos-=2) {
            if (equal(at(ids[pos-2]),k)) {
                match = pos-1;
                break;
            }
        }
        if (match<ids.size()) ids[match] = v.id;
        else {
            ids.push_back(k.id);
            ids.push_back(v.id);
        }
    }
    return data_.insert(Tag::map, {}, ids);
}

Value Builder::map_ids(std::span<const Id> ids, bool ordered_unique) {
    if (ordered_unique) return data_.insert(Tag::map, {}, ids);
    require(ids.size()%2 == 0, "map key/value pairs");
    Pairs pairs;
    pairs.reserve(ids.size()/2);
    for (size_t i=0; i<ids.size(); i+=2)
        pairs.emplace_back(at(ids[i]),at(ids[i+1]));
    return map(std::move(pairs));
}

Value Builder::fields(Fields fields) {
    Pairs rows;
    rows.reserve(fields.size());
    for (auto [name,value] : fields) rows.emplace_back(text(name),value);
    return map(std::move(rows));
}

Value Builder::record(string_view type, const Fields& fields) {
    auto ids = data_.child_buffer(columns::product(fields.size(), 2));
    for (auto [name,value] : fields) {
        ids.push_back(text(name).id);
        ids.push_back(copy(value).id);
    }
    return data_.insert(Tag::record, type, ids);
}

}  // namespace costmodel::records
