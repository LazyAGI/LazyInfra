#include "records/record_values.hpp"

namespace costmodel::records {

bool less(Value a, Value b) { return compare(a,b) < 0; }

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
    std::vector<Id> children;
    bool keyed = v.tag() == Tag::record || v.tag() == Tag::map;
    children.reserve(columns::product(v.size(), keyed ? 2 : 1));
    for (Id i = 0; i < v.size(); ++i) {
        if (keyed) children.push_back(copy(v.key(i)).id);
        children.push_back(copy(v.item(i)).id);
    }
    return data_.insert(v.tag(), v.text(), children);
}

Value Builder::tuple(std::span<const Value> values) {
    std::vector<Id> ids;
    ids.reserve(values.size());
    for (auto value : values) ids.push_back(copy(value).id);
    return data_.insert(Tag::tuple, {}, ids);
}

Value Builder::map(Pairs pairs) {
    auto order=[](const auto& a, const auto& b) { return less(a.first,b.first); };
    if (!std::is_sorted(pairs.begin(),pairs.end(),order))
        std::stable_sort(pairs.begin(),pairs.end(),order);
    std::vector<Id> ids;
    ids.reserve(columns::product(pairs.size(), 2));
    for (auto [key,value] : pairs) {
        auto k = copy(key);
        auto v = copy(value);
        // Python assignment retains the spelling of the first equal key.
        if (!ids.empty() && compare(at(ids[ids.size()-2]), k) == 0) ids.back() = v.id;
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
    std::vector<Id> ids;
    ids.reserve(columns::product(fields.size(), 2));
    for (auto [name,value] : fields) {
        ids.push_back(text(name).id);
        ids.push_back(copy(value).id);
    }
    return data_.insert(Tag::record, type, ids);
}

}  // namespace costmodel::records
