#pragma once

#include "records/records.hpp"

namespace costmodel::records {

inline bool present(Value value) { return value && value.tag() != Tag::null; }
inline bool flag(Value value) {
    if (!present(value)) return false;
    require(value.tag() == Tag::boolean, "expected boolean");
    return value.text() == "true";
}

inline unsigned group(Tag kind) {
    switch (kind) {
        case Tag::null: return 0;
        case Tag::integer: case Tag::boolean: case Tag::rational: case Tag::floating: return 1;
        case Tag::text: return 2;
        case Tag::record: return 3;
        case Tag::tuple: case Tag::bytes: case Tag::map: return 4;
        default: throw std::invalid_argument("missing sort key");
    }
}

double floating_key(string_view text);

template<class V> Rational number(V v) {
    switch (v.tag()) {
        case Tag::boolean: return int(v.text() == "true");
        case Tag::integer: return Integer(std::string(v.text()));
        case Tag::rational: return Rational(Integer(std::string(v.item(0).text())),
                                            Integer(std::string(v.item(1).text())));
        case Tag::floating: return Rational(floating_key(v.text()));
        default: throw std::invalid_argument("numeric key");
    }
}

inline int integer_compare(string_view a, string_view b) {
    if (a.starts_with('-') != b.starts_with('-')) return a.starts_with('-') ? -1 : 1;
    int result = a.size() == b.size() ? a.compare(b) : (a.size() < b.size() ? -1 : 1);
    return a.starts_with('-') ? -result : result;
}

// Python's numeric keys compare by value, while their D01 spelling is retained.
// Distinct keys can have the same sort_key, e.g. b'A' and (65,).
template<class A, class B> int compare(A a, B b, bool identity=false) {
    if constexpr (std::is_same_v<A,B>) if (a == b) return 0;
    auto ga = group(a.tag()), gb = group(b.tag());
    if (ga != gb) return ga < gb ? -1 : 1;
    if (identity && ga!=1 && a.tag()!=b.tag()) return a.tag()<b.tag() ? -1 : 1;
    switch (ga) {
        case 0: return 0;
        case 1:
            if (a.tag() == Tag::integer && b.tag() == Tag::integer)
                return integer_compare(a.text(), b.text());
            return number(a).compare(number(b));
        case 2: return a.text().compare(b.text());
        case 3: {
            auto name = [](string_view key) { return key.substr(key.rfind('.')+1); };
            if (auto c = name(a.text()).compare(name(b.text()))) return c;
            if (identity && a.text()!=b.text()) return a.text().compare(b.text());
            break;
        }
    }
    auto length = [](auto v) { return v.tag() == Tag::bytes ? v.text().size() : v.size(); };
    auto item = [](auto v, Id i) { return v.tag() == Tag::map ? v.key(i) : v.item(i); };
    auto byte = [](auto v, Id i) { return static_cast<unsigned char>(v.text()[i]); };
    auto byte_compare = [](int n, auto v) {
        auto g = group(v.tag());
        return g == 1 ? Rational(n).compare(number(v)) : (g == 0 ? 1 : -1);
    };
    auto na = length(a), nb = length(b);
    for (Id i = 0; i < std::min(na, nb); ++i) {
        int order;
        if (a.tag() == Tag::bytes) {
            order = b.tag() == Tag::bytes ? byte(a,i)-byte(b,i) : byte_compare(byte(a,i), item(b,i));
        } else if (b.tag() == Tag::bytes) {
            order = -byte_compare(byte(b,i), item(a,i));
        } else order = compare(item(a,i), item(b,i), identity);
        if (order) return order;
        if (identity && a.tag()==Tag::map)
            if (auto c = compare(a.item(i),b.item(i),true)) return c;
    }
    return na == nb ? 0 : (na < nb ? -1 : 1);
}

inline bool equal(Value a, Value b) {
    return a==b || (a && b && !compare(a,b,true));
}

// A frozen table is ordered by sort_key, with insertion order breaking ties.
template<class At> Id find_key(Id size, At at, Value key) {
    Id low=0, high=size;
    while (low<high) {
        Id mid=low+(high-low)/2;
        if (compare(at(mid),key)<0) low=mid+1;
        else high=mid;
    }
    for (; low<size; ++low) {
        auto candidate = at(low);
        if (!compare(candidate,key,true)) return low;
        if (compare(candidate,key)) break;
    }
    return columns::NO_ID;
}

inline Id find(Value map, Value key) {
    return find_key(map.size(),[&](Id i) { return map.key(i); },key);
}

inline Value lookup(Value map, Value key) {
    Id i = find(map, key);
    return i == columns::NO_ID ? Value{} : map.item(i);
}

Value replace(Builder&, Value, const Fields&);

}  // namespace costmodel::records
