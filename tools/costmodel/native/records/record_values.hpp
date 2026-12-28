#pragma once

#include "records/records.hpp"

namespace costmodel::records {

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

template<class V> Rational number(V v) {
    switch (v.tag()) {
        case Tag::boolean: return int(v.text() == "true");
        case Tag::integer: return Integer(std::string(v.text()));
        case Tag::rational: return Rational(Integer(std::string(v.item(0).text())),
                                            Integer(std::string(v.item(1).text())));
        case Tag::floating: return Rational(std::stod(std::string(v.text())));
        default: throw std::invalid_argument("numeric key");
    }
}

inline int integer_compare(string_view a, string_view b) {
    if (a.starts_with('-') != b.starts_with('-')) return a.starts_with('-') ? -1 : 1;
    int result = a.size() == b.size() ? a.compare(b) : (a.size() < b.size() ? -1 : 1);
    return a.starts_with('-') ? -result : result;
}

// Python's numeric keys compare by value, while their D01 spelling is retained.
template<class A, class B> int compare(A a, B b) {
    if constexpr (std::is_same_v<A,B>) if (a == b) return 0;
    auto ga = group(a.tag()), gb = group(b.tag());
    if (ga != gb) return ga < gb ? -1 : 1;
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
        } else order = compare(item(a,i), item(b,i));
        if (order) return order;
    }
    return na == nb ? 0 : (na < nb ? -1 : 1);
}

}  // namespace costmodel::records
