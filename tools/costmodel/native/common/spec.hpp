#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/check.hpp"
#include "common/json.hpp"

namespace costmodel::flow {

using Json = nlohmann::json;
using Int = std::int64_t;
using Shape = std::vector<Int>;
using Names = std::vector<std::string>;
using Layout = std::map<std::string, std::string>;
using Compute = std::map<std::string, Int>;

template <class Range, class T> bool has(const Range& items, const T& value) {
    return std::find(items.begin(), items.end(), value) != items.end();
}

inline bool has(const Json& items, const char* value) {
    return std::any_of(items.begin(), items.end(), json_text::equal_to(value));
}

inline void append(Names& dst, const Names& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

// Port order is semantic. These small tables typically have one to four entries.
template <class T> class Ports {
    std::vector<std::pair<std::string, T>> entries;
    auto find(const std::string& name) const {
        return std::find_if(begin(), end(), [&](const auto& p) { return p.first == name; });
    }

public:
    Ports() = default;
    Ports(std::initializer_list<std::pair<std::string, T>> pairs) {
        for (auto& [key, item] : pairs) {
            CM_CHECK(!contains(key), "duplicate port ", key);
            entries.emplace_back(key, item);
        }
    }
    auto begin() { return entries.begin(); }
    auto end() { return entries.end(); }
    auto begin() const { return entries.begin(); }
    auto end() const { return entries.end(); }
    bool operator==(const Ports&) const = default;
    bool empty() const { return entries.empty(); }
    size_t size() const { return entries.size(); }
    bool contains(const std::string& name) const { return find(name) != end(); }
    const T& at(const std::string& name) const {
        auto it = find(name);
        CM_CHECK(it != end(), "unknown port ", name);
        return it->second;
    }
    T& at(const std::string& name) { return const_cast<T&>(std::as_const(*this).at(name)); }
    T& operator[](const std::string& name) {
        for (auto& [key, v] : entries)
            if (key == name) return v;
        return entries.emplace_back(name, T{}).second;
    }
    Names keys() const {
        Names result;
        for (const auto& item : entries) result.push_back(item.first);
        return result;
    }
};

Int divide(Int n, Int p, std::source_location where = std::source_location::current());
Int prod(const Shape&);
Int checked_mul(Int a, Int b);
Int checked_add(Int a, Int b);
Int bits(const std::string& dtype);
Int nbytes(Int elements, const std::string& dtype);
bool floating(const std::string& dtype);
inline std::string grad_dtype(const std::string& dtype) {
    return dtype == "fp4" || dtype == "fp8" ? "bf16" : dtype;
}
Shape strides(const Shape&);

struct TensorSpec {
    Shape shape;
    std::string dtype = "bf16";
    Shape segments;
    bool operator==(const TensorSpec&) const = default;
    void check() const;
    Int width() const {
        CM_CHECK(!shape.empty(), "expected a feature dimension");
        return shape.back();
    }
    std::string sequence_axis() const {
        return shape.size() >= 3 || (shape.size() == 2 && !floating(dtype)) ? "S1" : "S0";
    }
    TensorSpec with_shape(Shape dims, std::string type = "") const;
    TensorSpec width(Int n, std::string type = "") const;
};

} // namespace costmodel::flow
