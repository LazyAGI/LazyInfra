#pragma once

#include <nlohmann/json.hpp>

#include <iterator>
#include <memory>

// The ordinary nlohmann/json 3.11 and 3.12 destructor allocates a vector of
// descendants. Under a hard allocation limit even normal cleanup can therefore
// terminate the process. Specialize just the default JSON type's release hook.
// The hook is also called during failed construction, before ~basic_json runs.
template <> inline void nlohmann::json::json_value::destroy(value_t);

// Scalar equality in nlohmann/json is noexcept but allocates a temporary
// string. Opt into this overload locally on budgeted paths. Extending the
// library's overload set would also affect unrelated consumer comparisons.
namespace costmodel::flow::json_text {

inline bool operator==(const nlohmann::json& value, const char* rhs) noexcept {
    auto* text = value.get_ptr<const nlohmann::json::string_t*>();
    return text && *text == rhs;
}

inline auto equal_to(const char* text) {
    return [text](const nlohmann::json& value) { return value == text; };
}

} // namespace costmodel::flow::json_text

namespace costmodel::flow::detail {

inline void clear_descendants(nlohmann::json& root) noexcept {
    if (!root.is_structured() || root.empty()) return;
    using Json = nlohmann::json;
    Json* parents[128];
    size_t saved = 0;
    auto* node = &root;
    while (!root.empty()) {
        if (node->empty()) {
            node = saved ? parents[--saved] : &root;
            continue;
        }
        auto& last = node->back();
        if (last.is_structured() && !last.empty()) {
            // Keep only a bounded window of parents. Beyond it, restart from
            // the root after draining this suffix. Every pass removes nodes.
            if (saved == std::size(parents)) saved = 0;
            parents[saved++] = node;
            node = &last;
        } else if (node->is_array()) {
            node->get_ref<Json::array_t&>().pop_back();
        } else {
            auto& object = node->get_ref<Json::object_t&>();
            object.erase(std::prev(object.end()));
        }
    }
}

template <class T> void release_json(T* value) noexcept {
    if (!value) return;
    std::allocator<T> allocator;
    std::allocator_traits<decltype(allocator)>::destroy(allocator, value);
    allocator.deallocate(value, 1);
}

} // namespace costmodel::flow::detail

template <> inline void nlohmann::json::json_value::destroy(value_t t) {
    using namespace costmodel::flow::detail;
    if (t == value_t::object && object) {
        for (auto& item : *object) clear_descendants(item.second);
        release_json(object);
    } else if (t == value_t::array && array) {
        for (auto& item : *array) clear_descendants(item);
        release_json(array);
    } else if (t == value_t::string) {
        release_json(string);
    } else if (t == value_t::binary) {
        release_json(binary);
    }
}
