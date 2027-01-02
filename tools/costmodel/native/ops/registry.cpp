#include "ops/registry.hpp"
#include <mutex>

namespace costmodel::flow {

void Registry::add(Schema schema, std::shared_ptr<const Op> rule, unsigned callbacks,
                   Composition components) {
    schema.check();
    if (schema.implementation.empty()) schema.implementation = schema.name;
    CM_CHECK(rule, "missing native implementation ", schema.name);
    auto name = schema.name;
    Definition def{std::make_shared<const Schema>(std::move(schema)), std::move(rule), callbacks};
    if (!components.empty()) def.components = std::make_shared<const Composition>(std::move(components));
    std::unique_lock lock(mutex);
    CM_CHECK(entries.try_emplace(name, std::move(def)).second, "duplicate Op ", name);
}

Definition Registry::lookup(const std::string& name) const {
    std::shared_lock lock(mutex);
    auto it = entries.find(name);
    CM_CHECK(it != entries.end(), "unknown Op ", name);
    return it->second;
}

Names Registry::names() const {
    std::shared_lock lock(mutex);
    Names result;
    for (auto& entry : entries) result.push_back(entry.first);
    return result;
}

} // namespace costmodel::flow
