#pragma once

#include <shared_mutex>

#include "ops/op.hpp"

namespace costmodel::flow {

enum Method : unsigned { Infer = 1, Backward = 2, Partition = 4, Workload = 8 };

struct Definition {
    std::shared_ptr<const Schema> schema;
    std::shared_ptr<const Op> rule;
    unsigned callbacks = 0;
    std::shared_ptr<const Composition> components;
    bool builtin = false;
};

class Registry {
    mutable std::shared_mutex mutex;
    std::map<std::string, Definition> entries;

public:
    Registry();
    void add(Schema schema, std::shared_ptr<const Op>, unsigned callbacks = 0, Composition components = {});
    Definition lookup(const std::string&) const;
    Names names() const;
};

} // namespace costmodel::flow
