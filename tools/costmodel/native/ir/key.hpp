#pragma once

#include "parallel/mesh.hpp"

namespace costmodel::flow {

// Lengths keep keys unambiguous. Local to one build, never persisted.
class Key {
    std::string data;

public:
    void add(Int value) { data.append(reinterpret_cast<const char*>(&value), sizeof(value)); }
    void add(const std::string& value) {
        add(value.size());
        data.append(value);
    }
    template <class T> void add(const std::vector<T>& values) {
        add(values.size());
        for (const auto& v : values) add(v);
    }
    void add(const TensorSpec& t) {
        add(t.shape);
        add(t.dtype);
        add(t.segments);
    }
    void add(const LocalTensorSpec& t) {
        add(t.logical);
        add(t.stage);
        add(t.padded);
        add(t.layout.size());
        for (const auto& [group, layout] : t.layout) {
            add(group);
            add(layout);
        }
    }
    template <class T> void add(const Ports<T>& ports) {
        add(ports.size());
        for (const auto& [name, v] : ports) {
            add(name);
            add(v);
        }
    }
    std::string take() { return std::move(data); }
};

} // namespace costmodel::flow
