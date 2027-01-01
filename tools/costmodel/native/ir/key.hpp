#pragma once

#include "ir/model.hpp"

namespace costmodel::flow {

// Allocate the final size once. Growing a temporary across a library boundary can
// bypass the host allocator's release hook on libc++.
inline std::string output_wire(const std::string& path, size_t index) {
    auto suffix = std::to_string(index);
    std::string wire(path.size() + suffix.size() + 1, ':');
    path.copy(wire.data(), path.size());
    suffix.copy(wire.data() + path.size() + 1, suffix.size());
    return wire;
}

// Lengths keep keys unambiguous. Local to one build, never persisted.
class Key {
    std::string data;

    // A runtime-sized append can grow the string inside libc++ after a fixed-size
    // append allocated it in the extension. Keep both ends of each growth local
    // so the allocator can release its lease. take() still moves the final buffer.
    void append(const char* bytes, size_t count) {
        if (count > data.capacity() - data.size()) {
            CM_CHECK(count <= data.max_size() - data.size(), "key size overflow");
            size_t growth = data.capacity() <= data.max_size() / 2 ? data.capacity() * 2 : data.max_size();
            std::string larger(std::max(data.size() + count, growth), '\0');
            data.copy(larger.data(), data.size());
            larger.resize(data.size());
            data.swap(larger);
        }
        data.append(bytes, count);
    }

public:
    void add(Int value) { append(reinterpret_cast<const char*>(&value), sizeof(value)); }
    void add(const std::string& value) {
        add(value.size());
        append(value.data(), value.size());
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
        add(t.row_segments);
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

inline std::string logical_key(const Node& n, const Ports<TensorSpec>& xs) {
    Key k;
    k.add(n.op);
    k.add(n.args.dump());
    k.add(xs);
    return k.take();
}

inline std::string backward_key(const Node& n) {
    Key k;
    k.add(n.logical_id.index);
    k.add(n.need);
    k.add(n.dy);
    return k.take();
}

// Identity belongs to the model, independent of whether this pass reuses results.
// Loaded and independently computed declarations must also agree on the output.
template <class T> class TemplatesByKey {
    using Ptr = std::shared_ptr<const T>;
    struct Entry {
        Id<T> id;
        Ptr result;
    };
    std::unordered_multimap<std::string, Entry> entries;

  public:
    Id<T> identify(std::string key, Ptr& result, bool share) {
        auto [it, end] = entries.equal_range(key);
        for (; it != end; ++it) {
            if (*result != *it->second.result) continue;
            if (share) result = it->second.result;
            return it->second.id;
        }
        Id<T> id{entries.size()};
        entries.emplace(std::move(key), Entry{id, result});
        return id;
    }

    Id<T> resolve(std::string key, Ptr& result, bool reuse, Counter& stats, auto compute) {
        if (reuse) {
            if (auto it = entries.find(key); it != entries.end()) {
                ++stats.hits;
                result = it->second.result;
                return it->second.id;
            }
        }
        result = compute();
        return identify(std::move(key), result, reuse);
    }
};

} // namespace costmodel::flow
