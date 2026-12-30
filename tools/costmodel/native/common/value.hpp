#pragma once

#include <atomic>
#include <charconv>
#include <optional>
#include <string>
#include <unordered_map>

#include "common/relations.hpp"
#include "common/storage.hpp"

namespace costmodel::columns {

// IDs belong to one immutable dictionary. References are valid while the
// dictionary (or, during construction, the builder) is alive.
enum class Tag : uint8_t {
    missing, null, boolean, integer, floating, text, bytes, rational, tuple, map, record
};

class Values;

inline Id parse_integer(std::string_view data, const char* error) {
    require(!data.empty(), error);
    Id result;
    auto end = data.data()+data.size();
    auto status = std::from_chars(data.data(), end, result);
    require(status.ec == std::errc{} && status.ptr == end, error);
    return result;
}

struct Value {
    const Values* store = nullptr;
    Id id = NO_ID;

    explicit operator bool() const { return store != nullptr; }
    Tag tag() const;
    std::string_view text() const;
    Id size() const;
    Value item(Id position) const;
    Value key(Id position) const;
    Value get(std::string_view name) const;
    // Borrowed only until the next draft insertion or seal.
    std::span<const Id> draft_children() const;
    Id number() const {
        require(tag() == Tag::integer, "expected integer");
        return parse_integer(text(), "integer range");
    }
    friend bool operator==(Value, Value) = default;
};

class Values {
    friend class ValueBuilder;
    friend struct Value;
    inline static std::atomic<Id> next_identity_{1};
    const Id identity_ = next_identity_.fetch_add(1, std::memory_order_relaxed);

    // The mutable interning index never survives sealing. Offsets and
    // dictionary links are narrowed independently at that boundary.
    struct Index {
        IndexMemory memory;
        std::pmr::unordered_multimap<size_t, Id> rows{&memory};
        explicit Index(Budget& budget) : memory(budget, "values.index") {}
    };
    struct Draft {
        Storage<uint8_t> tags;
        Storage<Id> offsets{0}, starts{0}, children;
        Storage<std::byte> bytes;
        std::optional<Index> index;
    };
    std::unique_ptr<Draft> draft_ = std::make_unique<Draft>();
    Dense tags_, offsets_, bytes_, starts_, children_;

    Id start(Id i) const { return draft_ ? draft_->starts.at(i) : starts_[i]; }
    Id offset(Id i) const { return draft_ ? draft_->offsets.at(i) : offsets_[i]; }
    Id child(Id i) const { return draft_ ? draft_->children.at(i) : children_[i]; }

public:
    // Draft addresses can be recycled as soon as a journal page closes.
    // IDs already interned in this dictionary keep their meaning across seal.
    Id identity() const { return identity_; }
    Id size() const { return draft_ ? draft_->tags.size() : tags_.size(); }
    Value at(Id i) const {
        if (i >= size()) throw std::out_of_range("value id");
        return {this, i};
    }
    template<class F> void layout(F visit) const {
        visit("value_tag", tags_);
        visit("value_offset", offsets_);
        visit("value_bytes", bytes_);
        visit("value_start", starts_);
        visit("value_child", children_);
    }
};

inline Tag Value::tag() const {
    if (!store) return Tag::missing;
    return Tag(store->draft_ ? store->draft_->tags.at(id) : store->tags_[id]);
}

inline std::string_view Value::text() const {
    if (!store) return {};
    auto start = store->offset(id), length = store->offset(id+1) - start;
    if (!length) return {};
    auto raw = store->draft_ ? store->draft_->bytes.data() : store->bytes_.view().data;
    return {reinterpret_cast<const char*>(raw + start), length};
}

inline Id Value::size() const {
    if (!store) return 0;
    Id count = store->start(id+1) - store->start(id);
    return tag() == Tag::map || tag() == Tag::record ? count/2 : count;
}

inline std::span<const Id> Value::draft_children() const {
    if (!store || !store->draft_) return {};
    auto first=store->start(id);
    return std::span<const Id>(store->draft_->children).subspan(first,store->start(id+1)-first);
}

inline Value Value::key(Id i) const {
    require(tag() == Tag::map || tag() == Tag::record, "expected keyed value");
    if (i >= size()) throw std::out_of_range("key index");
    return store->at(store->child(store->start(id) + 2*i));
}

inline Value Value::item(Id i) const {
    if (i >= size()) throw std::out_of_range("value index");
    if (tag() == Tag::map || tag() == Tag::record) i = 2*i+1;
    return store->at(store->child(store->start(id) + i));
}

inline Value Value::get(std::string_view name) const {
    auto kind = tag();
    if (kind != Tag::map && kind != Tag::record) return {};
    // A record stores alternating key and value IDs. Decode its bounds once.
    auto end = store->start(id+1);
    for (Id j = store->start(id); j+1 < end; j += 2) {
        auto field = store->at(store->child(j));
        if (field.tag() == Tag::text && field.text() == name)
            return store->at(store->child(j+1));
    }
    return {};
}

class ValueBuilder {
    Budget& budget_;
    std::shared_ptr<Values> values_;

    template<class T>
    void reserve(Storage<T>& data, Id n) {
        if (n <= data.capacity()) return;
        auto capacity = std::max(n, add(data.capacity(), 1+data.capacity()/2));
        auto bytes = product(capacity, sizeof(T));
        auto allocation = budget_.allocate("values.grow", storage_bytes(bytes));
        data.reserve(capacity);
        auto count = data.size();
        data.resize(capacity);
        touch_pages(data.data(), bytes, product(count, sizeof(T)));
        data.resize(count);
    }

public:
    explicit ValueBuilder(Budget& budget) : budget_(budget) {
        budget_.check("values.draft", sizeof(Values) + sizeof(Values::Draft));
        values_ = std::make_shared<Values>();
        values_->draft_->index.emplace(budget_);
    }
    Budget& budget() const { return budget_; }
    Value at(Id i) const { return values_->at(i); }

    std::vector<Id> child_buffer(Id count, const char* point = nullptr) {
        // Small lists use the current page. Admit larger tables before reserve.
        if (point || count > 4096) budget_.check(point ? point : "values.children", product(count, sizeof(Id)));
        std::vector<Id> children;
        children.reserve(count);
        return children;
    }

    Value insert(Tag tag, std::string_view text = {}, std::span<const Id> children = {}) {
        require(bool(values_->draft_), "closed value draft");
        require(tag > Tag::missing && tag <= Tag::record, "value type");
        require(tag != Tag::rational || children.size() == 2, "rational pair");
        require((tag != Tag::record && tag != Tag::map) || children.size()%2 == 0,
                "value pairs");
        require(tag >= Tag::rational || children.empty(), "scalar children");
        auto& d = *values_->draft_;
        Id count = d.tags.size();
        size_t hash = std::hash<std::string_view>{}(text) ^ size_t(tag);
        for (Id child : children) {
            require(child < count, "value child");
            hash ^= child + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        auto [begin, end] = d.index->rows.equal_range(hash);
        for (; begin != end; ++begin) {
            Id i = begin->second;
            Value candidate = at(i);
            if (candidate.tag() == tag && candidate.text() == text &&
                std::equal(children.begin(), children.end(),
                           d.children.begin()+d.starts[i], d.children.begin()+d.starts[i+1]))
                return candidate;
        }
        // A caller may be copying text from a value in this same draft.
        std::string stable;
        auto length = add(d.bytes.size(), text.size());
        auto base = reinterpret_cast<const char*>(d.bytes.data());
        std::less<const char*> less;
        if (!d.bytes.empty() && !text.empty() &&
                !less(text.data(), base) && less(text.data(), base + d.bytes.size())) {
            auto allocation = budget_.allocate("values.copy", text.size());
            stable.assign(text);
            text = stable;
        }
        reserve(d.tags, add(count, 1));
        reserve(d.starts, add(count, 2));
        reserve(d.offsets, add(count, 2));
        reserve(d.children, add(d.children.size(), children.size()));
        reserve(d.bytes, length);
        if ((count & 1023) == 0) budget_.check("values.index", 1024 * 64);
        if (count + 1 > d.index->rows.bucket_count()) {
            auto capacity = product(count+1, 2);
            auto allocation = budget_.allocate("values.buckets", product(capacity, 2*sizeof(void*)));
            d.index->rows.reserve(capacity);
        }
        d.index->rows.emplace(hash, count);
        d.tags.push_back(uint8_t(tag));
        auto bytes = std::as_bytes(std::span(text));
        d.bytes.insert(d.bytes.end(), bytes.begin(), bytes.end());
        d.offsets.push_back(length);
        d.children.insert(d.children.end(), children.begin(), children.end());
        d.starts.push_back(d.children.size());
        return at(count);
    }

    std::shared_ptr<const Values> seal() {
        require(bool(values_->draft_), "closed value draft");
        auto d = std::move(values_->draft_);
        d->index.reset();
        values_->tags_ = Dense(budget_, Input(std::as_bytes(std::span(d->tags)), 1));
        Input bytes(d->bytes, 1);
        bytes.transfer = &d->bytes;
        values_->bytes_ = Dense(budget_, bytes);
        values_->offsets_ = Dense(budget_, Input(d->offsets));
        values_->starts_ = Dense(budget_, Input(d->starts));
        values_->children_ = Dense(budget_, Input(d->children));
        return values_;
    }
};

}  // namespace costmodel::columns
