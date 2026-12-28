#pragma once

#include <atomic>
#include <cstdio>
#include <mutex>
#include "records/records.hpp"

namespace costmodel::records {

using columns::Input;
using columns::product;
constexpr Id page_size = FactPage::capacity;

// Each block is independently readable. Block 0 stores the root, the other
// blocks are numbered 1..ceil(changes / 256) in chronological order.
enum Column : unsigned {
    tag, offset, bytes, start, child,        // shared immutable value DAG
    time_ns, kind, instance, slot, base, payload,
    roots, instances, order, begin, positions, hashes,
    fragments, count
};
constexpr string_view column_names[] = {
    "value_tag", "value_offset", "value_bytes", "value_start", "value_child",
    "time_ns", "kind", "instance", "slot", "base", "payload",
    "roots", "instances", "order", "begin", "positions", "hashes", "fragments"
};
static_assert(std::size(column_names) == Column::count);

struct Blob {
    std::shared_ptr<const void> owner;
    string_view data;
};
struct Buffer {
    Blob block;
    Input column;
};

using BlockBytes = columns::Storage<char>;

class Store {
    struct Entry {
        Blob memory;
        Id offset, length;
    };
    std::shared_ptr<FILE> stream_;
    std::vector<Entry> entries_{1};
    Budget budget_;
    void grow();
    mutable Id cached_id_ = columns::NO_ID;
    mutable Blob cached_;
    Id written_ = 0;
    struct Accounting {
        std::atomic<Id> mapped=0, pending=0;
        Id peak=0;
    };
    std::shared_ptr<Accounting> accounting_=std::make_shared<Accounting>();
    mutable std::weak_ptr<const void> root_owner_;
    mutable string_view root_data_;
    mutable Id reads_ = 0, read_bytes_ = 0;
public:
    Store(Budget budget, bool mapped);
    ~Store();
    void append(Id number, BlockBytes data);
    void append_chunk(Id number, string_view data);
    std::shared_ptr<Store> reader(Budget budget) const;
    Blob get(Id number, Budget* requested = nullptr) const;
    Budget limits() const { return budget_; }
    Id pages() const { return entries_.size()-1; }
    void evict() const;
    std::map<std::string, Id> metrics() const;
};

using Layout = std::array<Input, Column::count>;
void dictionary(Layout& fields, const Values& values);
BlockBytes pack(Budget& budget, Id number, Id rows, Layout fields);
constexpr Id fragment_size=32, paged_flag=128;

struct Ref;
class Block {
    Blob block_;
    Layout fields_{};
    Id number_, rows_;
public:
    Block(Blob block, Id number, bool verify = false);
    Id rows() const { return rows_; }
    Id number() const { return number_; }
    Input operator[](Column c) const { return fields_[c]; }
    Buffer buffer(Column c) const { return {block_,fields_[c]}; }
    Ref at(Id i) const;
    Ref detail(Id row) const;
    Ref root(Id i) const;
    void validate() const;
};

// Same value interface as columns::Value, over read-only packed columns.
struct Ref {
    const Block* block = nullptr;
    Id id = columns::NO_ID;
    explicit operator bool() const { return block != nullptr; }
    friend bool operator==(Ref,Ref) = default;
    Tag tag() const { return block ? Tag((*block)[Column::tag][id] & ~paged_flag) : Tag::missing; }
    bool paged() const { return (*block)[Column::tag][id] & paged_flag; }
    string_view text() const {
        if (!block) return {};
        auto offsets = (*block)[Column::offset];
        auto data = (*block)[Column::bytes];
        auto begin = offsets[id], end = offsets[id+1];
        require(begin <= end && end <= data.size, "D08 text offset");
        if (begin==end) return {};
        return {reinterpret_cast<const char*>(data.data+begin),end-begin};
    }
    bool keyed() const { return tag() == Tag::map || tag() == Tag::record; }
    Id size() const {
        if (!block) return 0;
        auto starts = (*block)[Column::start];
        Id n = paged() ? (*block)[Column::child][starts[id]] : starts[id+1]-starts[id];
        return n / (keyed() ? 2 : 1);
    }
    Ref entry(Id index) const {
        auto first = (*block)[Column::start][id];
        auto links = (*block)[Column::child];
        if (!paged()) return block->at(links[first+index]);
        auto base = links[first+1+index/fragment_size];
        return block->at((*block)[Column::fragments][add(base,index%fragment_size)]);
    }
    Ref key(Id i) const {
        require(keyed() && i < size(), "D08 key");
        return entry(2*i);
    }
    Ref item(Id i) const {
        if (i >= size()) throw std::out_of_range("D08 item");
        return entry(keyed() ? 2*i+1 : i);
    }
    Ref get(string_view name) const {
        if (!keyed()) return {};
        for (Id i=0; i<size(); ++i)
            if (key(i).tag() == Tag::text && key(i).text() == name) return item(i);
        return {};
    }
    Id number() const {
        require(tag() == Tag::integer, "D08 integer");
        auto data = text();
        Id value;
        auto stop = data.data()+data.size();
        auto status = std::from_chars(data.data(), stop, value);
        require(status.ec == std::errc{} && status.ptr == stop, "D08 integer range");
        return value;
    }
};

}  // namespace costmodel::records
