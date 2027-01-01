#pragma once

#include "search/search.hpp"

#include <bit>

namespace costmodel::search {

using Domain = std::optional<string_view>;
constexpr size_t none = std::numeric_limits<size_t>::max();

class Bits {
    vector<Index> words;
    size_t ones = 0;

  public:
    explicit Bits(size_t n, bool full = false)
        : words(n / 64 + (n % 64 != 0), full ? ~Index(0) : 0), ones(full ? n : 0) {
        if (full && n % 64) words.back() >>= 64 - n % 64;
    }
    size_t count() const { return ones; }
    bool test(size_t i) const { return words[i / 64] & (Index(1) << (i % 64)); }
    void set(size_t i) {
        ones += !test(i);
        words[i / 64] |= Index(1) << (i % 64);
    }
    void reset(size_t i) {
        ones -= test(i);
        words[i / 64] &= ~(Index(1) << (i % 64));
    }
    size_t next(size_t i = 0) const {
        size_t j = i / 64;
        if (j == words.size()) return none;
        Index w = words[j] & (~Index(0) << (i % 64));
        while (!w) {
            if (++j == words.size()) return none;
            w = words[j];
        }
        return j * 64 + std::countr_zero(w);
    }
    void combine(const Bits& other, bool intersect) {
        ones = 0;
        for (size_t j = 0; j < words.size(); ++j) {
            auto& w = words[j];
            w = intersect ? w & other.words[j] : w | other.words[j];
            ones += std::popcount(w);
        }
    }
    bool subset(const Bits& other) const {
        for (size_t j = 0; j < words.size(); ++j)
            if (words[j] & ~other.words[j]) return false;
        return true;
    }
    bool operator==(const Bits&) const = default;
    size_t hash() const {
        return std::hash<string_view>{}({reinterpret_cast<const char*>(words.data()),
                                         words.size() * sizeof(Index)});
    }
};

using Mask = std::shared_ptr<Bits>;
struct Hash {
    size_t operator()(const Mask& m) const { return m->hash(); }
};
struct Equal {
    bool operator()(const Mask& a, const Mask& b) const { return *a == *b; }
};

struct Problem {
    const Devices& cards;
    const RankRequirements& q;
    Adjacency need;
    vector<size_t> group, size;
    bool local = false;

    Problem(Devices&, const Mesh&, const vector<string>& axes, const RankRequirements&);
    Domain domain(size_t d) const { return cards[d].nvlink_domain; }
};

struct Group {
    Mask allowed;
    vector<size_t> ranks;
};

struct Node {
    Bits unplaced;
    vector<Group> groups;
    bool independent = true;

    explicit Node(size_t ranks) : unplaced(ranks) {}
};

struct State {
    const Problem& p;
    vector<Mask> mask;
    Bits free;
    vector<size_t> at;
    vector<size_t> heaviest;
    vector<Big> lower;
    vector<Domain> bound;
    vector<std::pair<size_t, size_t>> trail;
    string conflict;
    Index trials = 0, augmentations = 0, undos = 0, hits = 0, misses = 0;
    bool caching;
    std::unordered_set<string> failed;

    State(const Problem&, bool cache);
    template<class... T> bool note(const T&... parts) {
        if (conflict.empty()) {
            std::ostringstream message;
            (message << ... << parts);
            conflict = message.str();
        }
        return false;
    }
    bool allowed(size_t r, size_t d) const { return free.test(d) && mask[r]->test(d); }
    bool collect(Node&, size_t last);
    std::optional<bool> nested(Node&);
    bool paired(const Node&);
    bool bounds(const Node&, bool check_edges);
    void bind(size_t r, size_t d);
    bool memo(bool save);
    bool solve();
};

} // namespace costmodel::search
