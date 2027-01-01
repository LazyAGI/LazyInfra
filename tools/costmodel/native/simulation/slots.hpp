#pragma once

#include <queue>
#include <set>

#include <boost/heap/d_ary_heap.hpp>

#include "simulation/execution.hpp"

namespace costmodel::simulation {

// One AVL node per non-empty queue. Amounts refer to immutable class thresholds.
class Waiting {
    struct Node;
    using Tree = std::unique_ptr<Node>;
    struct Node {
        Key key;
        const Exact *threshold, *minimum;
        int height = 1;
        Tree left, right;
    };
    Tree root, spare;
    static void refresh(Node& node);
    static void rotate(Tree& tree, bool left);
    static void balance(Tree& tree);
    void insert(Tree& tree, const Key& key, const Exact& threshold);
    void erase(Tree& tree, const Key& key);

  public:
    void insert(const Key& key, const Exact& amount) { insert(root, key, amount); }
    void erase(const Key& key) { erase(root, key); }
    std::optional<Key> first_fit(const Exact& room, Counters& stats) const;
};

class Slots {
    using Source = std::optional<Index>;  // Empty for an initial request; resource ID on retry.
    using Item = std::pair<Key, Source>;
    using Heap = boost::heap::d_ary_heap<Item, boost::heap::arity<2>, boost::heap::mutable_<true>,
                                         boost::heap::compare<std::greater<Item>>>;
    struct Queue {
        std::priority_queue<Key, std::vector<Key>, std::greater<Key>> stalled;
        std::optional<Index> parked;
    };
    struct ResourceState {
        Exact available, balance;
        Waiting waiting;
        std::optional<Heap::handle_type> retry;
        std::optional<Key> expected;
        bool touched = false;
    };

    const GraphIndex& index;
    Counters& stats;
    Heap ready;
    std::set<Item> expected;
    std::set<Item>::node_type reusable;
    std::vector<ResourceState> resources;
    std::vector<Queue> queues;
    std::vector<Index> bucket;
    std::vector<bool> seen, waited;
    std::vector<Key> fresh;
    std::vector<std::optional<Heap::handle_type>> initial;
    std::vector<Index> touched;

    void touch(Index resource);
    void expect(const Key& key, Source source);
    void update(Index resource);
    void attach(Index queue, Index dimension);
    void detach(Index queue);
    void remove_front(Index queue);

  public:
    Slots(const GraphIndex& index, Counters& stats);
    static Bytes workspace(const GraphIndex& index) {
        auto bytes = host_bytes(index.source->resources.size(), sizeof(ResourceState));
        bytes = host_bytes(index.lower.size(), sizeof(Queue), bytes);
        return host_bytes(index.groups.size(), sizeof(Index) + sizeof(std::optional<Heap::handle_type>), bytes);
    }
    void submit(const Key& key);
    void observe(const TimeNs& time, Action action, const Exact& amount);
    std::optional<Key> pop(Sink& sink);
    std::optional<Index> shortage(Index group);
    bool stall(const Key& key, Index dimension);
    void grant(Index group);
    void change(Index u, const Exact& amount, bool release);
    const Exact& free(Index u) const { return resources[u].available; }
    void check_complete() const;
};

}  // namespace costmodel::simulation
