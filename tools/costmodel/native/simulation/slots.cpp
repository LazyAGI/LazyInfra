#include "simulation/slots.hpp"

namespace costmodel::simulation {

void Waiting::refresh(Node& node) {
    node.minimum = node.threshold;
    node.height = 1;
    for (auto* child : {node.left.get(), node.right.get()}) {
        if (!child) continue;
        if (*child->minimum < *node.minimum) node.minimum = child->minimum;
        node.height = std::max(node.height, child->height + 1);
    }
}

void Waiting::rotate(Tree& tree, bool left) {
    auto& child = left ? tree->right : tree->left;
    auto pivot = std::move(child);
    auto& middle = left ? pivot->left : pivot->right;
    child = std::move(middle);
    refresh(*tree);
    middle = std::move(tree);
    refresh(*pivot);
    tree = std::move(pivot);
}

void Waiting::balance(Tree& tree) {
    refresh(*tree);
    auto tilt = [](const Tree& node) {
        return (node->left ? node->left->height : 0) - (node->right ? node->right->height : 0);
    };
    const int skew = tilt(tree);
    if (skew > 1) {
        if (tilt(tree->left) < 0) rotate(tree->left, true);
        rotate(tree, false);
    } else if (skew < -1) {
        if (tilt(tree->right) > 0) rotate(tree->right, false);
        rotate(tree, true);
    }
}

void Waiting::insert(Tree& tree, const Key& key, const Exact& threshold) {
    if (!tree) {
        // Detach/attach pairs usually move an existing queue head. Keep
        // just the last unlinked node, owned by this resource and run.
        if (spare) {
            tree = std::move(spare);
            tree->key = key;
            tree->threshold = tree->minimum = &threshold;
            tree->height = 1;
        } else tree = std::make_unique<Node>(key, &threshold, &threshold);
        return;
    }
    CM_CHECK(tree->key != key, "duplicate slot queue");
    insert(key < tree->key ? tree->left : tree->right, key, threshold);
    balance(tree);
}

void Waiting::erase(Tree& tree, const Key& key) {
    CM_CHECK(tree, "missing slot queue");
    if (tree->key != key) {
        erase(key < tree->key ? tree->left : tree->right, key);
    } else if (tree->left && tree->right) {
        auto* next = tree->right.get();
        while (next->left) next = next->left.get();
        tree->key = next->key;
        tree->threshold = next->threshold;
        erase(tree->right, tree->key);
    } else {
        spare = std::move(tree);
        tree = std::move(spare->left ? spare->left : spare->right);
        return;
    }
    balance(tree);
}

std::optional<Key> Waiting::first_fit(const Exact& room, Counters& stats) const {
    auto* node = root.get();
    while (node && *node->minimum <= room) {
        ++stats.tree_visits;
        if (node->left && *node->left->minimum <= room) node = node->left.get();
        else if (*node->threshold <= room) return node->key;
        else node = node->right.get();
    }
    return {};
}

Slots::Slots(const GraphIndex& index, Counters& stats)
    : index(index), stats(stats), resources(index.source->resources.size()), queues(index.lower.size()),
      bucket(index.groups.size()), seen(bucket.size()), waited(bucket.size()), initial(bucket.size()) {
    for (Index u = 0; u < resources.size(); ++u) {
        auto& state = resources[u];
        state.available = state.balance = index.source->resources[u].capacity;
    }
    for (Index g = 0; g < bucket.size(); ++g) bucket[g] = index.groups[g].coarse;
}

void Slots::touch(Index u) {
    if (!resources[u].touched) touched.push_back(u);
    resources[u].touched = true;
}

void Slots::update(Index u) {
    auto& state = resources[u];
    auto key = state.waiting.first_fit(state.available, stats);
    if (state.retry) {
        if (key) ready.update(*state.retry, Item{*key, u});
        else {
            ready.erase(*state.retry);
            state.retry.reset();
        }
    } else if (key) state.retry = ready.push({*key, u});
}

void Slots::submit(const Key& key) {
    ++stats.requests;
    CM_CHECK(!initial[key.second], "duplicate initial request");
    initial[key.second] = ready.push({key, {}});
}

// Event-side bookkeeping is separate from the heap and its balance updates.
void Slots::observe(const TimeNs& time, Action action, const Exact& amount) {
    const auto [kind, p, u] = action;
    if (kind == Event::meet || (kind == Event::ready && !index.shape.exchange[p])) {
        const auto g = index.shape.root[p];
        CM_CHECK(!seen[g], "duplicate group readiness");
        seen[g] = true;
        fresh.emplace_back(time, g);
    } else if (kind == Event::slot_take || kind == Event::slot_free) {
        auto& balance = resources[u].balance;
        balance += kind == Event::slot_free ? amount : -amount;
        CM_CHECK(balance >= 0 && balance <= index.source->resources[u].capacity, "invalid slot trace");
        touch(u);
    }
}

void Slots::expect(const Key& key, Source source) {
    if (reusable.empty()) {
        CM_CHECK(expected.emplace(key, source).second, "duplicate request");
    } else {
        reusable.value() = {key, source};
        CM_CHECK(expected.insert(std::move(reusable)).inserted, "duplicate request");
    }
}

std::optional<Key> Slots::pop(Sink& sink) {
    for (const auto& key : fresh) {
        const auto& handle = initial[key.second];
        CM_CHECK(handle && (**handle).first == key && !(**handle).second, "lost initial request");
        expect(key, {});
    }
    fresh.clear();
    for (auto u : touched) {
        ++stats.audited;
        auto& state = resources[u];
        state.touched = false;
        CM_CHECK(state.available == state.balance, "slot balance mismatch");
        auto candidate = state.waiting.first_fit(state.balance, stats);
        CM_CHECK(bool(state.retry) == bool(candidate) && (!candidate || (**state.retry).first == *candidate),
                 "lost slot wakeup on resource ", u);
        if (state.expected) {
            reusable = expected.extract({*state.expected, u});
            CM_CHECK(!reusable.empty(), "lost expected slot request");
        }
        state.expected = candidate;
        if (candidate) expect(*candidate, u);
    }
    touched.clear();
    CM_CHECK(ready.size() == expected.size(), "request count mismatch");
    sink.observe_head(expected.empty() ? index.groups.size() : expected.begin()->first.second);
    if (ready.empty()) return {};
    const auto [key, source] = ready.top();
    CM_CHECK(ready.top() == *expected.begin(), "wrong earliest slot request");
    ready.pop();
    reusable = expected.extract(expected.begin());
    const Index g = key.second;
    CM_CHECK(waited[g] == source.has_value());
    if (!source) initial[g].reset();
    else {
        auto& state = resources[*source];
        state.retry.reset();
        state.expected.reset();
        const auto c = bucket[g];
        CM_CHECK(queues[c].parked && queues[c].stalled.top() == key);
        CM_CHECK(index.lower[c][*queues[c].parked].first == *source);
    }
    return key;
}

void Slots::detach(Index c) {
    auto& queue = queues[c];
    if (!queue.parked) return;
    const auto u = index.lower[c][*queue.parked].first;
    touch(u);
    resources[u].waiting.erase(queue.stalled.top());
    queue.parked.reset();
    update(u);
}

void Slots::attach(Index c, Index d) {
    auto& queue = queues[c];
    if (queue.stalled.empty()) return;
    const auto& [u, threshold] = index.lower[c][d];
    queue.parked = d;
    touch(u);
    resources[u].waiting.insert(queue.stalled.top(), threshold);
    update(u);
}

void Slots::remove_front(Index c) {
    const Index d = *queues[c].parked;
    detach(c);
    queues[c].stalled.pop();
    attach(c, d);
}

std::optional<Index> Slots::shortage(Index g) {
    const auto& need = index.groups[g].need;
    for (Index d = 0; d < need.size(); ++d) {
        ++stats.slot_checks;
        if (free(need[d].first) < need[d].second) return d;
    }
    return {};
}

bool Slots::stall(const Key& key, Index d) {
    const Index g = key.second;
    const Index c = bucket[g];
    const auto& [u, threshold] = index.lower[c][d];
    const Index target = free(u) < threshold ? c : index.groups[g].exact;
    if (waited[g] && target == c) {
        // The balance is below every member's need. Move the entire queue.
        detach(c);
        attach(c, d);
        return false;
    }
    const bool first = !waited[g];
    if (!first) remove_front(c);
    detach(target);
    waited[g] = true;
    bucket[g] = target;
    queues[target].stalled.push(key);
    attach(target, d);
    return first;
}

void Slots::grant(Index g) {
    if (waited[g]) remove_front(bucket[g]);
}

void Slots::change(Index u, const Exact& amount, bool release) {
    if (release) resources[u].available += amount;
    else resources[u].available -= amount;
    update(u);
}

void Slots::check_complete() const {
    CM_CHECK(ready.empty() && expected.empty() && touched.empty() && fresh.empty());
    for (const auto& queue : queues) CM_CHECK(!queue.parked && queue.stalled.empty());
    for (Index u = 0; u < resources.size(); ++u)
        CM_CHECK(free(u) == index.source->resources[u].capacity, "slot leak");
}

}  // namespace costmodel::simulation
