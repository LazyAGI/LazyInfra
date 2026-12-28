#include "simulation/memory.hpp"

#include <map>
#include <set>

#include "simulation/dependencies.hpp"

namespace costmodel::sim {

bool Reservation::operator==(const Reservation& other) const {
    return status == other.status && allocations == other.allocations && reason == other.reason &&
           holders == other.holders && location == other.location && required == other.required &&
           returns == other.returns && (actual == other.actual ||
                                      (actual && other.actual && *actual == *other.actual));
}

namespace {

using Arena = std::pmr::memory_resource;
using Location = std::pair<Id, Id>;
using Address = std::pair<Id, Id>;
using Hole = std::array<Id, 3>;  // length, segment, offset

struct LocationHash {
    size_t operator()(Location key) const noexcept {
        return key.first * 0x9e3779b97f4a7c15ULL + key.second;
    }
};

// Count only the nodes visited by the actual lower_bound, not tree maintenance.
struct Search {
    Id size;
    Id& steps;
};
struct BySize {
    using is_transparent = void;
    bool operator()(const Hole& a, const Hole& b) const { return a < b; }
    bool operator()(const Hole& a, Search b) const {
        ++b.steps;
        return a[0] < b.size;
    }
    bool operator()(Search a, const Hole& b) const { return a.size < b[0]; }
};

using Sizes = std::pmr::set<Hole, BySize>;
using Addresses = std::pmr::map<Address, Id>;
using Segments = std::pmr::map<Id, Id>;

struct Pool {
    PoolPolicy policy;
    Id reserved = 0, in_use = 0;
    Sizes sizes;
    Addresses addresses;
    Segments segments;  // ideal segments are implicit in their one live block

    Pool(PoolPolicy policy, Arena* space)
        : policy(policy), sizes(space), addresses(space), segments(space) {}
    Pool(const Pool& src, Arena* space)
        : policy(src.policy), reserved(src.reserved), in_use(src.in_use),
          sizes(src.sizes, space), addresses(src.addresses, space), segments(src.segments, space) {}

    std::optional<Hole> best(Id size, MemoryStats& stats) const {
        Id steps = 0;
        auto it = sizes.lower_bound(Search{size, steps});
        ++stats.searches;
        stats.comparisons += steps;
        stats.max_steps = std::max(stats.max_steps, steps);
        if (it == sizes.end()) return {};
        return *it;
    }

    void insert(Hole hole) {
        auto [length, segment, offset] = hole;
        auto it = addresses.emplace(Address{segment, offset}, length).first;
        try {
            sizes.insert(hole);
        } catch (...) {
            addresses.erase(it);
            throw;
        }
    }

    void erase(Hole hole) {
        auto [length, segment, offset] = hole;
        addresses.erase({segment, offset});
        sizes.erase(hole);
    }

    // Only immediate address neighbours in this segment can be coalesced.
    // Allocate the new size node before removing either old extent.
    void recycle(Id segment, Id offset, Id size) {
        auto right = addresses.lower_bound({segment, offset});
        auto left = right == addresses.begin() ? addresses.end() : std::prev(right);
        bool merge_right = right != addresses.end() && right->first == Address{segment, offset + size};
        bool merge_left = left != addresses.end() && left->first.first == segment &&
                          left->first.second + left->second == offset;
        if (merge_right) size += right->second;
        if (merge_left) {
            offset = left->first.second;
            size += left->second;
            sizes.insert({size, segment, offset});
            sizes.erase({left->second, segment, offset});
            left->second = size;
        } else {
            insert({size, segment, offset});
        }
        if (merge_right) erase({right->second, segment, right->first.second});
    }
};

struct Totals {
    Id reserved = 0, in_use = 0, requested = 0, outside = 0, pinned = 0;
    Id generation = 0, next_segment = 0;
    Id total() const { return reserved + outside; }
};

struct Domain {
    Id capacity, pinned_limit;
    Totals now;
    Id peak, live_peak, pinned_peak, peak_time = 0;
    std::pmr::map<Id, Pool> pools;
    std::pmr::unordered_map<Id, Block> blocks;
    std::pmr::unordered_map<Id, Id> storage;
    // Only versions with repeated signals need individual port cancellation.
    std::pmr::unordered_map<Id, std::vector<Id>> aliases;

    Domain(Id capacity, Id fixed, Id pinned, Id fixed_pinned, Arena* space)
        : capacity(capacity), pinned_limit(pinned), now{0, 0, 0, fixed, fixed_pinned},
          peak(fixed), live_peak(fixed), pinned_peak(fixed_pinned),
          pools(space), blocks(space), storage(space), aliases(space) {}
    Domain(const Domain& src, Arena* space)
        : capacity(src.capacity), pinned_limit(src.pinned_limit), now(src.now),
          peak(src.peak), live_peak(src.live_peak), pinned_peak(src.pinned_peak),
          peak_time(src.peak_time), pools(space), blocks(src.blocks, space),
          storage(src.storage, space), aliases(src.aliases, space) {
        for (auto& [id, pool] : src.pools) pools.try_emplace(id, pool, space);
    }

    void record(Id time) {
        if (now.total() > peak) {
            peak = now.total();
            peak_time = time;
        }
        live_peak = std::max(live_peak, now.in_use + now.outside);
        pinned_peak = std::max(pinned_peak, now.pinned);
    }

    Block* find(const Allocation& id) {
        auto it = blocks.find(id.generation);
        return it != blocks.end() && it->second.allocation == id ? &it->second : nullptr;
    }

    std::string_view pressure(const Pool& pool, bool outside, Id growth) const {
        auto exceeds = [growth](Id used, Id limit) { return used > limit || growth > limit - used; };
        if (pool.policy.pinned && exceeds(now.pinned, pinned_limit)) return "pinned";
        if (!outside && pool.policy.quota != NO_ID && exceeds(pool.reserved, pool.policy.quota))
            return "quota";
        if (exceeds(now.total(), capacity)) return "physical";
        return {};
    }

    void holders(Reservation& result, MemoryStats& stats) const {
        for (auto& [generation, block] : blocks) {
            ++stats.holder_visits;
            if (!block.size) continue;
            const auto& id = block.allocation;
            if (result.reason == "quota" || result.reason == "fragmentation") {
                if (id.pool != result.location[2] || block.outside) continue;
            } else if (result.reason == "pinned" && !pools.at(id.pool).policy.pinned) {
                continue;
            }
            result.holders.push_back(id);
        }
        std::sort(result.holders.begin(), result.holders.end());
    }

    void recycle(const Allocation& id, Id size, Id requested, bool outside) {
        auto& pool = pools.at(id.pool);
        if (outside) {
            now.outside -= size;
            if (pool.policy.pinned) now.pinned -= size;
        } else {
            if (pool.policy.ideal) {
                pool.reserved -= size;
                now.reserved -= size;
                if (pool.policy.pinned) now.pinned -= size;
            } else if (!size) {
                pool.segments.erase(id.segment);
            } else {
                pool.recycle(id.segment, id.block, size);
            }
            pool.in_use -= size;
            now.in_use -= size;
            now.requested -= requested;
        }
    }

    void discard(Block& block) {
        Id generation = block.allocation.generation;
        if (block.storage != NO_ID) storage.erase(block.storage);
        aliases.erase(generation);
        blocks.erase(generation);
    }
};

// Extracted nodes keep enough memory to undo every tree update even if a
// workspace guard interrupts a later request in the transaction.
struct Undo {
    Domain& domain;
    Pool& pool;
    Totals before = domain.now;
    Id reserved = pool.reserved, in_use = pool.in_use;
    Block* block = nullptr;
    Id added = NO_ID;
    Hole tail{};
    std::optional<Sizes::node_type> size;
    std::optional<Addresses::node_type> address;
    std::optional<Segments::node_type> evicted;

    Undo(Domain& domain, Pool& pool) : domain(domain), pool(pool) {}
    void detach(Hole hole) {
        size.emplace(pool.sizes.extract(hole));
        address.emplace(pool.addresses.extract({hole[1], hole[2]}));
    }
    void rollback() {
        if (block) domain.discard(*block);
        if (added != NO_ID) pool.segments.erase(added);
        if (tail[0]) pool.erase(tail);
        if (size) {
            pool.sizes.insert(std::move(*size));
            pool.addresses.insert(std::move(*address));
        }
        if (evicted) pool.segments.insert(std::move(*evicted));
        pool.reserved = reserved;
        pool.in_use = in_use;
        domain.now = before;
    }
};

Id aligned(Id bytes, Id unit) {
    Id remainder = bytes % unit;
    return remainder ? add(bytes, unit - remainder) : bytes;
}

struct Transaction {
    std::pmr::vector<Undo> changes;
    Reservation result;
    MemoryStats& stats;
    Budget& budget;
    Transaction(Arena* space, MemoryStats& stats, Budget& budget)
        : changes(space), stats(stats), budget(budget) {}

    void abort() {
        while (!changes.empty()) {
            changes.back().rollback();
            changes.pop_back();
            ++stats.rollback_entries;
        }
    }
    ~Transaction() { abort(); }

    std::string_view grow(Domain& domain, Pool& target, const MemoryRequest& request, Id growth) {
        auto pressure = domain.pressure(target, request.outside, growth);
        if (pressure.empty()) return {};
        auto give_back = [&](Id name, Pool& pool) {
            if (!pool.policy.return_empty) return;
            for (auto it = pool.segments.begin(); it != pool.segments.end() && !pressure.empty();) {
                if (pressure == "quota" && name != request.pool) break;
                auto [segment, size] = *it++;
                if (!pool.sizes.contains({size, segment, 0})) continue;
                auto& undo = changes.emplace_back(domain, pool);
                undo.detach({size, segment, 0});
                undo.evicted.emplace(pool.segments.extract(segment));
                domain.now.reserved -= size;
                pool.reserved -= size;
                if (pool.policy.pinned) domain.now.pinned -= size;
                make_room(result.returns, budget, "memory.returns");
                result.returns.push_back({request.device, request.domain, name, segment});
                ++stats.evictions;
                pressure = domain.pressure(target, request.outside, growth);
            }
        };
        give_back(request.pool, target);
        for (auto& [name, pool] : domain.pools) {
            if (pressure.empty() || pressure == "quota") break;
            if (name != request.pool && pool.policy.transferable) give_back(name, pool);
        }
        return pressure;
    }

    std::string_view reserve(Domain& domain, Pool& pool, const MemoryRequest& request,
                             const IdealVersions* versions) {
        if (versions) {
            require(pool.policy.ideal && !request.outside &&
                    request.ordinal == request.storage && request.capture == NO_ID &&
                    !versions->live(request.storage), "invalid static allocation");
        }
        if (request.storage != NO_ID && domain.storage.contains(request.storage))
            throw std::invalid_argument("duplicate live storage");
        auto policy = pool.policy;
        bool managed = !policy.ideal && !request.outside;
        Id size = managed ? aligned(request.size, policy.align) : request.size;
        auto hole = managed && size ? pool.best(size, stats) : std::nullopt;
        Id growth = size;
        if (hole || !size) {
            if (domain.now.total() > domain.capacity) return "physical";
        } else {
            if (managed) growth = aligned(std::max(size, policy.minimum), policy.growth);
            auto reason = grow(domain, pool, request, growth);
            if (!reason.empty()) {
                result.required = growth;
                if (!request.outside && pool.reserved - pool.in_use >= size) return "fragmentation";
                return reason;
            }
        }
        auto& undo = changes.emplace_back(domain, pool);
        auto& now = domain.now;
        Id segment = now.next_segment, offset = 0;
        if (hole) {
            std::tie(growth, segment, offset) = std::tuple{(*hole)[0], (*hole)[1], (*hole)[2]};
            undo.detach(*hole);
        } else {
            now.next_segment = add(segment, 1);
            if (managed) {
                pool.segments.emplace(segment, growth);
                undo.added = segment;
            }
            if (policy.pinned) now.pinned += growth;
            if (request.outside) now.outside += growth;
            else {
                pool.reserved += growth;
                now.reserved += growth;
            }
        }
        if (growth - size >= policy.split) {
            Hole tail{growth - size, segment, offset + size};
            pool.insert(tail);
            undo.tail = tail;
        } else {
            size = growth;
        }
        if (!request.outside) {
            pool.in_use += size;
            now.in_use += size;
            now.requested += request.size;
        }
        now.generation = add(now.generation, 1);
        Allocation id{request.device, request.domain, request.pool, segment, offset, now.generation};
        if (versions) {
            result.allocations.emplace_back(id);
            return {};
        }
        Block block{id, request.size, size, request.storage, request.kind, request.accesses,
                    request.owner, request.capture, request.outside};
        auto& accesses = block.accesses;
        std::sort(accesses.begin(), accesses.end());
        std::vector<Id> aliases;
        if (std::adjacent_find(accesses.begin(), accesses.end()) != accesses.end()) {
            aliases = accesses;
            accesses.erase(std::unique(accesses.begin(), accesses.end()), accesses.end());
        }
        undo.block = &domain.blocks.emplace(now.generation, std::move(block)).first->second;
        if (request.storage != NO_ID) domain.storage.emplace(request.storage, now.generation);
        if (!aliases.empty()) domain.aliases.emplace(now.generation, std::move(aliases));
        result.allocations.push_back(id);
        return {};
    }
};

}  // namespace

struct Memory::State {
    Budget& budget;
    SignalMemory backing{budget};
    std::pmr::unsynchronized_pool_resource arena{SignalMemory::node_pool(), &backing};
    std::pmr::unordered_map<Location, Domain, LocationHash> domains{&arena};
    MemoryStats stats;
    std::function<void(MemorySnapshot&)> observer;
    void notify(MemorySnapshot snapshot) { observer(snapshot); }
    const IdealVersions* versions = nullptr;

    explicit State(Budget& budget) : budget(budget) {}
    State(const State& src) : budget(src.budget), stats(src.stats) {
        require(!src.versions, "static allocations do not support prefetch");
        for (auto& [key, domain] : src.domains) {
            Id tokens = 0;
            for (auto& [id, block] : domain.blocks) tokens = add(tokens, block.accesses.size());
            for (auto& [id, aliases] : domain.aliases) tokens = add(tokens, aliases.size());
            budget.check("memory.copy", columns::product(tokens, sizeof(Id)));
            domains.try_emplace(key, domain, &arena);
        }
    }
};

Memory::Memory(Budget& budget) : state_(std::make_unique<State>(budget)) {}
Memory::Memory(const Memory& src) : state_(std::make_unique<State>(*src.state_)) {}
Memory& Memory::operator=(const Memory& src) {
    if (this != &src) state_ = std::make_unique<State>(*src.state_);
    return *this;
}
Memory::Memory(Memory&&) noexcept = default;
Memory& Memory::operator=(Memory&&) noexcept = default;
Memory::~Memory() = default;

void Memory::ideal_versions(const IdealVersions& versions) {
    require(state_->domains.empty() && !state_->observer, "version layout already chosen");
    state_->versions = &versions;
}

void Memory::domain(Id device, Id domain, Id capacity, Id fixed, Id pinned, Id fixed_pinned) {
    require(fixed_pinned <= fixed && fixed <= capacity, "fixed allocations exceed capacity");
    require(!fixed_pinned || (pinned != NO_ID && fixed_pinned <= pinned), "fixed pinned quota");
    auto added = state_->domains.try_emplace(Location{device, domain}, capacity, fixed,
                                             pinned, fixed_pinned, &state_->arena);
    require(added.second, "duplicate physical domain");
}

void Memory::pool(Id device, Id domain, Id pool, const PoolPolicy& policy) {
    auto& target = state_->domains.at({device, domain});
    require(policy.align && policy.split && policy.growth && policy.minimum, "invalid pool units");
    require(!policy.pinned || target.pinned_limit != NO_ID, "pinned quota missing");
    require(target.pools.try_emplace(pool, policy, &state_->arena).second, "duplicate pool");
}

void Memory::limit(Id device, Id domain, Id capacity) {
    auto& current = state_->domains.at({device, domain}).capacity;
    current = std::min(current, capacity);
}

Reservation Memory::reserve_group(std::span<const MemoryRequest> requests, bool prefetch, Id time_ns,
                                  std::function<void()> commit_slots) {
    auto& state = *state_;
    Transaction trial(&state.arena, state.stats, state.budget);
    auto& result = trial.result;
    std::pmr::vector<const MemoryRequest*> ordered(&state.arena);
    ordered.reserve(requests.size());
    Id tokens = 0;
    for (const auto& request : requests) {
        ordered.push_back(&request);
        tokens = add(tokens, request.accesses.size());
    }
    std::sort(ordered.begin(), ordered.end(), [](auto a, auto b) { return a->location() < b->location(); });
    for (size_t i = 1; i < ordered.size(); ++i)
        require(ordered[i-1]->location() != ordered[i]->location(), "duplicate memory ordinal");
    // A single version lives entirely in the reservation and the checked
    // transaction arena. Other pools may also need storage for the block.
    if (!state.versions || tokens || requests.size() > result.allocations.capacity())
        state.budget.check("memory.requests", add(columns::product(requests.size(), sizeof(Allocation)),
                                                  columns::product(tokens, 2 * sizeof(Id))));
    result.allocations.reserve(ordered.size());
    trial.changes.reserve(ordered.size());
    for (const auto* request : ordered) {
        auto it = state.domains.find({request->device, request->domain});
        if (it == state.domains.end() || !it->second.pools.contains(request->pool)) {
            Reservation missing;
            missing.status = prefetch ? "FALLBACK" : "PENDING";
            missing.reason = "pool";
            missing.location = request->location();
            return missing;
        }
        auto& domain = it->second;
        Pool& pool = domain.pools.at(request->pool);
        auto reason = trial.reserve(domain, pool, *request, state.versions);
        if (reason.empty()) continue;

        result.status = prefetch ? "FALLBACK" : pool.policy.blocking ? "WAIT" : "FAILED";
        result.reason = reason;
        result.location = request->location();
        // Report tentative occupancy, but only committed blocks can hold up a retry.
        auto actual = std::make_shared<MemorySnapshot>(snapshot(request->device, request->domain, time_ns));
        if (state.versions) {
            make_room(result.holders, state.budget, "memory.holders", actual->blocks.size());
            for (const auto& block : actual->blocks)
                if (block.size) result.holders.push_back(block.allocation);
            for (size_t i = 0; i < result.allocations.size(); ++i) {
                const auto& id = result.allocations[i];
                if (id.device != request->device || id.domain != request->domain) continue;
                state.versions->describe_block(*actual, ordered[i]->storage, id);
                if (!ordered[i]->owner) {
                    make_room(actual->delayed, state.budget, "memory.delayed");
                    actual->delayed.push_back(id);
                }
            }
        }
        result.actual = std::move(actual);
        trial.abort();
        result.allocations.clear();
        result.returns.clear();
        result.holders.reserve(domain.blocks.size());
        domain.holders(result, state.stats);
        return std::move(result);
    }

    result.status = "START";
    if (commit_slots) commit_slots();
    trial.changes.clear();
    // Commit all peaks before invoking an observer that can stop the run.
    auto each_domain = [&](auto visit) {
        std::optional<Location> previous;
        for (const auto& id : result.allocations) {
            Location key{id.device, id.domain};
            if (key != previous) visit(key);
            previous = key;
        }
    };
    each_domain([&](Location key) { state.domains.at(key).record(time_ns); });
    if (state.observer)
        each_domain([&](Location key) { state.notify(snapshot(key.first, key.second, time_ns)); });
    return std::move(result);
}

const Block* Memory::block(const Allocation& id) const {
    auto it = state_->domains.find({id.device, id.domain});
    return it == state_->domains.end() ? nullptr : it->second.find(id);
}

std::optional<Allocation> Memory::lookup(Id device, Id domain, Id storage) const {
    auto& target = state_->domains.at({device, domain});
    auto it = target.storage.find(storage);
    if (it == target.storage.end()) return {};
    return target.blocks.at(it->second).allocation;
}

bool Memory::cancel(const Allocation& id, Id time_ns, Id access) {
    require(access != NO_ID, "missing access signal");
    auto& domain = state_->domains.at({id.device, id.domain});
    if (!domain.find(id)) return false;
    auto it = domain.aliases.find(id.generation);
    if (it != domain.aliases.end()) {
        auto& ports = it->second;
        auto [first, last] = std::equal_range(ports.begin(), ports.end(), access);
        if (last - first > 1) {
            ports.erase(first);
            return false;
        }
    }
    return release(id, time_ns, access);
}

void Memory::release_ideal(const Allocation& id, Id bytes) {
    require(state_->versions != nullptr, "missing ideal version table");
    state_->domains.at({id.device, id.domain}).recycle(id, bytes, bytes, false);
}

bool Memory::release(const Allocation& id, Id time_ns, Id access, Id capture) {
    Location location{id.device, id.domain};
    auto& domain = state_->domains.at(location);
    auto* block = domain.find(id);
    if (!block) return false;
    auto& accesses = block->accesses;
    auto it = std::lower_bound(accesses.begin(), accesses.end(), access);
    if (access != NO_ID) {
        if (it == accesses.end() || *it != access) return false;
    } else if (capture != NO_ID && block->capture != capture) {
        return false;
    }
    bool free = !block->owner || (access == NO_ID && capture == NO_ID);
    free &= accesses.size() == (access != NO_ID);
    free &= block->capture == NO_ID || (access == NO_ID && block->capture == capture);
    if (!free) {
        if (access != NO_ID) accesses.erase(it);
        else if (capture != NO_ID) block->capture = NO_ID;
        else if (!block->owner) return false;
        else block->owner = false;
    } else {
        domain.recycle(id, block->size, block->requested, block->outside);
        domain.discard(*block);
    }
    if (state_->observer) state_->notify(snapshot(location.first, location.second, time_ns));
    return free;
}

std::vector<Id> Memory::trim(Id device, Id domain, Id pool, Id time_ns) {
    auto& target = state_->domains.at({device, domain});
    auto& source = target.pools.at(pool);
    std::vector<Id> empty;
    for (auto [segment, size] : source.segments) {
        if (source.sizes.contains({size, segment, 0})) {
            make_room(empty, state_->budget, "memory.trim");
            empty.push_back(segment);
        }
    }
    for (Id segment : empty) {
        Id size = source.segments.at(segment);
        source.erase({size, segment, 0});
        source.segments.erase(segment);
        source.reserved -= size;
        target.now.reserved -= size;
        if (source.policy.pinned) target.now.pinned -= size;
    }
    if (!empty.empty() && state_->observer) state_->notify(snapshot(device, domain, time_ns));
    return empty;
}

Id Memory::peak(Id device, Id domain) const { return state_->domains.at({device, domain}).peak; }
Id Memory::live_peak(Id device, Id domain) const { return state_->domains.at({device, domain}).live_peak; }
Id Memory::pinned_peak(Id device, Id domain) const { return state_->domains.at({device, domain}).pinned_peak; }
Id Memory::peak_time(Id device, Id domain) const { return state_->domains.at({device, domain}).peak_time; }
MemoryStats Memory::stats() const { return state_->stats; }

void Memory::observe(std::function<void(MemorySnapshot&)> callback) {
    state_->observer = std::move(callback);
}

MemorySnapshot Memory::snapshot(Id device, Id domain, Id time_ns) const {
    auto& target = state_->domains.at({device, domain});
    auto& now = target.now;
    MemorySnapshot snap{time_ns, device, domain, now.reserved, now.in_use, now.requested,
                        now.outside, now.total(), now.pinned, 0, now.generation, {}, {}, {}, {}};
    Id segments = 0, bytes = columns::product(target.pools.size(), sizeof(PoolSnapshot));
    for (auto& [id, pool] : target.pools) {
        segments = add(segments, pool.segments.size());
        bytes = add(bytes, columns::product(pool.addresses.size(), 2 * sizeof(Address)));
    }
    for (auto& [generation, block] : target.blocks) {
        if (!block.outside && target.pools.at(block.allocation.pool).policy.ideal) ++segments;
        bytes = add(bytes, columns::product(block.accesses.size(), sizeof(Id)));
    }
    bytes = add(bytes, columns::product(segments, sizeof(SegmentSnapshot)));
    bytes = add(bytes, columns::product(target.blocks.size(), sizeof(Block) + 2 * sizeof(Allocation)));
    state_->budget.check("memory.snapshot", bytes);
    snap.pools.reserve(target.pools.size());
    snap.segments.reserve(segments);
    snap.blocks.reserve(target.blocks.size());
    for (auto& [id, pool] : target.pools) {
        Id maximum = pool.sizes.empty() ? 0 : (*pool.sizes.rbegin())[0];
        snap.pools.push_back({id, pool.reserved, pool.reserved - pool.in_use, pool.in_use, maximum});
        snap.maximum = std::max(snap.maximum, maximum);
        auto it = pool.addresses.begin();
        for (auto [segment, size] : pool.segments) {
            auto& row = snap.segments.emplace_back(SegmentSnapshot{segment, id, size, {}});
            while (it != pool.addresses.end() && it->first.first == segment) {
                row.free.emplace_back(it->first.second, it->second);
                ++state_->stats.snapshot_fragments;
                ++it;
            }
        }
    }
    for (auto& [generation, block] : target.blocks) {
        auto id = block.allocation;
        if (!block.outside && target.pools.at(id.pool).policy.ideal)
            snap.segments.push_back({id.segment, id.pool, block.size, {}});
        snap.blocks.push_back(block);
    }
    if (state_->versions) state_->versions->describe_live(snap);
    std::ranges::sort(snap.segments, {}, &SegmentSnapshot::segment);
    std::ranges::sort(snap.blocks, {}, &Block::allocation);
    make_room(snap.delayed, state_->budget, "memory.delayed", snap.blocks.size());
    for (auto& block : snap.blocks)
        if (!block.owner) snap.delayed.push_back(block.allocation);
    return snap;
}

#ifdef COSTMODEL_CHECK_INDICES
#include "memory_check.hpp"
#endif

}  // namespace costmodel::sim
