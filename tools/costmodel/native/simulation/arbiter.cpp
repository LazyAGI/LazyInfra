#include "simulation/arbiter.hpp"

namespace costmodel::sim {
using columns::product;

void Request::claim(Id resource, Id amount) {
    if (!amount) return;
    for (auto& need : slots) {
        if (need.resource == resource) {
            need.amount = add(need.amount, amount);
            return;
        }
    }
    slots.push_back({resource, amount});
}

bool Admission::fail(std::string state, std::string why, Resource conflict, Id value, Id needed) {
    status = std::move(state);
    reason = std::move(why);
    resource = conflict;
    actual = value;
    required = needed;
    return false;
}

void Arbiter::capacity(Id resource, Id count) {
    if (!slots_.emplace(resource, Slot{NO_ID, count, count}).second)
        throw std::invalid_argument("duplicate slot capacity");
}

void Arbiter::device(Id id, const Device& spec) {
    if (!spec.count || !spec.warp_width || !spec.register_unit || !spec.shared_unit)
        throw std::invalid_argument("invalid SM units");
    budget_.check("arbiter.device", product(spec.count, sizeof(Usage)));
    if (!devices_.emplace(id, Machine{spec, {}, std::vector<Usage>(spec.count)}).second)
        throw std::invalid_argument("duplicate device");
}

Id Arbiter::sm_time(Id id, Id now) const {
    const auto& machine = devices_.at(id);
    if (now < machine.last) throw std::invalid_argument("SM clock reversal");
    return add(machine.integral, product(now-machine.last, machine.busy));
}

void Arbiter::Machine::change(Id now, const Placement& placement, bool release) {
    if (now < last) throw std::invalid_argument("SM clock reversal");
    integral = add(integral, product(now-last, busy));
    last = now;
    for (Id position : placement.positions) {
        auto& lane = lanes[position];
        if (!release && !lane[blocks]) ++busy;
        for (Id i = 0; i < fields; ++i) {
            if (release) {
                if (lane[i] < placement.usage[i]) throw std::logic_error("negative SM usage");
                lane[i] -= placement.usage[i];
            } else {
                lane[i] += placement.usage[i];
            }
        }
        if (release && !lane[blocks]) --busy;
    }
}

Arbiter::Slot& Arbiter::slot(Resource resource) {
    return resource.kind == ResourceClass::grid ? devices_.at(resource.id).owners
                                                : slots_.at(resource.id);
}

void Arbiter::attach(Resource resource, Id owner, Id amount, Hold& hold) {
    Id index = free_link_;
    if (index == NO_ID) {
        index = links_.size();
        links_.emplace_back();
    } else {
        free_link_ = links_[index].next;
    }
    auto& counter = slot(resource);
    hold.links.push_back(index);
    links_[index] = {owner, NO_ID, counter.head, resource, amount};
    if (counter.head != NO_ID) links_[counter.head].prev = index;
    counter.head = index;
    counter.free -= amount;
    ++stats.links;
    stats.peak_links = std::max(stats.peak_links, stats.links-stats.unlinks);
}

std::vector<Id> Arbiter::owners(Resource resource) {
    std::vector<Id> owners;
    for (Id i = slot(resource).head; i != NO_ID; i = links_[i].next) {
        ++stats.scans;
        owners.push_back(links_[i].owner);
    }
    std::sort(owners.begin(), owners.end());
    owners.erase(std::unique(owners.begin(), owners.end()), owners.end());
    return owners;
}

bool Arbiter::blocked(Admission& result, Resource conflict) {
    result.owners = owners(conflict);
    if (result.owners.empty()) return result.fail("REJECTED", "unplaceable", conflict);
    return result.fail("WAIT", conflict.kind == ResourceClass::grid ? "residency" : "slot", conflict);
}

static Id rounded(Id count, Id unit) {
    return product(count/unit + (count%unit != 0), unit);
}

static Id quota(const Usage& limits, const Usage& used, const Usage& usage) {
    Id result = NO_ID;
    for (Id i = 0; i < fields; ++i)
        if (usage[i]) result = std::min(result, (limits[i]-used[i])/usage[i]);
    return result;
}

bool Arbiter::place(Admission& result, const Grid& grid, std::vector<Usage>* staged) {
    Resource resource{ResourceClass::grid, grid.device};
    if (!devices_.contains(grid.device)) return result.fail("PENDING", "device", resource);
    const auto& device = devices_.at(grid.device);
    const auto& spec = device.spec;
    Id count = grid.sm_count == NO_ID ? spec.count : grid.sm_count;
    if (!count || count > spec.count) return result.fail("REJECTED", "sm", resource, count);
    if (!grid.remaining) return result.fail("REJECTED", "empty_launch", resource);
    if (!grid.threads) throw std::invalid_argument("zero block threads");
    Id warp_count = grid.threads/spec.warp_width + (grid.threads%spec.warp_width != 0);
    Id units = spec.per_warp ? warp_count : 1;
    Id width = spec.per_warp ? spec.warp_width : grid.threads;
    Usage usage{grid.threads, warp_count,
                product(units, rounded(product(grid.registers, width), spec.register_unit)),
                rounded(grid.shared, spec.shared_unit), 1};
    Id per_sm = quota(spec.sm_limits, {}, usage);
    if (!per_sm || !quota(spec.block_limits, {}, usage) || !quota(grid.limits, {}, usage)) {
        result.usage = usage;
        return result.fail("REJECTED", "nonresident", resource);
    }
    if (grid.exclusive) {
        usage = spec.sm_limits;
        per_sm = 1;
    }
    Id full = std::min(grid.remaining, product(per_sm, count));
    if (grid.cooperative && grid.remaining > full)
        return result.fail("REJECTED", "cooperative", resource, grid.remaining, full);
    Id peak = grid.grid_peak;
    if (peak != NO_ID && (!peak || peak > full || (grid.cooperative && peak != full)))
        return result.fail("REJECTED", "grid_peak", resource, peak);

    // Exclusive blocks may land on any idle SM, up to the specified peak.
    if (grid.exclusive) count = spec.count;
    // Only joint requests can consult the same device again before commit.
    // For a single grid, stage the chosen positions and read the live lanes.
    if (staged && staged->empty()) {
        auto guard = budget_.allocate("arbiter.placement", product(spec.count, sizeof(Usage)));
        *staged = device.lanes;
    }
    const auto& lanes = staged ? *staged : device.lanes;
    if (count > available_.size()) {
        auto bytes = product(count, sizeof(Id));
        auto guard = budget_.allocate("arbiter.placement", bytes);
        std::vector<Id>(count).swap(available_);
        budget_.allocated = add(budget_.allocated, bytes);
    }
    Id total = 0;
    for (Id i = 0; i < count; ++i) {
        ++stats.placement_scans;
        available_[i] = quota(spec.sm_limits, lanes[i], usage);
        total = add(total, available_[i]);
    }
    Id size = peak == NO_ID ? full : peak;
    if (size > total) {
        size = 0;
        if (peak == NO_ID && !grid.cooperative)
            for (Id n : grid.calibrated)
                if (n <= total) size = std::max(size, n);
    }
    if (!size) return blocked(result, resource);
    // One position list is returned to the caller, one is retained by the
    // lease. Inline lists are included in the placement and the checked arena.
    Id growth = size > 8 ? product(size, sizeof(Id)*2) : 0;
    if (result.placements.size() == result.placements.capacity())
        growth = add(growth, product(2 * sizeof(Placement), result.placements.capacity()));
    std::unique_lock<std::recursive_mutex> guard;
    if (growth) guard = budget_.allocate("arbiter.positions", growth);
    auto& chosen = result.placements.emplace_back(Placement{
        grid.device, grid.first, peak == NO_ID ? size : grid.remaining, usage, {}});
    chosen.positions.reserve(size);
    for (Id turn = 0; chosen.positions.size() < size; ++turn) {
        for (Id i = 0; i < count && chosen.positions.size() < size; ++i) {
            ++stats.placement_scans;
            if (turn >= available_[i]) continue;
            chosen.positions.push_back(i);
            if (staged)
                for (Id j = 0; j < fields; ++j) (*staged)[i][j] += usage[j];
        }
    }
    return true;
}

bool Arbiter::attempt(Admission& result, const Request& request, Id now) {
    if (held(request.key)) throw std::invalid_argument("duplicate lease");
    for (size_t i = 0; i < request.slots.size(); ++i) {
        auto [id, amount] = request.slots[i];
        if (!amount) continue;
        for (size_t j = 0; j < i; ++j)
            if (request.slots[j].resource == id && request.slots[j].amount)
                throw std::invalid_argument("duplicate slot claim");
        Resource resource{ResourceClass::slot, id};
        auto found = slots_.find(id);
        if (found == slots_.end()) return result.fail("PENDING", "slot", resource);
        const auto& counter = found->second;
        if (amount > counter.limit)
            return result.fail("REJECTED", "unplaceable", resource, amount, counter.limit);
        if (amount > counter.free) return blocked(result, resource);
    }
    std::map<Id, std::vector<Usage>> staged;
    for (const auto& grid : request.grids)
        if (!place(result, grid, request.grids.size() > 1 ? &staged[grid.device] : nullptr)) return false;

    // All placement checks precede allocation. A failed memory transaction
    // discards just the staged lanes. There is no transient SM peak.
    const Id count = add(request.slots.size(), request.grids.size());
    Id required = add(stats.links-stats.unlinks, count);
    if (required > links_.capacity()) {
        Id capacity = std::max(required, product(2, links_.capacity()));
        auto bytes = product(capacity, sizeof(Link));
        budget_.check("arbiter.members", bytes);
        std::vector<Link> links(capacity);
        std::copy(links_.begin(), links_.end(), links.begin());
        links.resize(links_.size());
        links_.swap(links);
        budget_.allocated = add(budget_.allocated, bytes);
    }
    for (const auto& placement : result.placements) sm_time(placement.device, now);
    Hold hold{{}, std::pmr::vector<Placement>(held_.get_allocator().resource())};
    hold.links.reserve(count);
    hold.placements.assign(result.placements.begin(), result.placements.end());
    auto commit = [&] {
        // Allocate the map node before mutating any counter. The remaining
        // appends fit the reserved vectors and the SM integrals were checked.
        auto& committed = held_.emplace(request.key, std::move(hold)).first->second;
        for (auto [id, amount] : request.slots)
            if (amount) attach({ResourceClass::slot, id}, request.key, amount, committed);
        for (const auto& placement : committed.placements) {
            attach({ResourceClass::grid, placement.device}, request.key, 0, committed);
            devices_.at(placement.device).change(now, placement, false);
        }
        stats.peak_held = std::max<Id>(stats.peak_held, held_.size());
    };
    if (request.memory.empty()) commit();
    else {
        result.reservation = memory.reserve_group(request.memory, request.prefetch, now, commit);
        const auto& reservation = *result.reservation;
        if (reservation.status != "START")
            return result.fail(reservation.status, reservation.reason, {ResourceClass::memory, 0});
    }
    return true;
}

Admission Arbiter::admit(const Request& request, Id now) {
    Admission result;
    if (!attempt(result, request, now)) {
        result.placements.clear();
        if (request.prefetch) result.status = "FALLBACK";
    }
    return result;
}

void Arbiter::release(Id key, Id now) {
    auto& hold = held_.at(key);
    for (const auto& placement : hold.placements) sm_time(placement.device, now);
    Id required = add(released.size(), hold.links.size());
    if (required > released.capacity()) {
        auto count = std::max<Id>(required, product(released.capacity(), 2));
        budget_.check("arbiter.released", product(count, sizeof(Resource)));
        released.reserve(count);
    }
    for (Id i : hold.links) {
        auto& link = links_[i];
        auto& counter = slot(link.resource);
        counter.free = add(counter.free, link.amount);
        if (counter.free > counter.limit) throw std::logic_error("slot accounting");
        if (link.prev == NO_ID) counter.head = link.next;
        else links_[link.prev].next = link.next;
        if (link.next != NO_ID) links_[link.next].prev = link.prev;
        link.next = std::exchange(free_link_, i);
        released.push_back(link.resource);
        ++stats.unlinks;
    }
    for (const auto& placement : hold.placements)
        devices_.at(placement.device).change(now, placement, true);
    held_.erase(key);
}

}  // namespace costmodel::sim
