#include "simulation/rates.hpp"

#include <map>
#include <unordered_map>
#include <unordered_set>

#include "simulation/dependencies.hpp"

namespace costmodel::sim {

namespace {

using columns::product;

struct Member;

struct Link {
    Member* member;
    Link* previous;
    Link* next;
};

struct Group {
    Link* head = nullptr;
    Id count = 0, visited = 0;

    void attach(Link& link, Member& member) {
        link = {&member, nullptr, head};
        if (head) head->previous = &link;
        head = &link;
        ++count;
    }

    void detach(Link& link) {
        if (link.previous) link.previous->next = link.next;
        else head = link.next;
        if (link.next) link.next->previous = link.previous;
        --count;
    }
};

struct Channel : Group {
    Id id = NO_ID;
    std::optional<Exact> capacity;
    // Scratch belongs to a single pricing pass. Membership includes potential
    // HBM traffic even when solo demand is zero.
    // Full-speed peak during binding selection, then the current
    // residual/slope level for binding ports in this pricing pass.
    Exact residual, slope, threshold;
    Id epoch = 0, domain = NO_ID, consumers = 0;
    bool mixed = false, measured = false, binding = false, tied = false;

    bool refresh = true;

    void reset(Id pass) {
        epoch = pass;
        threshold = residual = slope = {};
        refresh = true;
        domain = NO_ID;
        consumers = 0;
        mixed = measured = binding = tied = false;
    }
};

struct Member {
    Id key;
    Service solo;
    // A port is a stable map node until its last incident link is removed.
    // Links follow solo demand order, then any potential variable port.
    std::pmr::vector<std::pair<Channel*, Link>> links;
    InFlight* flight = nullptr;
    Link owner{}, domain{};
    Id seed = NO_ID, visited = 0;

    Member(Id key, const Service& service, Id count, std::pmr::memory_resource* pool)
        : key(key), solo(service), links(count, pool) {}
};

void validate(Arithmetic& math, const Demands& demands, const Exact& weight, const Exact& cap) {
    if (math.compare(weight, {}) <= 0 || math.compare(cap, {}) < 0 ||
        math.compare(cap, math.make(1)) > 0)
        throw std::invalid_argument("invalid service weight or cap");
    bool ordered = true;
    Id previous = NO_ID;
    for (const auto& item : demands) {
        if (item.resource == NO_ID || math.compare(item.amount, {}) < 0)
            throw std::invalid_argument("invalid service demand");
        if (previous != NO_ID && item.resource <= previous) ordered = false;
        previous = item.resource;
    }
    if (!ordered) {
        std::unordered_set<Id> seen;
        for (const auto& item : demands)
            if (!seen.insert(item.resource).second)
                throw std::invalid_argument("duplicate service resource");
    }
}

bool contains(const Demands& demands, Id resource) {
    return std::ranges::any_of(demands, [=](const Demand& d) { return d.resource == resource; });
}

bool fixed_work(Arithmetic& math, const Service& solo, const Correction& selected) {
    auto preserved = [&](const Demands& before, const Demands& after) {
        for (auto& item : before) {
            if (item.resource == solo.variable_resource) continue;
            auto other = std::ranges::find(after, item.resource, &Demand::resource);
            if (other == after.end() || math.compare(item.amount, other->amount)) return false;
        }
        return true;
    };
    return preserved(solo.demands, selected.demands) && preserved(selected.demands, solo.demands);
}

}  // namespace

struct Rates::State {
    Budget& budget;
    Arithmetic& math;
    bool full, strict;
    RateStats stats;
    std::unordered_map<Id, std::vector<Calibration>> table;
    std::unordered_map<Id, Exact> loads;
    SignalMemory arena{budget, "rates.pool"};
    std::pmr::unsynchronized_pool_resource pool{&arena};
    std::pmr::unordered_map<Id, Member> active{&pool};
    std::pmr::unordered_map<Id, Group> owners{&pool}, domains{&pool};
    std::pmr::unordered_map<Id, Channel> ports{&pool};
    std::pmr::vector<Member*> seeds{&pool}, selected{&pool};
    std::pmr::vector<Channel*> resources{&pool};
    std::pmr::vector<Id> open{&pool};
    struct Edge {
        Channel* port;
        const Exact* amount;
    };
    std::pmr::vector<Edge> edges{&pool};

    std::span<const Edge> binding_edges(const View& rate) const {
        return std::span(edges).subspan(rate.first, rate.end - rate.first);
    }
    Id epoch = 0;

    State(Budget& budget, Arithmetic& math, bool full, bool strict)
        : budget(budget), math(math), full(full), strict(strict) {}

    void mark(Member& member) {
        if (member.seed != NO_ID) return;
        member.seed = seeds.size();
        seeds.push_back(&member);
    }

    void remove_seed(Member& member) {
        if (member.seed == NO_ID) return;
        seeds[member.seed] = seeds.back();
        seeds.back()->seed = member.seed;
        seeds.pop_back();
        member.seed = NO_ID;
    }

    // One surviving endpoint per deleted incidence is enough: every piece of
    // the old component still touches some such incidence. If that endpoint
    // also leaves in this batch, its own detach propagates the seed.
    void remove(Group& group, Link& link) {
        group.detach(link);
        ++stats.detachments;
        if (group.head) mark(*group.head->member);
    }

    void collect(bool all) {
        epoch = add(epoch, 1);
        selected.clear();
        if (all) {
            for (auto& [key, member] : active) selected.push_back(&member);
        } else {
            auto visit = [&](Member& member) {
                if (member.visited == epoch) return;
                member.visited = epoch;
                selected.push_back(&member);
            };
            auto expand = [&](Group& group) {
                if (group.visited == epoch) return;
                group.visited = epoch;
                for (auto link = group.head; link; link = link->next) {
                    ++stats.links;
                    visit(*link->member);
                }
            };
            for (auto seed : seeds) visit(*seed);
            for (size_t i = 0; i < selected.size(); ++i) {
                const Member& member = *selected[i];
                for (auto& [port, link] : member.links) expand(*port);
                auto& solo = member.solo;
                if (solo.owner != NO_ID) expand(owners.at(solo.owner));
                if (solo.domain != NO_ID) expand(domains.at(solo.domain));
            }
        }
        stats.visited += selected.size();
        std::sort(selected.begin(), selected.end(), [](Member* a, Member* b) {
            return a->key < b->key;
        });
    }

    bool measured(const Service& solo) const {
        return solo.profile.point != NO_ID && (strict || !solo.estimated);
    }

    // The input table has already been calibrated against the original solo
    // duration. Match the full multiset and a unique half-open load range.
    std::string correct(Id id, const std::vector<Id>& indices, std::vector<View>& rates) {
        constexpr auto missing = "uncovered_combo";
        std::map<Participant, std::vector<Id>> positions;
        for (auto i : indices) {
            const auto& solo = selected[i]->solo;
            if (measured(solo)) positions[solo.profile].push_back(i);
        }
        if (positions.empty()) {
            for (auto i : indices) {
                auto& cap = rates[i].speed;
                const auto& shared = selected[i]->solo.shared_cap;
                if (math.compare(shared, cap) < 0) cap = shared;
            }
            return {};
        }
        if (!table.contains(id) || !loads.contains(id)) return missing;
        const auto& level = loads.at(id);
        const Calibration* match = nullptr;
        for (auto& spec : table.at(id)) {
            if (spec.members.size() != indices.size() || math.compare(level, spec.begin) < 0 ||
                math.compare(level, spec.end) >= 0) continue;
            std::map<Participant, Id> counts;
            bool fits = true;
            for (auto& item : spec.members) {
                if (!positions.contains(item.profile) ||
                    ++counts[item.profile] > positions.at(item.profile).size()) {
                    fits = false;
                    break;
                }
            }
            if (!fits) continue;
            if (match) return missing;
            match = &spec;
        }
        if (!match) return missing;
        if (!match->disabled.empty()) return match->disabled;
        std::map<Participant, Id> cursor;
        for (auto& item : match->members) {
            Id i = positions.at(item.profile)[cursor[item.profile]++];
            if (!fixed_work(math, selected[i]->solo, item)) return missing;
            auto& rate = rates[i];
            rate.demands = &item.demands;
            rate.weight = item.weight;
            rate.speed = item.cap;
            rate.combination = match->combination;
        }
        return {};
    }

    // Corrections can reorder, omit or introduce the variable port.
    Channel& channel(Id i, const View& rate, Id j) {
        if (rate.combination == NO_ID) return *selected[i]->links[j].first;
        return ports.at((*rate.demands)[j].resource);
    }

    Exact share(const Exact& amount, const Exact& capacity) {
        // Positive compact integers need only one reduction. Both values
        // fit in signed 64 bits throughout, including the unreduced ratio.
        int64_t n = amount.integer_or(0), d = capacity.integer_or(0);
        if (!n || !d) return math.div(amount, capacity);
        return n == d ? math.make(1) : math.make(n, d);
    }

    void accumulate(Exact& total, const Exact& amount, const Exact& factor) {
        // All work is nonnegative. For a unit multiplier and integral
        // terms the final sum is also the widest intermediate.
        if (factor.unit()) {
            int64_t a = total.integer_or(-1), b = amount.integer_or(-1);
            if (a >= 0 && b >= 0 && a <= INT64_MAX - b) {
                total = math.make(a + b);
                return;
            }
        }
        total = math.add(total, math.mul(amount, factor));
    }

    RateResult price(bool all, std::vector<View>& rates, bool retry = false) {
        collect(all);
        rates.clear();
        Id demands = 0;
        bool has_measured = false;
        bool grow = retry || selected.size() > rates.capacity();
        for (auto member : selected) {
            const auto& solo = member->solo;
            demands = add(demands, member->links.size());
            has_measured |= measured(solo);
            grow |= solo.demands.size() > 2 || solo.domain != NO_ID;
        }
        auto check = [&] {
            auto rows = product(selected.size(), sizeof(Rate) + sizeof(RateResult::Witness) + 128);
            budget.check("rates.workspace", add(rows, product(demands, 2 * sizeof(Demand))));
        };
        if (grow) check();
        rates.reserve(selected.size());
        auto fail = [&](std::string reason, Id location, auto include) {
            if (!grow) check();
            RateResult issue;
            issue.reason = std::move(reason);
            issue.location = location;
            for (Id i = 0; i < rates.size(); ++i) {
                const auto& solo = selected[i]->solo;
                if (!include(solo)) continue;
                const auto& demands = issue.reason == "capacity" ? *rates[i].demands : solo.demands;
                issue.work.push_back({rates[i].key, solo.profile.point, demands, solo.lower});
            }
            return issue;
        };
        std::unordered_map<Id, std::vector<Id>> groups;
        Id conflict = NO_ID;
        resources.clear();
        for (auto member : selected) {
            const auto& solo = member->solo;
            if (solo.domain != NO_ID && domains.at(solo.domain).count > 1)
                groups[solo.domain].push_back(rates.size());
            rates.push_back({member->key, solo.cap, &solo.demands, solo.weight, member->flight});
            for (Id j = 0; j < member->links.size(); ++j) {
                auto& port = *member->links[j].first;
                if (port.epoch != epoch) {
                    port.reset(epoch);
                    resources.push_back(&port);
                }
                if (!has_measured || j == solo.demands.size() || solo.demands[j].amount.zero()) continue;
                if (!port.consumers++) port.domain = solo.domain;
                port.mixed |= solo.domain != port.domain || solo.domain == NO_ID;
                port.measured |= measured(solo);
                if (port.consumers > 1 && port.mixed && port.measured)
                    conflict = std::min(conflict, port.id);
            }
        }
        if (conflict != NO_ID)
            return fail("uncovered_combo", conflict, [&](const Service& s) {
                return std::ranges::any_of(s.demands, [&](const Demand& d) {
                    return d.resource == conflict && !d.amount.zero();
                });
            });
        for (Id i = 0; i < rates.size() && !groups.empty(); ++i) {
            Id domain = selected[i]->solo.domain;
            auto found = groups.find(domain);
            if (found == groups.end()) continue;
            auto reason = correct(domain, found->second, rates);
            if (!reason.empty())
                return fail(reason, domain, [=](const Service& s) { return s.domain == domain; });
            groups.erase(found);
        }

        open.clear();
        Id missing = NO_ID;
        for (Id i = 0; i < rates.size(); ++i) {
            auto& rate = rates[i];
            Id owner = selected[i]->solo.owner;
            if (owner != NO_ID && owners.at(owner).count > 1)
                rate.weight = math.div(rate.weight, math.make(owners.at(owner).count));
            Exact saturation;
            for (Id j = 0; j < rate.demands->size(); ++j) {
                const auto& [id, amount] = (*rate.demands)[j];
                auto& port = channel(i, rate, j);
                if (!port.capacity) {
                    missing = std::min(missing, id);
                    continue;
                }
                if (amount.zero()) continue;
                if (port.capacity->zero()) rate.speed = {};
                else if (rate.combination == NO_ID) {
                    auto ratio = share(amount, *port.capacity);
                    if (math.compare(ratio, saturation) > 0) saturation = ratio;
                }
            }
            // An unscaled unit weight yields ceiling = saturation when
            // the service cap is one. Otherwise derive it in the first round.
            if (!saturation.zero()) {
                if (rate.speed.unit() && rate.weight.unit() && saturation.compact())
                    rate.ceiling = saturation;
                rate.weight = math.div(rate.weight, saturation);
            }
            if (!rate.speed.zero()) open.push_back(i);
        }
        if (missing != NO_ID) return fail("capacity", missing, [](const Service&) { return true; });
        fill(rates);
        stats.priced += rates.size();
        return {};
    }

    // Until frozen, speed holds the selected cap. Each round removes every
    // participant hitting a tied bottleneck or a cap at the minimum height.
    void fill(std::vector<View>& rates) {
        for (Id i = 0; i < rates.size(); ++i) {
            auto& rate = rates[i];
            for (Id j = 0; j < rate.demands->size(); ++j) {
                auto& port = channel(i, rate, j);
                auto& amount = (*rate.demands)[j].amount;
                accumulate(port.threshold, amount, rate.speed);
            }
        }
        Id binding = 0;
        for (auto port : resources) {
            if (!port->capacity || math.compare(port->threshold, *port->capacity) <= 0) continue;
            port->binding = true;
            port->residual = *port->capacity;
            resources[binding++] = port;
        }
        resources.resize(binding);
        if (!binding) return;

        // Port eligibility is fixed for the duration of this batch.
        // Resolve only the binding edges, retaining original member and
        // demand order (including zero amounts in the arithmetic).
        edges.clear();
        for (Id i : open) {
            auto& rate = rates[i];
            rate.first = edges.size();
            for (Id j = 0; j < rate.demands->size(); ++j) {
                auto& port = channel(i, rate, j);
                if (port.binding) edges.push_back({&port, &(*rate.demands)[j].amount});
            }
            rate.end = edges.size();
        }
        while (!open.empty()) {
            std::optional<Exact> height;
            auto prior_wide = math.wide_ops;
            for (auto port : resources)
                if (port->refresh) port->slope = {};
            for (Id i : open) {
                auto& rate = rates[i];
                // The cap and weight stay fixed until this member freezes.
                // Repeat any wide operation to retain its budget checkpoints.
                if (rate.ceiling.zero() || !rate.ceiling.compact() ||
                    !rate.speed.compact() || !rate.weight.compact())
                    rate.ceiling = math.div(rate.speed, rate.weight);
                if (!height || math.compare(rate.ceiling, *height) < 0) height = rate.ceiling;
                for (auto [port, amount] : binding_edges(rate))
                    if (port->refresh) accumulate(port->slope, *amount, rate.weight);
            }
            ++stats.rounds;
            for (auto port : resources) {
                if (port->slope.zero()) continue;
                if (port->refresh) port->threshold = share(port->residual, port->slope);
                if (math.compare(port->threshold, *height) < 0) height = port->threshold;
            }
            // Unchanged incidence preserves both slope and residual. If any
            // wide operation was needed, repeat the pass in the same order.
            bool repeat_wide = math.wide_ops != prior_wide;
            for (auto port : resources) {
                port->refresh = repeat_wide;
                port->tied = !port->slope.zero() &&
                             !math.compare(math.mul(port->slope, *height), port->residual);
            }
            // Stable in-place compaction preserves summation and tie order.
            Id remaining = 0;
            for (Id i : open) {
                auto& rate = rates[i];
                auto tied = [](Edge edge) { return edge.port->tied && !edge.amount->zero(); };
                if (!rate.weight.unit() && rate.speed.compact() && rate.ceiling.compact() &&
                    math.product_within_width(*height, rate.weight) &&
                    math.compare(*height, rate.ceiling) < 0 &&
                    !std::ranges::any_of(binding_edges(rate), tied)) {
                    open[remaining++] = i;
                    continue;
                }
                auto speed = height->compact() && rate.weight.unit()
                    ? *height : math.mul(*height, rate.weight);
                bool freeze = math.compare(speed, rate.speed) >= 0;
                if (!freeze) freeze = std::ranges::any_of(binding_edges(rate), tied);
                if (!freeze) {
                    open[remaining++] = i;
                    continue;
                }
                rate.speed = speed;
                for (auto [port, amount] : binding_edges(rate)) {
                    port->residual = math.sub(port->residual, math.mul(*amount, speed));
                    port->refresh = true;
                }
            }
            open.resize(remaining);
        }
        edges.clear();
    }
};

Rates::Rates(Budget& budget, Arithmetic& math, bool full, bool strict) {
    budget.check("rates.state", sizeof(State));
    state_ = std::make_unique<State>(budget, math, full, strict);
}

Rates::~Rates() = default;
const RateStats& Rates::stats() const { return state_->stats; }

void Rates::calibration(const Calibration& spec) {
    auto& s = *state_;
    if (!s.active.empty() || spec.domain == NO_ID || spec.combination == NO_ID ||
        s.math.compare(spec.begin, spec.end) >= 0 || spec.members.size() < 2)
        throw std::invalid_argument("invalid calibration");
    Id bytes = product(spec.members.size(), sizeof(Correction));
    for (auto& member : spec.members) {
        if (member.profile.point == NO_ID) throw std::invalid_argument("missing point");
        if (!member.profile.channels) throw std::invalid_argument("invalid channels");
        if (spec.disabled.empty()) validate(s.math, member.demands, member.weight, member.cap);
        bytes = add(bytes, product(member.demands.size(), sizeof(Demand)));
    }
    s.budget.check("rates.calibration", add(bytes, sizeof(Calibration) + spec.disabled.size()));
    s.table[spec.domain].push_back(spec);
}

void Rates::load(Id id, const Exact& level) {
    auto& s = *state_;
    if (id == NO_ID) throw std::invalid_argument("invalid load domain");
    if (!s.loads.contains(id)) s.budget.check("rates.load", sizeof(Exact) + 128);
    else if (!s.math.compare(s.loads.at(id), level)) return;
    s.loads[id] = level;
    if (s.domains.contains(id) && s.domains.at(id).head) s.mark(*s.domains.at(id).head->member);
}

void Rates::capacity(Id id, const Exact& amount) {
    auto& s = *state_;
    if (id == NO_ID || s.math.compare(amount, {}) < 0)
        throw std::invalid_argument("invalid capacity");
    auto& port = s.ports[id];
    if (port.capacity && !s.math.compare(*port.capacity, amount)) return;
    port.capacity = amount;
    if (port.head) s.mark(*port.head->member);
}

void Rates::join(Id key, const Service& service, InFlight* flight) {
    auto& s = *state_;
    if (key == NO_ID || s.active.contains(key)) throw std::invalid_argument("invalid participant");
    if (!service.profile.channels) throw std::invalid_argument("invalid channels");
    validate(s.math, service.demands, service.weight, service.cap);
    if (s.math.compare(service.shared_cap, {}) < 0 || s.math.compare(service.shared_cap, s.math.make(1)) > 0)
        throw std::invalid_argument("invalid shared cap");
    Id count = service.demands.size();
    if (service.variable_resource != NO_ID && !contains(service.demands, service.variable_resource))
        ++count;
    // Prepare every potentially throwing insertion before publishing links.
    // The seeds array also has room for all breakaway pieces on removal.
    if (s.seeds.capacity() <= s.active.size())
        s.seeds.reserve(std::max<Id>(8, product(s.active.size(), 2)));
    for (auto& demand : service.demands) s.ports.try_emplace(demand.resource);
    if (service.variable_resource != NO_ID) s.ports.try_emplace(service.variable_resource);
    if (service.owner != NO_ID) s.owners.try_emplace(service.owner);
    if (service.domain != NO_ID) s.domains.try_emplace(service.domain);
    auto& member = s.active.try_emplace(key, key, service, count, &s.pool).first->second;
    member.flight = flight;
    Id index = 0;
    auto connect = [&](Id id) {
        auto& [port, link] = member.links[index++];
        port = &s.ports.at(id);
        port->id = id;
        port->attach(link, member);
        ++s.stats.attachments;
    };
    for (auto& demand : service.demands) connect(demand.resource);
    if (index < count) connect(service.variable_resource);
    if (service.owner != NO_ID) {
        s.owners.at(service.owner).attach(member.owner, member);
        ++s.stats.attachments;
    }
    if (service.domain != NO_ID) {
        s.domains.at(service.domain).attach(member.domain, member);
        ++s.stats.attachments;
    }
    s.mark(member);
    s.stats.peak_members = std::max<Id>(s.stats.peak_members, s.active.size());
}

void Rates::leave(Id key) {
    auto& s = *state_;
    auto& member = s.active.at(key);
    auto unlink = [&](auto& groups, Id id, Link& link) {
        if (id == NO_ID) return;
        auto& group = groups.at(id);
        s.remove(group, link);
        if (!group.count) groups.erase(id);
    };
    s.remove_seed(member);
    unlink(s.owners, member.solo.owner, member.owner);
    unlink(s.domains, member.solo.domain, member.domain);
    for (auto& [port, link] : member.links) {
        s.remove(*port, link);
        if (!port->count && !port->capacity) {
            Id id = port->id;
            s.ports.erase(id);
        }
    }
    s.active.erase(key);
}

RateResult Rates::rebalance(RateResult scratch) {
    auto& s = *state_;
    ++s.stats.batches;
    scratch.views.clear();
    scratch.reason.clear();
    scratch.work.clear();
    scratch.location = NO_ID;
    if (s.active.empty() || (!s.full && s.seeds.empty())) return scratch;
    auto issue = s.price(s.full, scratch.views);
    if (!issue.reason.empty()) {
        // Capacity diagnostics include all work, even in independent components.
        if (s.selected.size() != s.active.size()) return s.price(true, scratch.views, true);
        return issue;
    }
    for (auto member : s.seeds) member->seed = NO_ID;
    s.seeds.clear();
    return scratch;
}

}  // namespace costmodel::sim
