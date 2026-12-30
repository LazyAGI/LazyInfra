#include "simulation/sequence.hpp"

namespace costmodel::sim {
namespace {
using columns::Tag;
using columns::Dense;
using columns::product;
using Text = std::string_view;

using records::present;
using records::flag;
using records::equal;
using records::find;
using records::lookup;
using records::replace;
Value or_null(Builder& b, Value v) { return v ? v : b.null(); }

// Direct-mapped accelerator for repeated references to interned record IDs.
// The ordered lookup remains authoritative on a miss or a different store.
template<class Key>
Dense dictionary_index(columns::Budget& budget, Id count, Key key) {
    if (count < 64) return {};
    try {
        Dense table(budget, add(product(count,2),1), count, 1, "simulation.dictionary");
        for (Id i = 0; i < count; ++i) table.set(key(i).id % table.size(), i+1);
        return table;
    } catch (const columns::MemoryLimit&) {
        return {};
    }
}

template<class Key>
Id indexed_row(const Dense& index, Value key, Key at) {
    if (!index.size()) return NO_ID;
    Id row = index[key.id % index.size()];
    return row && at(row-1) == key ? row-1 : NO_ID;
}
}

std::map<Id, Id> Input::observation_devices() const {
    // Grid launches prefer g<rank>, then the device in machine order.
    // The observation reader resolves repeated names to their last rank.
    std::map<std::string_view, Id> named;
    for (const auto& [key, device] : hardware.devices) {
        auto name = symbol(key);
        if (name.tag() == columns::Tag::text) named.emplace(name.text(), key);
    }
    std::map<Id, Id> labels;
    for (Id rank = 0; rank < meta.machines.size(); ++rank) {
        auto found = named.find("g" + std::to_string(rank));
        Id key = found == named.end() ? ids_.at(meta.machines.key(rank)) : found->second;
        labels[key] = rank;
    }
    return labels;
}

Id Input::intern(Value v) {
    auto [it, added] = ids_.try_emplace(v, symbols_.size());
    if (added) {
        make_room(symbols_, budget_, "simulation.symbols");
        symbols_.push_back(v);
    }
    return it->second;
}

Id Input::external(Value v) {
    if (!present(v)) return NO_ID;
    auto [it, added] = external_ids_.try_emplace(v, add(external_start_, externals_.size()));
    if (added) {
        make_room(externals_, budget_, "simulation.external");
        externals_.push_back(v);
    }
    return it->second;
}

Id Input::ordinal(Value key) const {
    if (key.tag() == Tag::integer) {
        Id i = key.number();
        require(i < n(), "instruction ordinal out of range");
        return i;
    }
    if (formula_) {
        Id i = key.get("call").number();
        require(i < n(), "unknown instruction");
        if (!final_.contains(i) || !equal(key, final_.at(i).get("instruction"))) {
            Builder check(budget_);
            require(equal(key, instruction(check,i)), "unknown instruction");
        }
        return i;
    }
    // The sealed ordering covers references from every input dictionary.
    auto row = indexed_row(instruction_index_, key, [&](Id i) { return base().field(i,"id"); });
    if (row != NO_ID) return row;
    Id pos = records::find_key(n(), [&](Id i) { return base().field(positions_[i], "id"); }, key);
    require(pos != NO_ID, "unknown instruction");
    return positions_[pos];
}

Id Input::host_slot(Id index) const {
    const auto& slots = hosts_.at(base().rank[index]);
    return slots[plan.rows->stream(index) % slots.size()];
}

void Input::index_plan() {
    const auto& bound = *plan.rows;
    const auto& graph = base().graph;
    formula_ = !base().details->instructions.size();
    if (formula_) {
        auto terminals = doc.get("terminals");
        for (Id j = 0; j < terminals.size(); ++j) {
            auto signal = terminals.item(j);
            final_.emplace(signal.get("instruction").get("call").number(), signal);
        }
    }
    auto connections = doc.get("submission_connections");
    for (Id r = 0; r < bound.plan.ranks(); ++r) {
        auto& slots = hosts_[r];
        slots.push_back(intern(names_.tuple({names_.text("host"), names_.integer(r)})));
        Id count = r < connections.size() ? connections.item(r).number() : 1;
        require(count && count <= 256, "submission connections");
        for (Id j = 1; j < count; ++j)
            slots.push_back(intern(names_.tuple({names_.text("host"), names_.integer(r), names_.integer(j)})));
    }
    for (Id t = 0; t < bound.plan.queues(); ++t) {
        auto queue = bound.plan.queue(t);
        if (!queue.size()) continue;
        auto issuer = bound.issuer(queue[0]);
        auto thread = intern(names_.integer(issuer));
        threads_[issuer] = thread;
        queues_.push_back({thread,queue});
    }
    if (!meta.summary) {
        auto order = columns::allocate<Id>(budget_, n(), "simulation.execution_order");
        std::iota(order.begin(), order.end(), Id{0});
        named_ = Dense(budget_, n(), n());
        if (formula_) {
            auto key = [&](Id i) {
                auto p = base().service(i);
                auto name = p.get("role").text();
                auto stage = name == "publish" ? Text("update") :
                             p.get("phase") ? p.get("phase").text() : name;
                return std::tuple{base().rank[i], stage, name == "publish" ? 0 : base().layer(i)+1, name, i};
            };
            std::ranges::sort(order, {}, key);
            // Packed instructions publish a single implicit output in key order.
            producer_ = Dense(budget_, n(), n());
            for (Id i = 0; i < n(); ++i) {
                producer_.set(i, order[i]);
                named_.set(order[i], i);
            }
        } else {
            positions_ = Dense(budget_, n(), n());
            instruction_index_ = dictionary_index(budget_, n(), [&](Id i) { return base().field(i,"id"); });
            for (Id i = 0; i < n(); ++i) {
                positions_.set(graph.keys()[i], i);
                order[graph.keys()[i]] = i;
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](Id a, Id b) {
            return base().wave(a) < base().wave(b);
        });
        order_ = Dense(budget_, n(), n());
        inverse_ = Dense(budget_, n(), n());
        for (Id i = 0; i < n(); ++i) {
            order_.set(i, order[i]);
            inverse_.set(order[i], i);
        }
    }
    auto channels = bound.root("channels");
    for (Id j = 0; j < channels.size(); ++j) {
        auto channel = channels.item(j);
        messages_[ordinal(channel.get("send"))] = j;
        messages_[ordinal(channel.get("receive"))] = j;
    }
    auto tables = bound.root("fetches");
    for (Id j = 0; j < tables.size(); ++j) {
        Value specs = tables.item(j);
        for (Id k = 0; k < specs.size(); ++k) {
            auto spec = specs.item(k);
            fetches_[ordinal(spec.get("command"))] = spec;
            if (present(spec.get("group")))
                joint_.emplace(intern(spec.get("group")), intern(spec.get("serial")));
        }
    }
    local &= fetches_.empty() && alternatives.empty();
    if (!formula_) {
        for (Id i = 0; i < n(); ++i) {
            auto attr = base().field(i, "attrs");
            auto runtime = attr.get("runtime");
            bool submit = base().field(i, "id").get("purpose").text() == "submit";
            if (submit || runtime.size() || bound.wait_device(i).size() ||
                    (!meta.multi && bound.host(i).size())) local = false;
            bool joint = flag(runtime.get("joint"));
            if (submit || joint) {
                Pair key{intern(attr.get("group")), intern(attr.get("serial"))};
                groups_[key].push_back(i);
                if (joint) joint_.insert(key);
            }
        }
    }
    if (local && queues_.size() > 1)
        std::ranges::sort(queues_, {}, [&](const Queue& q){ return symbol(q.thread).number(); });
    for (Id i=0; i<queues_.size(); ++i) by_issuer.emplace(queues_[i].thread,i);
    if (!fetches_.empty() || (meta.multi && sequence.size() > 1)) {
        for (Id i = 0; i < n(); ++i) {
            if (bound.plan.prev(i) != NO_ID) continue;
            auto& stream = streams_[base().rank[i]].emplace_back();
            for (Id j = i; j != NO_ID; j = bound.plan.next(j)) stream.push_back(j);
        }
    }
}

std::optional<Value> Input::channel_output(Id i, Value key) const {
    auto purpose = key.get("purpose").text();
    if (purpose != "send" && purpose != "receive") return {};
    auto channel = plan.rows->root("channels").item(messages_.at(i));
    return channel.get(purpose == "send" ? "safe" : "readable");
}

void Input::index_outputs() {
    if (!meta.summary && !formula_) {
        for (Id pos = 0; pos < n(); ++pos) {
            Id i = positions_[pos];
            Id first = outputs_.size();
            auto provided = base().field(i, "provides");
            make_room(outputs_, budget_, "simulation.outputs", add(provided.size(),1));
            for (Id k = 0; k < provided.size(); ++k) outputs_.push_back(provided.item(k));
            if (auto output = channel_output(i,base().field(i,"id"))) outputs_.push_back(*output);
            std::sort(outputs_.begin()+first, outputs_.end(), records::less);
            named_.grow(budget_, outputs_.size());
            named_.set(i, first);
        }
        producer_ = Dense(budget_, outputs_.size(), n());
        for (Id pos = 0; pos < n(); ++pos) {
            Id i = positions_[pos];
            Id end = pos+1 == n() ? outputs_.size() : named_[positions_[pos+1]];
            for (Id j = named_[i]; j < end; ++j) producer_.set(j, i);
        }
    }
    cancel_signal = add(size(), product(producer_.size(), sequence.size()));
    finished_ = add(cancel_signal, 1);
    pause_ = add(finished_, size());
    started_ = add(pause_, size());
    default_signal_ = add(started_, size());
    external_start_ = add(default_signal_, size());
    if (meta.summary) {
        default_signal_ = size()+sequence.cancel_ns.has_value();
        if (!sequence.cancel_ns) cancel_signal = NO_ID;
    }
}

Id Input::named(Id f, Id i, Value descriptor) const {
    if (meta.summary) return i;
    Id j = named_[i];
    if (!formula_ && descriptor) {
        while (j < outputs_.size() && producer_[j] == i && !equal(outputs_[j], descriptor)) ++j;
    }
    require(j < producer_.size() && producer_[j] == i, "unknown output");
    return size() + j*sequence.size()+f;
}

Id Input::find_signal(Id f, Value key) const {
    return named(f, ordinal(key.get("instruction")), key);
}

Id Input::publication(Id signal) const {
    if (meta.summary) return signal < size() ? signal : NO_ID;
    if (signal < size() || signal >= cancel_signal) return NO_ID;
    Id j = signal-size();
    return id(j%sequence.size(), producer_[j/sequence.size()]);
}

Id Input::release(Id row) const { return meta.summary ? row : finished_+row; }

Value Input::instruction(Builder& b, Id i) const {
    if (!formula_) return base().field(i, "id");
    auto p = base().service(i);
    auto name = p.get("role");
    bool publish = name.text() == "publish";
    auto stage = publish ? b.text("update") : p.get("phase") ? p.get("phase") : name;
    auto purpose = publish ? b.text("control") : p.get("purpose") ? p.get("purpose") : b.text("original");
    return b.record("costmodel.contracts.InstructionId", {
        {"rank",b.integer(base().rank[i])}, {"stage",stage},
        {"layer",publish ? b.null() : b.integer(base().layer(i))}, {"operation",name},
        {"call",b.integer(i)}, {"block",publish ? b.null() : b.integer(base().block(i))},
        {"purpose",purpose}});
}

Value Input::execution(Builder& b, Id row) const {
    if (meta.summary) return b.integer(row);
    return instance(b,row,instruction(b,index(row)));
}

Value Input::instance(Builder& b, Id row, Value key) const {
    Id i = index(row);
    auto k = sequence.frame(frame_of(row));
    auto wave = base().wave(i);
    return b.record("costmodel.contracts.ExecutionId", {
        {"config",meta.plan}, {"sequence",b.integer(sequence.index)}, {"cycle",b.integer(k.cycle)},
        {"attempt",b.integer(k.attempt)}, {"microbatch",wave ? b.integer(*wave) : b.null()},
        {"instruction",key}});
}

Value Input::output(Builder& b, Id row, Value descriptor) const {
    auto eid = meta.summary ? instance(b,row,descriptor.get("instruction")) : execution(b,row);
    if (descriptor) return replace(b, descriptor, {{"execution", eid}});
    if (auto it = final_.find(index(row)); it != final_.end())
        return replace(b, it->second, {{"execution", eid}});
    Value key = eid.get("instruction");
    return b.record("costmodel.contracts.SignalId", {
        {"instruction",key}, {"result",b.text("done")}, {"block",key.get("block")},
        {"phase",b.text("complete")}, {"execution",eid}});
}

Value Input::published_terminal(Builder& b, Id row, Id signal) const {
    // Packed rows have one output. Ordinary rows can have several, each
    // repeated at consecutive signal IDs across frames.
    auto it = final_.find(formula_ ? index(row) : signal-frame_of(row));
    return it == final_.end() ? Value{} : output(b,row,it->second);
}

Value Input::signal(Builder& b, Id key) const {
    if (key == NO_ID) return b.null();
    if (key < size()) return execution(b, key);
    if (meta.summary && key >= default_signal_ && key < default_signal_+size())
        return b.tuple({b.text("submitted"),execution(b,key-default_signal_)});
    if (key < cancel_signal && !meta.summary) {
        Id row = publication(key);
        return output(b, row, formula_ ? Value{} : outputs_.at((key-size())/sequence.size()));
    }
    if (key == cancel_signal) return b.tuple({b.text("cancel")});
    if (key >= external_start_) return externals_.at(key-external_start_);
    constexpr Text tags[] = {"finished","pause","started","submitted"};
    Id token = key - finished_;
    return b.tuple({b.text(tags[token/size()]), execution(b, token%size())});
}

const Profile& Input::profile(Id row) const {
    Id i = index(row);
    if (!alternatives.empty()) {
        auto found = alternatives.find({frame_of(row)%sequence.period, i});
        if (found != alternatives.end()) return profiles.at(found->second);
    }
    return profiles.at(base().profile(i));
}

void Input::index_storage() {
    if (!formula_) objects_ = plan.rows->root("storage").get("objects");
    make_room(kinds_, budget_, "simulation.kinds", formula_ ? base().profiles() : objects_.size());
    if (formula_) {
        for (Id j = 0; j < doc.get("initial").size(); ++j)
            initial_.insert(doc.get("initial").item(j).number());
        for (Id p = 0; p < base().profiles(); ++p)
            kinds_.push_back(intern(base().details->service(p).get("role")));
        for (Id i = 0; i < n(); ++i)
            if (symbol(kinds_[base().profile(i)]).text() == "W") initial_.insert(i);
    } else {
        storage_index_ = dictionary_index(budget_, objects_.size(), [&](Id i) { return objects_.key(i); });
        for (Id j = 0; j < objects_.size(); ++j) {
            auto obj = objects_.item(j);
            Id i = ordinal(obj.get("acquire"));
            intern(obj.get("id").get("domain"));
            kinds_.push_back(intern(obj.get("category")));
            acquisitions_[i].push_back(j);
        }
        auto owners = plan.rows->root("initial");
        for (Id j = 0; j < owners.size(); ++j) initial_.insert(storage_id(0, owners.item(j)));
    }
    for (Id j : initial_) {
        auto req = request(0, j, true);
        if (req.size) initial.push_back(std::move(req));
    }
    std::ranges::sort(initial, {}, &MemoryRequest::location);
}

void Input::index() {
    auto dictionary = doc.get("symbols");
    make_room(symbols_, budget_, "simulation.symbols", dictionary.size());
    for (Id i = 0; i < dictionary.size(); ++i) {
        auto v = dictionary.item(i);
        symbols_.push_back(v);
        ids_.try_emplace(v, i);
    }
    device_ = intern(names_.text("device"));
    default_ = intern(names_.text("default"));
    memory_key = intern(names_.text("memory"));
    stream_ = names_.text("stream").id;
    for (auto& pool : hardware.pools) {
        // Summary pools use the exact default policy, including the quota,
        // placement and blocking options, even when ideal placement is set.
        if (pool.policies.size() == 1 && pool.policies.contains(default_) &&
                pool.policies.at(default_) == PoolPolicy{.ideal=true})
            meta.ideal.emplace(pool.device, pool.domain);
    }
    if (window_failure) return;
    require(base().details != nullptr && profiles.size() >= base().profiles(), "missing base templates");
    index_plan();
    index_outputs();
    for (Id j = 0; j < profiles.size(); ++j) {
        auto& p = profiles[j];
        p.options = p.fields.get("options");
        p.inputs = p.fields.get("inputs");
        p.publications = p.fields.get("publications");
        p.missing = p.fields.get("missing").size() != 0;
        auto opts = p.options;
        p.once = flag(opts.get("once"));
        if (j < base().profiles()) {
            auto service = base().details->service(j);
            auto attrs = formula_ ? service : service.get("attrs");
            p.cold = flag(attrs.get("semantic").get("cold_start_only"));
            flag(attrs.get("traits").get("state_commit"));
        }
        if (auto capture = opts.get("capture")) external(capture);
        auto pools = opts.get("pools");
        for (Id i=0; i<pools.size(); ++i) intern(pools.item(i));
    }
    auto domains = doc.get("domains");
    bool remapped = false;
    for (Id i=0; i<domains.size(); ++i) {
        auto source = domains.key(i), target = domains.item(i);
        Pair from{source.item(0).number(),intern(source.item(1))};
        Pair to{target.item(0).number(),intern(target.item(1))};
        domains_.emplace(from,to);
        if (from.second == device_ && from != to) remapped = true;
    }
    static_edges = meta.summary && sequence.size() == 1 && !sequence.limits.host_bytes;
    // Generated allocations use only the device domain. A machine can also
    // expose independent CPU/NUMA pools, which retain their own initial state.
    ideal_versions = static_edges && formula_ && !remapped &&
        std::ranges::all_of(hardware.pools, [&](const Pool& pool) {
            if (pool.domain != device_) return true;
            return meta.ideal.contains({pool.device,pool.domain});
        });
    index_storage();
    // Resource callbacks follow the original typed key order, even when a
    // device name doubles as a slot label.
    std::multimap<Value,Resource,Less> resources;
    resources.emplace(symbol(memory_key),Resource{ResourceClass::memory,0});
    for (auto [key,limit] : hardware.limits)
        resources.emplace(symbol(key),Resource{ResourceClass::slot,key});
    for (auto& [device,spec] : hardware.devices) {
        auto key = names_.tuple({names_.text("grid"),symbol(device)});
        resources.emplace(key,Resource{ResourceClass::grid,device});
    }
    Id rank = 0;
    for (auto& [v, resource] : resources) resource_order[resource] = rank++;
}

Id Input::storage_id(Id f, Value key) const {
    if (formula_) {
        Id i = key.get("ordinal").number();
        require(i < n() && key.get("device").number() == base().peer(i) &&
                key.get("domain").text() == "device", "unknown storage");
        return base().persistent(i) ? i : f*n()+i;
    }
    Id i = indexed_row(storage_index_, key, [&](Id row) { return objects_.key(row); });
    if (i == NO_ID) i = find(objects_, key);
    require(i != NO_ID, "unknown storage");
    if (flag(objects_.item(i).get("persistent"))) return i;
    return add(product(f, objects_.size()), i);
}

Value Input::storage(Builder& b, Id key) const {
    if (!formula_) return b.tuple({b.integer(key / objects_.size()), objects_.key(key % objects_.size())});
    Id i = key%n();
    auto sid = b.record("costmodel.contracts.StorageId", {
        {"device",b.integer(base().peer(i))},{"domain",symbol(device_)},{"ordinal",b.integer(i)}});
    return b.tuple({b.integer(key/n()),sid});
}

Id Input::acquire(Id key) const {
    if (formula_) return id(key/n(), key%n());
    return id(key/objects_.size(), ordinal(objects_.item(key%objects_.size()).get("acquire")));
}

MemoryRequest Input::direct(Id i) const {
    MemoryRequest request{base().slots(i), base().peer(i), device_, default_, i, i,
                          kinds_[base().profile(i)]};
    request.owner = base().persistent(i);
    return request;
}

MemoryRequest Input::request(Id f, Id j, bool initial) const {
    if (ideal_versions) return direct(j);
    auto obj = formula_ ? Value{} : objects_.item(j);
    Id owner = id(f,formula_ ? j : ordinal(obj.get("acquire")));
    const auto& settings = profile(owner);
    auto opts = settings.options;
    MemoryRequest req;
    if (formula_) {
        req = direct(j);
        if (opts.size()) {
            auto selected = [&](Value sid) {
                return sid && sid.get("ordinal") && sid.get("ordinal").number() == j &&
                       sid.get("device").number() == req.device && sid.get("domain").text() == "device";
            };
            auto pools = opts.get("pools");
            for (Id i = 0; i < pools.size(); ++i)
                if (selected(pools.key(i))) req.pool = ids_.at(pools.item(i));
            if (!initial && selected(opts.get("dynamic_allocation")))
                req.size = settings.fields.get("bound").get("buffer").number();
        }
        if (!req.owner) {
            req.storage = f*n()+j;
            req.accesses.push_back(release(owner));
            for (Id reader : base().graph.readers(j)) req.accesses.push_back(release(id(f,reader)));
        }
    } else {
        Value sid = objects_.key(j);
        auto selected = lookup(opts.get("pools"), sid);
        req.device = sid.get("device").number();
        req.domain = ids_.at(sid.get("domain"));
        req.size = obj.get("size").number();
        req.ordinal = sid.get("ordinal").number();
        req.pool = selected ? ids_.at(selected) : default_;
        req.owner = flag(obj.get("persistent"));
        req.kind = kinds_[j];
        req.storage = (req.owner ? 0 : f*objects_.size())+j;
        if (!initial) {
            auto bound = settings.fields.get("bound");
            if (equal(opts.get("dynamic_allocation"), sid) ||
                    (present(bound.get("cost")) &&
                     obj.get("expression").get("traits").get("projection").text() == "y"))
                req.size = bound.get("buffer").number();
            if (auto dynamic = lookup(settings.fields.get("sizes"), sid)) req.size = dynamic.number();
        }
        if (!req.owner) {
            auto uses = obj.get("release");
            for (Id k = 0; k < uses.size(); ++k)
                req.accesses.push_back(release(id(f, ordinal(uses.item(k)))));
            if (req.accesses.empty()) req.accesses.push_back(release(owner));
        }
    }
    if (opts.size()) {
        req.outside = flag(opts.get("outside"));
        auto capture = opts.get("capture");
        if (present(capture)) req.capture = external_ids_.at(capture);
    }
    auto found = domains_.find({req.device,req.domain});
    if (found != domains_.end()) std::tie(req.device,req.domain) = found->second;
    return req;
}

Id Input::timer_signal(Id f, Value name) {
    return external(names_.tuple({names_.text("timer"), names_.integer(f), name}));
}

void Input::attempt(Id f, Attempt& frame) {
    frame.queues = queues_;
    frame.remaining = n();
    auto signals = doc.get("terminals");
    for (Id i = 0; i < signals.size(); ++i) {
        auto descriptor = signals.item(i);
        frame.terminals.push_back(find_signal(f,descriptor));
        if (!f && !formula_ && !meta.recording.detail)
            final_.emplace(frame.terminals.back(),descriptor);
    }
    auto timers = doc.get("updates").item(f%sequence.period).get("timers");
    for (Id i = 0; i < timers.size(); ++i) {
        auto t = timers.item(i);
        Timer timer{timer_signal(f,t.item(0)), t.item(1).number()};
        for (Id j = 0; j < t.item(2).size(); ++j) timer.trim.push_back(t.item(2).item(j).number());
        frame.timers.push_back(std::move(timer));
    }
    if (f && (!formula_ || !alternatives.empty())) {
        for (Id i = 0; i < n(); ++i) {
            if (profiles[base().profile(i)].cold || profile(id(f,i)).once) {
                frame.skipped.push_back(id(f,i));
                --frame.remaining;
            }
        }
    }
    if (meta.multi && sequence.size() > 1) {
        std::set<Id> skipped(frame.skipped.begin(), frame.skipped.end());
        for (auto& [rank, streams] : streams_) {
            for (auto& stream : streams) {
                auto [it, inserted] = lanes_.try_emplace({rank,plan.rows->stream(stream.front())},lanes_.size());
                Id last = NO_ID;
                bool gap = false;
                for (Id i : stream) {
                    if (skipped.contains(id(f,i))) gap = true;
                    else {
                        if (gap && last != NO_ID) bridges[id(f,i)] = last;
                        last = id(f,i);
                        gap = false;
                    }
                }
                if (last != NO_ID) lane_tails[{f,it->second}] = last;
            }
        }
    }
}

void Input::retire(Id f, Dependencies& deps, const Slots& tails) {
    if (meta.summary) return;
    for (Id j = 0; j < producer_.size(); ++j) deps.forget(size() + j*sequence.size() + f);
    for (Id i = 0; i < n(); ++i) {
        Id row = id(f,i);
        auto lane = lanes_.find({base().rank[i],plan.rows->stream(i)});
        if (lane == lanes_.end() || !tails.contains(lane->second) || tails.at(lane->second) != row)
            deps.forget(release(row));
        deps.forget(started_+row);
        deps.forget(pause_+row);
    }
    lane_tails.erase(lane_tails.lower_bound({f,0}), lane_tails.lower_bound({f+1,0}));
    bridges.erase(bridges.lower_bound(f*n()), bridges.lower_bound((f+1)*n()));
}

void Input::message(Id row, Task& task, Builder* b, Value* transfer) const {
    Id f = frame_of(row), i = index(row);
    if (formula_ && base().rank[i] != base().peer(i)) {
        Id size = base().slots(i);
        task.channel = Message{row, row, row, size, size};
        task.receive = task.posted = row;
        if (transfer) {
            auto name = base().service(i).get("role");
            Value source = b->integer(base().rank[i]), dest = b->integer(base().peer(i));
            auto key = b->record("costmodel.contracts.MessageKey", {
                {"group",b->tuple({name,source,dest})}, {"update",b->integer(0)},
                {"microbatch",b->integer(*base().wave(i))},{"stage",name},{"call",b->integer(i)},
                {"round",b->integer(0)},{"channel",b->integer(0)},{"source",source},
                {"destination",dest},{"kind",b->text("data")},{"block",b->integer(base().block(i))}});
            *transfer = b->record("costmodel.exchange.Message", {
                {"key",key},{"payload",b->integer(size)},{"wire",b->integer(size)},
                {"path",b->tuple({})},{"reduce",b->boolean(false)},{"after",b->tuple({})},
                {"credit",b->null()},{"protocol",b->text("dma")},{"offset",b->integer(0)},
                {"shard",b->integer(0)},{"route",b->null()}});
        }
        return;
    }
    if (!messages_.contains(i)) return;
    auto channels = plan.rows->root("channels");
    Id j = messages_.at(i);
    auto channel = channels.item(j);
    auto msg = lookup(base().root("messages"), channels.key(j));
    Id sender = id(f,ordinal(channel.get("send")));
    Id receiver = id(f,ordinal(channel.get("receive")));
    Id key = f*channels.size()+j;
    auto& src = profile(sender);
    auto opts = src.options;
    Id payload = msg.get("payload").number(), wire = msg.get("wire").number();
    if (opts.get("payload") || opts.get("payload_expr")) {
        if (auto value = src.fields.get("bound").get("payload")) payload = value.number();
    }
    if (auto value = opts.get("wire")) wire = value.number();
    if (sender == row) {
        task.channel = Message{key,sender,receiver,payload,wire};
        task.posted = receiver;
    }
    if (receiver == row) task.receive = key;
    if (transfer) *transfer = replace(*b,msg,{{"payload",b->integer(payload)},{"wire",b->integer(wire)}});
}

void Input::ports(Id row, Launch& state) {
    Id f = state.frame, i = index(row);
    auto& graph = base().graph;
    auto& plan_columns = plan.rows->plan;
    auto opts = state.profile->options;
    std::unordered_map<Id,Id> port_positions;
    auto add_port = [&](Value key, Id sig, bool indexed = false) {
        // A port retains its typed D01 key even when two numeric aliases
        // resolve to one physical producer.
        Id name = key.id;
        auto [it, added] = port_positions.emplace(name,state.ports.size());
        if (added) state.ports.push_back({name,sig,indexed});
        else state.ports[it->second] = {name,sig,indexed};
    };
    if (stage_totals) {
        if (static_edges) {
            // Static predecessor lists normally stay in the plan. Only a
            // stalled run needs the port IDs for the terminal wait graph.
            Id count = 0;
            for ([[maybe_unused]] Id p : plan_columns.predecessors(i)) ++count;
            budget_.check("projection.active",product(count,sizeof(Port)+sizeof(decltype(port_positions)::value_type)));
            state.ports.reserve(count);
            port_positions.reserve(count);
        }
        for (Id p : plan_columns.predecessors(i))
            add_port(names_.integer(p),release(id(f,p)),true);
        return;
    }
    auto op = [&](Text tag, Value name, Id sig) {
        add_port(names_.tuple({names_.text(tag),name}), sig,
                 tag == "read" || tag == "dependency" || tag == "order");
    };
    std::set<Id> required, seen;
    if (formula_) {
        Id j = 0;
        for (Id p : graph.parents(i)) {
            op("dependency",names_.integer(j++),named(f,p,{}));
            required.insert(p);
        }
    } else {
        auto requires_list = base().field(i, "requires");
        auto reads = base().field(i,"reads");
        auto parents = base().reads(i);
        std::unordered_map<Id,Value> first;
        if (reads.size()) {
            for (Id k = 0; k < requires_list.size(); ++k) {
                auto descriptor = requires_list.item(k);
                first.try_emplace(ordinal(descriptor.get("instruction")),descriptor);
            }
        }
        for (Id j = 0; j < reads.size(); ++j) {
            Id p = parents[j];
            auto it = first.find(p);
            auto descriptor = it == first.end() ? base().field(p,"provides").item(0) : it->second;
            Id signal = named(f,p,descriptor);
            op("read", reads.key(j), signal);
            seen.insert(signal);
        }
        for (Id j = 0; j < requires_list.size(); ++j) {
            auto descriptor = requires_list.item(j);
            Id producer = ordinal(descriptor.get("instruction"));
            Id signal = named(f,producer,descriptor);
            required.insert(producer);
            if (seen.insert(signal).second) op("dependency", names_.integer(j), signal);
        }
    }
    for (Id p : plan_columns.predecessors(i)) {
        if (required.contains(p)) continue;
        op("order",meta.empty_boundary ? names_.integer(p) : instruction(names_,p),release(id(f,p)));
    }
    auto waits = opts.get("wait");
    for (Id j = 0; j < waits.size(); ++j)
        op("runtime", waits.item(j), release(id(f,ordinal(waits.item(j)))));
    auto timers = opts.get("timers");
    for (Id j = 0; j < timers.size(); ++j) {
        auto name = timers.item(j);
        op("timer",name,timer_signal(f,name));
    }
    if (meta.empty_boundary && plan_columns.prev(i) != NO_ID)
        state.ports.push_back({stream_, release(id(f,plan_columns.prev(i))),true});
    auto extra = opts.get("signals");
    for (Id j = 0; j < extra.size(); ++j) {
        auto key = extra.item(j);
        op("external",key,external(key));
    }
}

void Input::attach(Launch& state, Id tail) {
    if (static_edges) return;
    ports(state.task.row, state);
    if (tail != NO_ID) {
        state.tail = tail;
        bool indexed = frame_of(tail) == state.frame &&
                       plan.rows->plan.prev(index(state.task.row)) == index(tail);
        state.ports.push_back({stream_, release(tail), indexed});
    }
}

void Input::launch(Id row, Launch& state) {
    Id i = index(row), f = frame_of(row);
    auto& p = profile(row);
    auto& bound = *plan.rows;
    state.profile = &p;
    state.frame = f;
    auto& task = state.task;
    task.row = task.key = row;
    task.rank = base().rank[i];
    task.member = formula_ || meta.empty_boundary ? i : row;
    task.priority = bound.priority(i);
    auto sync = bound.plan.sync_cost(i, hardware.costs.at(task.rank));
    task.wait = sync[1];
    task.record = sync[2];
    Id submit = bound.submit(i);
    state.cost = add(submit ? submit : p.extra, sync[0]);
    state.submitted = default_signal_+row;
    state.started = started_+row;
    state.slot = host_slot(i);
    state.thread = threads_.at(bound.issuer(i));
    state.lane = lanes_.try_emplace({task.rank,bound.stream(i)},lanes_.size()).first->second;
    for (Id parent : bound.host(i)) state.host.push_back(id(f,parent));
    if (meta.multi && sequence.size() > 1) {
        if (bridges.contains(row)) state.host.push_back(bridges.at(row));
        if (!lane_tails.empty()) {
            for (Id prior = lane_tails.begin()->first.first; prior < f; ++prior) {
                auto it = lane_tails.find({prior,state.lane});
                if (it != lane_tails.end()) state.host.push_back(it->second);
            }
        }
    }
    if (!fixed || !local || meta.multi)
        for (Id parent : bound.plan.predecessors(i)) state.parents.push_back(id(f,parent));
    auto opts = p.options;
    if (formula_) {
        if (!meta.summary) task.outputs.push_back(named(f,i,{}));
        if (base().slots(i) && (!initial_.contains(i) || (f && !base().persistent(i))))
            task.memory.push_back(request(f,i,false));
        if (!opts.size()) {
            task.outputs.push_back(release(row));
            message(row, task);
            return;
        }
    }
    auto attr = formula_ ? p.fields.get("attributes") : base().field(i, "attrs");
    auto key = formula_ ? Value{} : base().field(i,"id");
    if (auto member = attr.get("ordinal")) task.member = member.number();
    if (auto slot = opts.get("host_slot")) state.slot = intern(slot);
    auto provided = formula_ ? Value{} : base().field(i,"provides");
    for (Id j = 0; j < provided.size(); ++j)
        task.outputs.push_back(named(f,i,provided.item(j)));
    if (auto descriptor = channel_output(i,key)) task.outputs.push_back(named(f,i,*descriptor));
    task.outputs.push_back(release(row));
    if (attr.get("group") && attr.get("serial")) {
        Pair group{intern(attr.get("group")), intern(attr.get("serial"))};
        bool submit = key.get("purpose").text() == "submit";
        if ((submit || flag(attr.get("runtime").get("joint"))) &&
                (joint_.contains(group) || flag(opts.get("joint")))) {
            for (Id peer : groups_.at(group)) state.group.push_back(id(f,peer));
            task.barrier = !submit;
        }
        if (submit) {
            state.cursor = group.first;
            // Only submission cursors are numeric. Collective identities can
            // have composite serials (node, wave, purpose, part, op, occurrence).
            state.serial = attr.get("serial").number();
            if (state.serial) {
                Pair previous{state.cursor,intern(names_.integer(state.serial-1))};
                if (!joint_.contains(previous))
                    for (Id prior : groups_[previous])
                        if (base().rank[prior] == task.rank) state.host.push_back(id(f,prior));
            }
        }
    }
    if (auto pause = opts.get("pause")) {
        task.pause = Pause{pause_+row,pause.get("at").number(),pause.get("save").number(),
                           pause.get("restore").number()};
    }
    if (auto lease = opts.get("lease_until")) task.lease_until = release(id(f,ordinal(lease)));
    auto host_timers = opts.get("host_timers");
    for (Id j = 0; j < host_timers.size(); ++j) state.host_timers.push_back(timer_signal(f,host_timers.item(j).item(1)));
    auto waits = opts.get("wait");
    for (Id j = 0; j < waits.size(); ++j) state.parents.push_back(id(f,ordinal(waits.item(j))));
    auto gate = bound.wait_device(i);
    for (Id j = 0; j < gate.size(); ++j) {
        auto s = gate.item(j);
        Id source = ordinal(s.get("instruction"));
        Id producer = id(f,source);
        state.gates.emplace_back(producer,named(f,source,s));
        state.parents.push_back(producer);
    }
    auto counts = opts.get("host_counts");
    for (Id j = 0; j < counts.size(); ++j) {
        Id producer = id(f,ordinal(counts.item(j)));
        Value value = lookup(profile(producer).publications,counts.key(j));
        state.gates.emplace_back(producer,value ? release(producer) : NO_ID);
    }
    if (auto it = fetches_.find(i); it != fetches_.end()) {
        auto spec = it->second;
        Id trigger = NO_ID;
        if (auto when = opts.get("trial")) trigger = timer_signal(f,when);
        else if (present(spec.get("trigger"))) trigger = started_+id(f,ordinal(spec.get("trigger")));
        auto& fetch = state.fetch.emplace(Fetch{trigger, {}, spec.get("mode").text() == "host",flag(opts.get("idle"))});
        auto signals = spec.get("demand");
        for (Id j = 0; j < signals.size(); ++j) {
            Id signal = find_signal(f,signals.item(j));
            fetch.demand.push_back(signal);
            if (!present(spec.get("trigger"))) state.parents.push_back(publication(signal));
        }
        auto demand = opts.get("demand");
        for (Id j = 0; j < demand.size(); ++j) fetch.demand.push_back(timer_signal(f,demand.item(j)));
    }
    state.bitmap = bool(opts.get("bitmap"));
    state.persistent = flag(attr.get("traits").get("invalidate"));
    auto collect = [&](Value keys, Ids& ids) {
        for (Id j = 0; j < keys.size(); ++j) ids.push_back(storage_id(f,keys.item(j)));
    };
    collect(opts.get("invalidate"),state.invalidate);
    collect(p.fields.get("unretain"),state.unretain);
    if (auto cache = opts.get("cache")) {
        Value part = cache.get("partition");
        Id partition = intern(names_.tuple({names_.integer(task.rank),part ? part : names_.integer(0)}));
        auto& spec = state.cache.emplace(Cache{partition,cache.get("capacity").number()});
        auto accesses = cache.get("accesses");
        for (Id j = 0; j < accesses.size(); ++j) {
            auto a = accesses.item(j);
            spec.accesses.push_back({a.item(0).text() == "write",storage_id(f,a.item(1)),
                                      intern(a.item(2)),intern(a.item(3))});
        }
    }
    if (auto it = acquisitions_.find(i); it != acquisitions_.end()) {
        for (Id j : it->second) {
            if (!f && initial_.contains(j)) continue;
            auto req = request(f,j,false);
            if (req.size) task.memory.push_back(std::move(req));
        }
    }
    message(row, task);
}

Value Input::bound(Builder& b, Id row, Value eid, Value attr) const {
    const auto& service = profile(row);
    auto value = service.fields.get("bound");
    if (!present(value)) return b.null();
    Id i = index(row);
    auto key = sequence.frame(frame_of(row));
    auto random = or_null(b, attr.get("random_key"));
    if (flag(attr.get("traits").get("rng_stream")))
        random = b.tuple({b.integer(sequence.index), b.integer(key.cycle), b.integer(key.attempt), random});
    if (service.options.get("draw")) random = value.get("random");
    auto samples = b.tuple({}), members = samples;
    auto mesh = doc.get("updates").item(key.attempt).get("mesh");
    auto wave = base().wave(i);
    if (present(mesh) && wave && !meta.empty_boundary) {
        auto coord = lookup(mesh.get("coordinates"),b.integer(base().rank[i]));
        Id member = coord.item(1).number()*mesh.get("dims").get("C").number()+coord.item(2).number();
        auto slots = mesh.get("slots");
        for (Id j = 0; j < slots.size(); ++j) {
            auto slot = slots.item(j);
            if (slot.get("wave").number() != *wave) continue;
            auto peers = slot.get("members");
            for (Id k = 0; k < peers.size(); ++k) if (peers.item(k).number() == member) {
                samples = slot.get("samples");
                members = peers;
                break;
            }
            if (members.size()) break;
        }
    }
    return replace(b,value,{{"instance",eid},
        {"reads",formula_ ? b.map() : base().field(i,"reads")},
        {"writes",formula_ ? b.map() : base().field(i,"writes")},
        {"random",random},{"route",or_null(b,attr.get("route_key"))},
        {"suppressed",attr.get("suppress") ? attr.get("suppress") : b.tuple({})},
        {"samples",samples},{"cp_members",members}});
}

Value Input::delivery(Builder& b, Id id, Id token) const {
    auto name = port(id);
    if (name.tag() == Tag::tuple && name.item(0).text() == "runtime") {
        auto original = instance(b,token-finished_,name.item(1));
        return b.tuple({b.text("finished"),original});
    }
    return signal(b,token);
}

RowInfo Input::read(Builder& b, Id row, RowPart part) const {
    auto& service = profile(row);
    auto fields = service.fields;
    Id i = index(row), f = frame_of(row);
    auto attr = formula_ ? fields.get("attributes") : base().field(i,"attrs");
    auto eid = execution(b,row);
    auto key = meta.empty_boundary ? b.integer(i) : eid.get("instruction");
    auto member = formula_ ? b.integer(i) : attr.get("ordinal");
    if (!member) member = eid;
    auto opts = service.options;
    auto slot = opts.get("host_slot");
    auto symbol = slot ? ids_.at(slot) : host_slot(i);
    records::Pairs ports;
    std::span<const Id> group;
    if (auto found = frontier.find(row); found != frontier.end()) {
        auto& state = found->second;
        group = state.group;
        if (part == RowPart::ports || part == RowPart::pending) {
            ports.reserve(state.ports.size());
            for (auto& p : state.ports) {
                auto signal = p.id == stream_ && state.tail != NO_ID
                    ? b.tuple({b.text("finished"),execution(b,state.tail)})
                    : delivery(b,p.id,p.signal);
                ports.emplace_back(port(p.id),signal);
            }
        }
    }
    Id receiver = NO_ID;
    auto transfer = b.null(), binding = b.null();
    if (part == RowPart::transfer) {
        Task task{row,base().rank[i]};
        message(row,task,&b,&transfer);
        if (task.channel) receiver = task.channel->receiver;
    }
    if (part == RowPart::binding || part == RowPart::pending)
        binding = bound(b,row,eid,attr);
    auto pub = service.publications;
    auto missing = fields.get("missing");
    return {f,base().rank[i],base().profile(i),symbol,
            plan.rows->stream(i),receiver,plan.rows->priority(i),
            key,member,eid,opts,attr,formula_ ? fields.get("phase") : base().field(i,"phase"),
            formula_ ? fields.get("stage") : base().field(i,"stage"),fields.get("kind"),
            formula_ ? fields.get("accesses") : base().field(i,"cost").get("accesses"),
            binding,b.map(std::move(ports)),or_null(b,fields.get("grid")),
            transfer,pub ? pub : b.map(),missing ? missing : b.tuple({}),
            group,service.slots};
}

UpdateInfo Input::frame(Builder& b, Id f, bool posts) const {
    auto key = sequence.frame(f);
    if (!posts) {
        auto update = meta.sequence.get("updates").item(key.attempt);
        auto terms = doc.get("terminals");
        std::vector<Value> signals;
        for (Id j = 0; j < terms.size(); ++j) {
            auto s = terms.item(j);
            signals.push_back(output(b,id(f,ordinal(s.get("instruction"))),s));
        }
        return {key,b.tuple(signals),
                update.get("controls") ? update.get("controls") : b.map(),
                update.get("lag") ? update.get("lag") : b.map(),
                update.get("overflow") ? update.get("overflow") : b.boolean(false)};
    }
    UpdateInfo result{key};
    result.mesh = doc.get("updates").item(key.attempt).get("mesh");
    if (meta.recording.detail) {
        auto received = plan.rows->root("receives");
        for (Id j = 0; j < received.size(); ++j) {
            auto table = received.item(j);
            for (Id k = 0; k < table.size(); ++k)
                result.posts.emplace_back(id(f,ordinal(table.item(k))),table.key(k));
        }
        if (formula_) {
            for (Id i = 0; i < n(); ++i) if (base().rank[i] != base().peer(i)) {
                Task task{id(f,i),base().rank[i]};
                Value msg;
                message(id(f,i),task,&b,&msg);
                result.posts.emplace_back(id(f,i),msg.get("key"));
            }
            std::ranges::sort(result.posts, [&](auto& a, auto& c) {
                Id left = base().peer(index(a.first)), right = base().peer(index(c.first));
                return left == right ? records::less(a.second,c.second) : left < right;
            });
        }
    }
    return result;
}

Value Input::error(Builder&, Id i, Id) const {
    return doc.get("errors").item(i);
}

}  // namespace costmodel::sim
