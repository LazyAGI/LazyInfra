#include <future>
#include <numeric>
#include "records/record_values.hpp"
#include "records/result.hpp"

namespace costmodel::records {
namespace {

using Digest = canonical::Sha256;
using Ids = std::vector<Id>;

struct Meter {
    static constexpr Id list = sizeof("[\"list\",[]]")-1;
    Length trace, index{Length::envelope+sizeof("[\"map\",[]]")-1}, checkpoints{Length::envelope+list};

    void event(Id now, Id ordinal, Kind kind, Value key, Value detail, Id uses, Id keys) {
        trace.size = add(trace.size,Length::envelope);
        change(trace,now,ordinal,kind,key,detail);
        if (!key) return;
        if (uses==1) {
            index.size = add(index.size,list+3+(keys>1));
            canonical::write(index,key);
        } else index.update(",");
        decimal(index,ordinal);
    }
};

struct Ranked {
    Id duration;
    Value execution;
};

void rank(std::vector<Ranked>& best, Id limit, Id duration, Value key) {
    if (best.size()==limit && best.back().duration >= duration) return;
    auto at = std::upper_bound(best.begin(),best.end(),duration,
                               [](Id n, const Ranked& v) { return n>v.duration; });
    best.insert(at,{duration,key});
    if (best.size()>limit) best.pop_back();
}

struct Statistics {
    std::array<Id,std::size(names)> counts{};
    std::map<std::array<Id,3>,Id> starts;
    std::map<Id,bool> outcomes;
    std::map<Id,std::pair<Id,Id>> peaks;
    std::vector<Value> blocked;
    std::vector<Ranked> waits,services;

    void observe(Builder& b, Id ordinal, Id now, Kind kind, Value key, Value detail) {
        ++counts[Id(kind)];
        if (kind==Kind::update) {
            auto n = detail.get("number");
            if (n) outcomes[n.number()] = flag(detail.get("overflow"));
        } else if (kind==Kind::start) {
            auto location = std::array{key.get("cycle").number(), key.get("attempt").number(),
                                       key.get("instruction").get("rank").number()};
            starts.try_emplace(location,now);
            auto time = detail.get("qualified").number();
            require(time<=now, "D08 start time");
            rank(waits,3,now-time,key);
        } else if (kind==Kind::finish) {
            auto time = detail.get("start_ns").number();
            require(time<=now, "D08 finish time");
            rank(services,64,now-time,key);
        } else if (kind==Kind::blocked && blocked.size()<4) {
            blocked.push_back(key);
            auto holders = detail.get("holders");
            for (Id i=0; i<holders.size() && blocked.size()<4; ++i)
                blocked.push_back(b.copy(holders.item(i)));
        } else if (kind==Kind::memory) {
            auto snapshot = detail.get("snapshot");
            auto device = b.copy(snapshot.get("device")), domain = b.copy(snapshot.get("domain"));
            auto observe = [&](Value location, Value amount) {
                auto n = amount.number();
                auto [it,inserted] = peaks.try_emplace(location.id,n,ordinal);
                if (!inserted && it->second.first < n) it->second = {n,ordinal};
            };
            observe(b.tuple({device,domain}),snapshot.get("total"));
            observe(b.tuple({device,domain,b.text("pinned")}),snapshot.get("pinned"));
            auto pools = snapshot.get("pools");
            for (Id i=0; i<pools.size(); ++i)
                observe(b.tuple({device,domain,b.text("pool"),pools.key(i)}),
                        pools.item(i).get("reserved"));
        }
    }

    Value seal(Builder& b, Value meta) const {
        Pairs kinds, first, flags, maximum;
        for (Id i=0; i<counts.size(); ++i)
            if (counts[i]) kinds.emplace_back(b.text(names[i]),b.integer(counts[i]));
        for (auto [key,time] : starts) {
            auto location = b.tuple({b.integer(key[0]),b.integer(key[1]),b.integer(key[2])});
            first.emplace_back(location,b.integer(time));
        }
        for (auto [n,skip] : outcomes)
            flags.emplace_back(b.integer(n),b.text(skip ? "skip" : "publish"));
        for (auto [loc,peak] : peaks)
            maximum.emplace_back(b.at(loc),b.tuple({b.integer(peak.first),b.integer(peak.second)}));
        auto focus = blocked;
        auto locations = meta.get("peaks");
        for (Id i=0; i<locations.size(); ++i) {
            auto active = locations.item(i).get("snapshot").get("active");
            for (Id j=0; j<std::min<Id>(2,active.size()); ++j) focus.push_back(active.item(j));
        }
        for (auto item : waits) focus.push_back(item.execution);
        for (auto item : services) focus.push_back(item.execution);
        return b.fields({{"counts",b.map(std::move(kinds))}, {"first",b.map(std::move(first))},
                         {"outcomes",b.map(std::move(flags))}, {"peaks",b.map(std::move(maximum))},
                         {"focus",b.tuple(focus)}});
    }
};

constexpr string_view list_start = "[\"D01.v1\",[\"list\",[";
constexpr string_view list_end = "]]]";

std::vector<Value> signal_hashes(Builder& b, Value signals) {
    std::vector<Value> pages;
    Digest data;
    for (Id i=0; i<signals.size(); ++i) {
        if (i%page_size) data.update(",");
        else data.update(list_start);
        data.update("[\"list\",[");
        canonical::write(data,signals.key(i),shared_types);
        data.update(",");
        canonical::write(data,signals.item(i),shared_types);
        data.update("]]");
        if ((i+1)%page_size == 0 || i+1==signals.size()) {
            data.update(list_end);
            pages.push_back(b.text(data.hex()));
            data = Digest{};
        }
    }
    return pages;
}

// A draft owns all references until its canonical digest is complete. The
// worker sees only immutable event data and page-local cache entries. It
// cannot observe the simulator frontier or mutate the caller's host budget.
struct DraftPage {
    struct Entry {
        Value key, payload;
        canonical::References refs;
    };

    Builder builder;
    Id instances=0;
    std::vector<Fact> rows;
    std::vector<Entry> entries;
    std::array<Ids,std::size(names)> details;
    std::map<std::pair<Id, Id>,canonical::ReferenceCache> references;
    bool allow_references=true;

    explicit DraftPage(Budget& budget) : builder(budget,true) {
        rows.reserve(page_size);
        entries.reserve(page_size);
    }

    canonical::References cache(Budget& budget, Kind kind, Value execution, Value payload) {
        canonical::References refs(shared_types);
        if (kind==Kind::memory) {
            auto snapshot=payload.get("snapshot");
            auto location=std::pair{snapshot.get("device").id,snapshot.get("domain").id};
            auto it=references.find(location);
            auto size=add(snapshot.get("blocks").size(),snapshot.get("segments").size());
            if (it==references.end() && size>=16 && allow_references) {
                try {
                    it=references.try_emplace(location,budget,payload.store,8*std::min<Id>(1024,size),shared_types).first;
                } catch (const columns::MemoryLimit&) {
                    allow_references=false;  // Retry at the next page boundary.
                }
            }
            if (it!=references.end()) {
                refs=canonical::References(it->second);
            }
        }
        if (execution) {
            // One page may refer to the same execution on dozens of signals.
            // Use the draft-local identity while encoding the original D01 bytes.
            constexpr std::pair<Id,Id> events{columns::NO_ID,columns::NO_ID};
            auto it=references.find(events);
            if (it==references.end() && allow_references) {
                try {
                    it=references.try_emplace(events,budget,payload.store,1024,shared_types).first;
                } catch (const columns::MemoryLimit&) {
                    allow_references=false;
                }
            }
            if (it!=references.end()) refs=canonical::References(it->second);
        }
        return refs;
    }

    std::string digest() const {
        Digest hash;
        canonical::Text scratch;
        hash.update(list_start);
        for (size_t i=0; i<rows.size(); ++i) {
            auto& event=rows[i];
            auto& entry=entries[i];
            if (i) hash.update(",");
            scratch.data.clear();
            auto* cache=entry.refs.cache;
            if (cache && event.detail.kind==Kind::memory)
                cache->observe(entry.payload.get("snapshot"));
            change(scratch,event.time_ns,event.ordinal,event.detail.kind,entry.key,entry.payload,entry.refs);
            hash.update(scratch.data);
        }
        hash.update(list_end);
        return hash.hex();
    }
};

}  // namespace

struct Writer::State {
    Budget& budget;
    sim::Recording mode;
    std::shared_ptr<Store> store;
    Builder root;
    std::unique_ptr<DraftPage> tail, pending;
    std::future<std::string> fingerprint;
    Id count=0, last=0;
    Ids keys;
    std::unordered_map<Id,Id> ids;
    std::vector<Ids> index;
    Pairs signals;
    std::unordered_map<Id,Value> activity;
    std::vector<Value> boundaries, change_hashes;
    std::string block_hashes;
    Digest journal;
    JournalCounts counters{};
    Statistics stats;
    std::optional<Meter> meter;

    State(Budget& b, sim::Recording recording)
        : budget(b), mode(recording),
          store(std::make_shared<Store>(b,recording.destination==sim::Destination::mapped)),
          root(b,true) {
        if (mode.journal==sim::JournalMode::extended) journal.update("R43.journal.v2");
    }

    Builder& draft() {
        if (!tail) tail=std::make_unique<DraftPage>(budget);
        return tail->builder;
    }

    void signal(Value key, Id time) {
        columns::make_room(signals,budget,"D08.signals");
        signals.emplace_back(root.copy(key),root.integer(time));
    }

    void publish() {
        if (!pending) return;
        auto hash=fingerprint.valid() ? fingerprint.get() : pending->digest();
        change_hashes.push_back(root.text(hash));
        auto& rows=pending->rows;
        FactPage page(budget,rows.front().ordinal,pending->instances,rows);
        Layout fields;
        pending->references.clear();
        auto values = pending->builder.seal();
        dictionary(fields,*values);
        Id col = Column::time_ns;
        page.layout([&](string_view, const Dense& column) { fields[col++] = column.view(); });
        Ids bases{0}, payloads;
        for (auto& group : pending->details) {
            payloads.insert(payloads.end(),group.begin(),group.end());
            bases.push_back(payloads.size());
            group.clear();
        }
        Dense offsets(budget,Input(bases)), refs(budget,Input(payloads));
        fields[Column::base] = offsets.view();
        fields[Column::payload] = refs.view();
        auto number = store->pages()+1;
        auto bytes = pack(budget,number,rows.size(),fields);
        block_hashes.append(bytes.data()+bytes.size()-32,32);
        store->append(number,std::move(bytes));
        pending.reset();
    }

    void flush() {
        publish();
        if (!tail || tail->rows.empty()) return;
        pending=std::move(tail);
        pending->instances=keys.size();
        // At most one additional draft in flight. Retain synchronous
        // publication for metered, in-memory and small-budget replays.
        if (!meter && mode.destination==sim::Destination::mapped && mode.detail &&
            budget.limit >= (Id{1}<<30) && pending->rows.size()==page_size) {
            fingerprint=std::async(std::launch::async | std::launch::deferred,
                                   &DraftPage::digest, pending.get());
        } else publish();
    }

    void append(Id now, Kind kind, Value execution, Value detail) {
        require(Id(kind)<std::size(names) && detail.tag()==Tag::map, "D08 change type");
        if (execution.tag()==Tag::null) execution = {};
        require(global(kind)!=bool(execution), "D08 execution scope");
        if (execution && !mode.detail) return;
        require(now>=last, "D08 time order");
        last = now;
        std::optional<Id> index_id;
        Value key;
        if (execution) {
            key = root.copy(execution);
            auto [it,inserted] = ids.try_emplace(key.id,keys.size());
            if (inserted) {
                columns::make_room(index,budget,"D08.index");
                columns::make_room(keys,budget,"D08.keys");
                index.emplace_back();
                keys.push_back(key.id);
            }
            index_id = it->second;
            auto& group = index[*index_id];
            if (group.size()>=4096) columns::make_room(group,budget,"D08.positions");
            group.push_back(count);
        }
        if (kind==Kind::publish) signal(detail.get("signal"),now);
        if (meter) meter->event(now,count,kind,key,detail,index_id ? index[*index_id].size() : 0,keys.size());
        stats.observe(root,count,now,kind,key,detail);
        auto payload = draft().copy(detail);
        auto& table = tail->details[Id(kind)];
        tail->rows.push_back({now,count,index_id,{kind,table.size()}});
        table.push_back(payload.id);
        auto local=execution ? draft().copy(execution) : Value{};
        tail->entries.push_back({local,payload,tail->cache(budget,kind,local,payload)});
        count = add(count,1);
        if (tail->rows.size()==page_size) flush();
    }

    Handle finish(Value meta) {
        Pairs info;
        for (auto name : {"plan","sequence","source","peaks","stats","time_ns","failure"})
            info.emplace_back(root.text(name),root.copy(meta.get(name)));
        flush();
        publish();
        decltype(ids){}.swap(ids);
        auto published = root.map(std::move(signals));
        info.emplace_back(root.text("signals"),published);
        info.emplace_back(root.text("boundaries"),root.tuple(boundaries));
        auto record = root.map(std::move(info));
        std::vector<Value> tags;
        if (!activity.empty()) {
            tags.reserve(keys.size());
            for (auto id : keys) {
                auto it = activity.find(id);
                tags.push_back(it==activity.end() ? root.null() : it->second);
            }
        }
        decltype(activity){}.swap(activity);
        auto facts = root.fields({
            {"activity",root.tuple(tags)},
            {"observations",stats.seal(root,record)}, {"detail",root.boolean(mode.detail)},
            {"journal",root.integer(Id(mode.journal))}, {"change_hashes",root.tuple(change_hashes)},
            {"signal_hashes",root.tuple(signal_hashes(root,published))}});
        Ids roots{record.id,facts.id};
        Ids order(keys.size()), starts{0};
        std::iota(order.begin(),order.end(),0);
        std::ranges::sort(order,[&](Id i, Id j) {
            int c = compare(root.at(keys[i]),root.at(keys[j]));
            return c ? c<0 : i<j;
        });
        for (auto& group : index) starts.push_back(add(starts.back(),group.size()));
        Dense positions(budget,starts.back(),count);
        Id n=0;
        for (auto& group : index)
            for (auto ordinal : group) positions.set(n++,ordinal);
        decltype(index){}.swap(index);
        Layout columns;
        auto values = root.seal();
        dictionary(columns,*values);
        Dense instance_column(budget,Input(keys)), order_column(budget,Input(order)),
              begin_column(budget,Input(starts));
        columns[Column::roots] = Input(roots);
        columns[Column::instances] = instance_column.view();
        columns[Column::order] = order_column.view();
        columns[Column::begin] = begin_column.view();
        columns[Column::positions] = positions.view();
        columns[Column::hashes] = Input(std::as_bytes(std::span(block_hashes)),1);
        store->append(0,pack(budget,0,count,columns));
        return std::make_shared<Result>(store);
    }
};

Writer::Writer(Budget& budget, sim::Recording mode) : state_(std::make_unique<State>(budget,mode)) {}
Writer::~Writer() = default;
Builder& Writer::draft() { return state_->draft(); }
Id Writer::size() const { return state_->count; }

void Writer::measure() {
    require(!size() && state_->boundaries.empty(), "late D08 quota meter");
    state_->meter.emplace();
}

std::array<Id,3> Writer::measured() const {
    const auto& meter = state_->meter.value();
    return {meter.trace.size,meter.index.size,meter.checkpoints.size};
}

void Writer::event(Id now, Kind kind, Value execution, Value detail) {
    state_->append(now,kind,execution,detail);
}

void Writer::activity(Value execution, Value body_tags) {
    if (!state_->mode.detail) return;
    require(body_tags.tag()==Tag::tuple, "D08 activity tags");
    for (Id i=0; i<body_tags.size(); ++i)
        require(body_tags.item(i).tag()==Tag::text, "D08 activity label");
    auto& b = state_->root;
    auto tags = b.copy(body_tags);
    auto [it,inserted] = state_->activity.try_emplace(b.copy(execution).id,tags);
    require(inserted || it->second==tags, "D08 activity mismatch");
}

void Writer::signal(Value key, Id time) { state_->signal(key,time); }

void Writer::boundary(Value data) {
    if (auto& meter=state_->meter) {
        if (!state_->boundaries.empty()) meter->checkpoints.update(",");
        canonical::write(meter->checkpoints,data);
    }
    columns::make_room(state_->boundaries,state_->budget,"D08.boundaries");
    state_->boundaries.push_back(state_->root.copy(data));
}

void Writer::journal(Id now, Id row, Kind kind) {
    if (state_->mode.journal==sim::JournalMode::none) return;
    require(state_->mode.journal==sim::JournalMode::legacy && row<=UINT32_MAX &&
            Id(kind)<state_->counters.size(), "D08 legacy journal range");
    char data[13];
    uint32_t id = row;
    std::memcpy(data,&now,8);
    std::memcpy(data+8,&id,4);
    data[12] = char(kind);
    state_->journal.update({data,sizeof(data)});
    ++state_->counters[Id(kind)];
}

void Writer::journal(Id now, const sim::Signal& signal, Kind kind) {
    if (state_->mode.journal!=sim::JournalMode::extended)
        return journal(now,signal.instance.row,kind);
    require(Id(kind)<std::size(names), "D08 journal kind");
    const auto& key = signal.instance;
    Id words[]{key.sequence,key.frame.cycle,key.frame.attempt,key.row,signal.output.value_or(0),now};
    state_->journal.update({reinterpret_cast<const char*>(words),sizeof(words)});
    char flags[]{char(kind),char(signal.output.has_value())};
    state_->journal.update({flags,2});
    if (Id(kind)<state_->counters.size()) ++state_->counters[Id(kind)];
}

std::string Writer::journal_digest() const { return state_->journal.hex(); }
JournalCounts Writer::counts() const { return state_->counters; }
Handle Writer::finish(Value meta) {
    auto result = state_->finish(meta);
    state_.reset();
    return result;
}

}  // namespace costmodel::records
