#include "records/projection.hpp"
#include "simulation/sequence.hpp"
#include "records/projection_values.hpp"

namespace costmodel::sim {
namespace {

using namespace projection;
using records::Kind;

struct Active {
    Id tail, thread, order;
    Ids group, woken;
    bool bound = false, started = false;
    Value cached_binding;
    Text phase{};
    std::optional<Pair> wave;
    std::vector<Line> reads, ordered;
    bool cache = false;
};

struct Frozen {
    std::optional<Builder> data;
    Value value;
    void set(Budget& budget, Value v) { value = data.emplace(budget).copy(v); }
};

struct Peak {
    Id total = 0, live = 0, pinned = 0, generation = 0;
    Frozen snapshot;
};

Id width(Value value) {
    records::Length count{records::Length::envelope};
    canonical::write(count,value);
    return count.size;
}

Value waiting(Encode& out, const Active& active, Value ports) {
    if (active.woken.empty()) return ports;
    auto values = entries(ports);
    for (auto index : active.woken) {
        auto i = records::find(ports,out.in.port(index));
        if (i!=NO_ID) values[i].first = {};
    }
    std::erase_if(values,[](const auto& pair){ return !pair.first; });
    return out.b.map(std::move(values));
}

Value signal_owner(Value signal) {
    if (signal.tag()==Tag::record && short_name(signal)=="SignalId") return signal.get("execution");
    if (signal.tag()==Tag::tuple && signal.size()>=2 && signal.item(0).text()=="finished")
        return signal.item(1);
    return signal;
}

Value causes(Builder& b, Value key, Value holders) {
    List keys{key};
    for (Id i=0; i<holders.size(); ++i) keys.push_back(holders.item(i));
    return b.tuple(keys);
}

}  // namespace

struct Projection::State {
    Budget& budget;
    records::Writer& writer;
    const ProjectionInput& input;
    const Metadata& meta = input.meta;
    Value limits = meta.sequence.get("limits");
    Value cap = limits.get("host_bytes");
    bool account = present(cap);
    SignalMemory arena{budget,"projection.active"};
    std::pmr::unsynchronized_pool_resource pool{&arena};
    std::pmr::map<Id,Active> active{&pool};
    std::pmr::map<Id,Frozen> blocked{&pool}, holds{&pool};
    std::set<Id> leased;
    std::pmr::map<Id,Value> profiles{&pool};
    std::map<Pair,Peak> peaks;
    std::pmr::map<Pair,MemoryRows> memory_rows{&pool};
    Id cached_rows = 0;
    Slots busy;
    Id registrations = 0, updates = 0, peak_host = 0;
    std::array<Id,5> accounted{};
    bool window = false, before_initial = false;
    std::optional<Builder> point;
    Builder final{budget};
    Value failure, edges;

    State(Budget& budget, records::Writer& writer, const ProjectionInput& input)
        : budget(budget), writer(writer), input(input) {
        if (account) writer.measure();
    }

    Encode draft() { return {writer.draft(),input}; }
    void record(Id now, Kind kind, Value key, Fields fields={}) {
        if (key && !meta.recording.detail) return;
        writer.event(now,kind,key,writer.draft().fields(std::move(fields)));
        if (cached_rows && writer.size()%records::FactPage::capacity==0) {
            memory_rows.clear();
            cached_rows=0;
        }
    }
    const Ids& group(Id row) const {
        static const Ids none;
        auto it = active.find(row);
        return it==active.end() ? none : it->second.group;
    }
    Value remember_block(Id row, Value decision, const Admission& wait) {
        auto& b = writer.draft();
        List keys;
        auto holders = decision.get("holders");
        for (Id i=0; i<holders.size(); ++i) {
            auto key = holders.item(i);
            keys.push_back(key.tag()==Tag::tuple ? key.item(1) : key);
        }
        auto value = b.tuple(keys);
        // Read the holder's accesses at the time of the block. An owner
        // can retire or change generations before a later cancellation.
        List accesses;
        if (wait.reservation && wait.reservation->actual) {
            auto& blocks = wait.reservation->actual->blocks;
            auto out = draft();
            for (auto& id : wait.reservation->holders) {
                auto block = std::ranges::lower_bound(blocks,id,{},&Block::allocation);
                require(block!=blocks.end() && block->allocation==id,"missing allocation holder");
                accesses.push_back(out.tuple(block->accesses,[&](Id token) {
                    return signal_owner(input.signal(b,token));
                }));
            }
        }
        blocked[row].set(budget,b.tuple({decision.get("reason"),value,b.tuple(accesses)}));
        return value;
    }
    void block(Id now, Id row, const Admission& a, const Ids* owners) {
        auto out = draft();
        auto decision = out.admission(row,group(row),a,leased,owners,!owners);
        auto value = remember_block(row,decision,a);
        record(now,Kind::blocked,out.eid(row),{{"admission",decision},{"holders",value}});
    }
    void complete(Id now, Id row, Id start) {
        active.erase(row);
        blocked.erase(row);
        holds.erase(row);
        if (!meta.recording.detail) return;
        // A scalar or state publication can itself close a page.
        auto info = input.read(writer.draft(),row,RowPart::core);
        auto count = info.publications.size();
        for (Id i=0; i<count; ++i) {
            record(now,Kind::scalar,info.instance,{{"symbol",info.publications.key(i)},
                                                   {"value",info.publications.item(i)}});
            if (writer.size()%records::FactPage::capacity==0)
                info = input.read(writer.draft(),row,RowPart::core);
        }
        auto attrs = info.attributes;
        if (records::flag(attrs.get("traits").get("state_commit"))) {
            auto& b = writer.draft();
            auto spec = attrs.get("semantic"), versions = spec.get("versions");
            Integer base = info.frame * Integer(std::string(spec.get("period").text()));
            List keys;
            for (Id i=0; i<versions.size(); ++i)
                keys.push_back(b.integer(base+Integer(std::string(versions.item(i).text()))));
            record(now,Kind::state_commit,info.instance,{{"name",attrs.get("state")},{"versions",b.tuple(keys)}});
        }
        auto out = draft();
        record(now,Kind::finish,out.eid(row),{{"start_ns",out.b.integer(start)}});
    }
    void service(Id now, Id row, Id index) {
        if (!meta.recording.detail) return;
        auto profiles = input.services(index);
        auto& item = active.at(row);
        for (Id i=0; i<profiles.size();) {
            auto out = draft();
            auto& b = out.b;
            auto info = input.read(b,row,RowPart::core);
            auto data = entries(info.options.get("lookup"));
            data.emplace_back(b.text("isolated"),b.boolean(meta.isolated));
            if (item.cache) {
                data.emplace_back(b.text("lines"),out.lines(item.reads));
                data.emplace_back(b.text("ordered"),out.lines(item.ordered));
                data.emplace_back(b.text("bins"),info.options.get("cache").get("bins"));
            }
            if (item.wave) {
                bool grid = present(info.grid.get("grid_peak"));
                data.emplace_back(b.text("wave"),grid ? b.text("grid") : b.integer(item.wave->first));
                data.emplace_back(b.text("residency"),b.integer(item.wave->second));
            }
            auto state = b.map(std::move(data));
            do {
                record(now,Kind::service,info.instance,{{"profile",profiles.item(i++)},{"state",state}});
            } while (i<profiles.size() && writer.size()%records::FactPage::capacity);
        }
    }
    void memory(Id now, const MemorySnapshot& v, const Ids& owners, bool initial_only=false) {
        auto loc = Pair{v.device,v.domain};
        auto& peak = peaks[loc];
        bool first = !peak.snapshot.value;
        bool summary = meta.summary && !first;
        bool ideal = summary && meta.ideal.contains(loc);
        bool newer = summary && v.generation>peak.generation;
        peak.generation = v.generation;
        peak.live = std::max(peak.live,add(v.in_use,v.outside));
        peak.pinned = std::max(peak.pinned,v.pinned);
        if (ideal && v.total<=peak.total) return;
        auto out = draft();
        List keys;
        if (newer && !owners.empty()) keys.push_back(out.owner(owners.back()));
        else for (Id id : owners) keys.push_back(out.owner(id));
        std::ranges::sort(keys,records::less);
        auto view = ideal ? Encode::MemoryView::peak : Encode::MemoryView::full;
        MemoryRows* cache=nullptr;
        auto count=add(v.blocks.size(),v.segments.size());
        if (!ideal && !initial_only && count>=16) {
            auto found=memory_rows.find(loc);
            if (found!=memory_rows.end()) cache=&found->second;
            else if (cached_rows+std::min<Id>(count,4096)<=4096) {
                try {
                    cache=&memory_rows.try_emplace(loc,budget,v).first->second;
                    cached_rows+=std::min<Id>(count,4096);
                } catch (const columns::MemoryLimit&) {
                    cached_rows=4096;  // Retry admitting new tables on the next page.
                }
            }
        }
        auto value = out.memory(v,out.b.tuple(keys),view,cache);
        if (first || v.total>peak.total) {
            peak.total = v.total;
            peak.snapshot.set(budget,value);
        }
        if (!ideal && !initial_only) record(now,Kind::memory,{},{{"snapshot",value}});
    }

    Value graph(const Waits&, const Pairs* tails=nullptr);
    Value stats(Id now, const Totals&);
};

Projection::Projection(Budget& budget, records::Writer& writer, const ProjectionInput& input)
    : state_(std::make_unique<State>(budget,writer,input)) {}
Projection::~Projection() = default;

void Projection::emit(Id now, Text kind, Id row) {
    auto& s = *state_;
    auto out = s.draft();
    auto& b = out.b;
    if (kind=="update") {
        auto f = s.input.frame(b,row);
        s.record(now,Kind::update,{},{{"number",b.integer(row)},{"origin",b.integer(now)},
                 {"terminals",f.terminals},{"overflow",f.overflow}});
    } else if (kind=="post") {
        Builder scratch(s.budget);
        auto f = s.input.frame(scratch,row,true);
        if (present(f.mesh)) s.record(now,Kind::grouping,{},{{"number",scratch.integer(row)},
            {"slots",f.mesh.get("slots")},{"migrations",f.mesh.get("migrations")}});
        for (auto [id,key] : f.posts)
            s.record(now,Kind::post,s.draft().eid(id),{{"message",key}});
    } else if (kind=="timer") {
        s.record(now,Kind::timer,{},{{"signal",s.input.signal(b,row)}});
    } else if (kind=="submitted") {
        Id thread = s.active.at(row).thread;
        s.busy.erase(thread);
        s.record(now,Kind::submitted,out.eid(row),{{"thread",out.sym(thread)}});
    } else if (kind=="bind") {
        auto info = s.input.read(b,row,RowPart::binding);
        auto& active = s.active.at(row);
        if (s.account && s.meta.summary && info.profile!=NO_ID && !active.cached_binding) {
            // Reuse preserves the ExecutionId of the row that produced the binding.
            s.profiles[info.profile] = s.final.copy(info.bound);
        }
        active.bound = true;
        s.record(now,Kind::bind,info.instance,{{"instruction",info.bound}});
    } else if (kind=="release_lease") {
        s.leased.erase(row);
        auto key = row+2*s.meta.size;
        s.holds.erase(key);
        s.record(now,Kind::release_lease,out.eid(row),{{"owner",out.owner(key)}});
    } else if (kind=="transfer" || kind=="receive") {
        auto info = s.input.read(b,row,RowPart::transfer);
        Fields detail{{"message",info.transfer}};
        if (kind=="transfer") detail.emplace_back("receive",out.eid(info.receiver));
        s.record(now,records::kind_of(kind),info.instance,std::move(detail));
    } else {
        require(kind=="ready" || kind=="saved" || kind=="restore" || kind=="resumed","projection event");
        s.record(now,records::kind_of(kind),out.eid(row));
    }
}

void Projection::emit(Id now, Text kind, Id row, Id value) {
    auto& s = *state_;
    auto out = s.draft();
    if (kind=="ready") s.record(now,Kind::ready,out.eid(row),{{"mode",out.b.text(value ? "trial" : "demand")}});
    else if (kind=="service") s.service(now,row,value);
    else if (kind=="finish") s.complete(now,row,value);
    else {
        require(kind=="publish","projection event");
        if (s.meta.recording.detail)
            s.record(now,Kind::publish,out.eid(row),{{"signal",s.input.signal(out.b,value)}});
    }
}

void Projection::emit(Id now, Text kind, Id row, Id first, Id second) {
    auto& s = *state_;
    auto out = s.draft();
    auto& b = out.b;
    if (kind=="register") {
        auto info = s.input.read(b,row,RowPart::ports);
        auto& item = s.active.try_emplace(row,Active{second,info.thread,s.registrations++,std::move(info.group)}).first->second;
        if (auto it = s.profiles.find(info.profile); it != s.profiles.end()) {
            item.bound = true;
            item.cached_binding = it->second;
        }
        s.blocked.erase(row);
        s.record(now,Kind::registration,info.instance,{
            {"ports",out.ports(info,second)},{"stream",b.integer(info.stream)},{"priority",b.signed_integer(info.priority)},
            {"thread",out.sym(info.thread)},{"position",b.integer(first)},{"phase",info.phase},
            {"stage",info.stage},{"kind_name",info.kind},{"original",out.nullable(info.attributes.get("local"))},
            {"physical",info.physical}});
    } else if (kind=="submit") {
        Id thread = s.active.at(row).thread;
        if (s.account) {
            s.busy[thread] = row;
            auto host = row+s.meta.size;
            s.holds[host].set(s.budget,out.held({host,first,NO_ID,false,false,nullptr}));
        }
        s.record(now,Kind::submit,out.eid(row),{{"thread",out.sym(thread)},{"qualified",b.integer(first)},
                                                {"cost",b.integer(second)}});
    } else {
        require(kind=="wake" || kind=="immediate","projection event");
        auto& item = s.active.at(row);
        item.woken.push_back(first);
        auto port = s.input.port(first);
        if (kind=="immediate") {
            auto original = s.input.delivery(b,first,second);
            s.record(now,Kind::wake,out.eid(row),{{"port",port},{"signal",original},{"immediate",b.boolean(true)}});
        } else s.record(now,Kind::wake,out.eid(row),{{"port",port},{"signal",s.input.signal(b,second)}});
    }
}

void Projection::emit(Id now, Text, Id, const Ids& segments) {
    state_->record(now,Kind::trim,{},{{"segments",state_->draft().ids(segments)}});
}
void Projection::emit(Id now, Text, Id row, const Exact& left) {
    auto out = state_->draft();
    state_->record(now,Kind::pause,out.eid(row),{{"remaining",out.b.ratio(left.rational())}});
}
void Projection::emit(Id now, Text, Id, const Notice& notice) {
    if (!state_->meta.summary) state_->record(now,Kind::stale,{},{{"notice",state_->draft().due(notice)}});
}
void Projection::emit(Id now, Text, Id row, const Notice& notice, const Exact& speed) {
    auto out = state_->draft();
    auto rate = speed.rational();
    state_->record(now,Kind::estimate,out.eid(row),{{"due",out.due(notice)},
        {"speed",out.b.ratio(rate,state_->meta.local && rate==1)}});
}
void Projection::emit(Id now, Text, Id row, Id part, const Exact& duration, const Demands& demands) {
    auto& s = *state_;
    auto out = s.draft();
    s.active.at(row).phase = parts.at(part);
    s.record(now,Kind::phase,out.eid(row),{{"name",out.b.text(parts.at(part))},
        {"duration",out.b.ratio(duration.rational())},{"demands",out.demands(demands,s.meta.local)}});
}
void Projection::emit(Id now, Text, Id row, Id part, Id start, Id end, const Exact& speed,
                      const Exact& amount, const Exact& remaining, const Demands& demands) {
    if (!state_->meta.recording.detail) return;
    auto out = state_->draft();
    auto& b = out.b;
    auto rate = speed.rational(), work = amount.rational(), left = remaining.rational();
    bool unit = state_->meta.local && rate==1;
    Map rates, consumed, rest;
    for (auto& d : demands) {
        auto value = d.amount.rational();
        auto key = out.sym(d.resource);
        bool integral = state_->meta.local && denominator(value)==1;
        rates.emplace_back(key,b.ratio(rate*value,integral && unit));
        consumed.emplace_back(key,b.ratio(work*value));
        rest.emplace_back(key,b.ratio(left*value,integral && !left));
    }
    auto eid = out.eid(row);
    auto interval = b.record("costmodel.event_kernel.IntervalProgress",{
        {"key",eid},{"start_ns",b.integer(start)},{"end_ns",b.integer(end)},
        {"speed",b.ratio(rate,unit)},{"rates",b.map(std::move(rates))},
        {"consumed",b.map(std::move(consumed))},{"remaining_ns",b.ratio(left,!left)},
        {"remaining_work",b.map(std::move(rest))}});
    state_->record(now,Kind::interval,eid,{{"part",interval},{"phase",b.text(parts.at(part))}});
}

void Projection::emit(Id now, Text, Id, const MemorySnapshot& snapshot, const Ids& owners) {
    state_->memory(now,snapshot,owners);
}
void Projection::emit(Id now, Text, Id, const Block& block) {
    auto out = state_->draft();
    if (!state_->meta.recording.detail) return;
    auto key = out.eid(out.in.acquire(block.storage));
    state_->record(now,Kind::allocate,key,{{"allocation",out.allocation(block.allocation)},
        {"storage",out.in.storage(out.b,block.storage).item(1)},{"size",out.b.integer(block.size)},
        {"accesses",out.accesses(block.accesses)}});
}
void Projection::emit(Id now, Text, Id row, const Allocation& id) {
    auto out = state_->draft();
    state_->record(now,Kind::unretain,out.eid(row),{{"allocation",out.allocation(id)}});
}
void Projection::emit(Id, Text, Id row, const Launch& job, const std::vector<Line>& ordered) {
    auto& s = *state_;
    if (!s.meta.recording.detail) return;
    auto& item = s.active.at(row);
    auto& accesses = job.cache.value().accesses;
    require(accesses.size()==job.lines.size(),"physical cache accesses");
    s.budget.check("projection.cache",columns::product(add(job.lines.size(),ordered.size()),sizeof(Line)));
    item.cache = true;
    item.reads.clear();
    item.ordered = ordered;
    for (Id i=0; i<accesses.size(); ++i)
        if (!accesses[i].write) item.reads.push_back(job.lines[i]);
}
void Projection::emit(Id now, Text, Id row, const Placement& v) {
    auto& s = *state_;
    if (!s.meta.recording.detail) return;
    auto out = s.draft();
    auto& b = out.b;
    auto info = s.input.read(b,row,RowPart::core);
    s.active.at(row).wave = {v.issued,v.positions.size()};
    std::set<Id> placed(v.positions.begin(),v.positions.end());
    s.record(now,Kind::residency,info.instance,{
        {"device",out.sym(v.device)},{"first",b.integer(v.first)},{"ctas",b.integer(v.positions.size())},
        {"sms",b.integer(placed.size())},{"placement",out.ids(v.positions)},
        {"usage",info.grid.get("residency").get("usage")}});
}
void Projection::emit(Id now, Text kind, Id row, const Admission& a) {
    auto& s = *state_;
    if (kind=="host_block") return s.block(now,row,a,nullptr);
    auto out = s.draft();
    if (kind=="lease") {
        s.leased.insert(row);
        s.record(now,Kind::lease,out.eid(row),{{"placement",out.placements(a.placements)},
                                              {"owner",out.owner(2*s.meta.size+row)}});
    } else {
        require(kind=="reserve","projection event");
        auto& group = s.group(row);
        s.record(now,Kind::reserve,out.eid(row),{{"admission",out.admission(row,group,a,s.leased)},
                                                 {"members",out.members(row,group)}});
    }
}
void Projection::emit(Id now, Text, Id row, const Admission& a, const Ids& owners) {
    state_->block(now,row,a,&owners);
}
void Projection::emit(Id now, Text, Id row, const Admission& a, const Slots& slots, const Ids& owners) {
    auto& s = *state_;
    auto out = s.draft();
    auto& group = s.group(row);
    s.record(now,Kind::fallback,out.eid(row),{{"decision",out.admission(row,group,a,s.leased,&owners)},
                                             {"members",out.members(row,group)},{"slots",out.slots(slots)}});
}
void Projection::emit(Id now, Text, Id row, const Admission& a, Id ready, bool trial,
                      const Slots& slots, const std::vector<MemoryRequest>& memory) {
    auto& s = *state_;
    auto out = s.draft();
    s.blocked.erase(row);
    s.active.at(row).started = true;
    if (s.account) {
        s.holds.erase(row+s.meta.size);
        Claim claim{a.placements,memory};
        auto save = [&](Id id) {
            s.holds[id].set(s.budget,out.held({id,NO_ID,ready,trial,s.leased.contains(row),&claim}));
        };
        save(row);
        if (s.leased.contains(row)) save(2*s.meta.size+row);
    }
    s.record(now,Kind::start,out.eid(row),{{"admission",out.admission(row,s.group(row),a,s.leased)},
        {"qualified",out.b.integer(ready)},{"mode",out.b.text(trial ? "trial" : "demand")},
        {"slots",out.slots(slots)}});
}

Value Projection::boundary(Id now, Id frame, Id time, const Ids& times, const Snapshot& snapshot) {
    auto& s = *state_;
    auto& b = s.point.emplace(s.budget);
    Encode out{b,s.input};
    auto update = s.input.frame(b,frame);
    require(update.terminals.size()==times.size(),"boundary terminals");
    Map keys;
    for (Id i=0; i<times.size(); ++i) keys.emplace_back(update.terminals.item(i),b.integer(times[i]));
    auto terminals = b.map(std::move(keys));
    auto data = s.meta.empty_boundary ? b.map() : out.snapshot(snapshot,update);
    auto cycle = b.integer(update.key.cycle), attempt = b.integer(update.key.attempt);
    auto point = b.record("costmodel.run_record.Boundary",{
        {"time_ns",b.integer(time)},{"cycle",cycle},{"attempt",attempt},{"terminals",terminals},{"state",data}});
    s.writer.boundary(point);
    ++s.updates;
    s.record(now,Kind::boundary,{},{{"cycle",cycle},{"attempt",attempt},{"terminals",terminals}});
    return point;
}

bool Projection::checkpoint(Id, Text kind, Id row, std::span<const Notice> heap, const Ids& owners, Id& total) {
    auto& s = *state_;
    Builder b(s.budget);
    Encode out{b,s.input};
    List active;
    Map waiting_ports, held, busy;
    for (auto& [id,item] : s.active) {
        auto info = s.input.row(b,id);
        auto ports = out.ports(info,item.tail);
        auto binding = item.cached_binding ? item.cached_binding : info.bound;
        active.push_back(b.tuple({info.instance,item.bound ? binding : b.null(),ports}));
        auto missing = waiting(out,item,ports);
        if (missing.size()) waiting_ports.emplace_back(info.instance,missing);
    }
    for (Id owner : owners) held.emplace_back(out.owner(owner),s.holds.at(owner).value);
    for (auto [thread,id] : s.busy) busy.emplace_back(out.sym(thread),out.eid(id));
    auto queue = out.tuple(heap,[&](const Notice& n){ return out.pending_due(n); });
    auto queues = b.tuple({queue,b.map(std::move(waiting_ports)),b.map(std::move(held)),b.map(std::move(busy))});
    auto [trace,index,checkpoints] = s.writer.measured();
    s.accounted = {trace,index,checkpoints,width(b.tuple(active)),width(queues)};
    total = s.meta.templates;
    for (Id value : s.accounted) total = add(total,value);
    if (total<=s.cap.number()) {
        s.peak_host = std::max(total,s.peak_host);
        return false;
    }
    auto trigger = b.text(kind);
    if (kind!="templates")
        trigger = b.tuple({trigger,kind=="expand" || kind=="start" ? out.eid(row) : b.integer(row)});
    s.before_initial = kind=="templates";
    s.failure = s.final.copy(out.failure("INCOMPLETE",b.text("host_bytes"),spelling(trigger),
                                          b.integer(total),s.cap,b.tuple({trigger})));
    return true;
}

void Projection::budget_failure(Id seconds, Id bytes) {
    auto& s = *state_;
    auto& b = s.final;
    Encode out{b,s.input};
    s.failure = out.failure("PENDING",b.text("simulation_budget"),"run",{},
                            b.tuple({b.integer(seconds),b.integer(bytes)}));
}

void Projection::halt(Id, Text reason, Id row, Id value) {
    auto& s = *state_;
    auto& b = s.final;
    Encode out{b,s.input};
    if (reason=="input") s.failure = b.copy(s.input.error(b,value,row));
    else if (reason=="resident" || reason=="events" || reason=="time") {
        auto trigger = reason=="time" ? b.tuple({b.text("advance"),b.integer(value)}) : out.eid(row);
        s.failure = out.failure("INCOMPLETE",b.text(reason),spelling(trigger),b.integer(value),
                                s.limits.get(reason),b.tuple({trigger}));
    } else if (reason=="cancelled")
        s.failure = out.failure("INCOMPLETE",b.text(reason),std::to_string(value),b.integer(value));
    else if (reason=="window") {
        s.window = true;
        s.failure = out.failure("PENDING",b.text(reason),"column bindings");
    } else {
        auto actual = reason=="cache_reference" ? s.input.storage(b,value).item(1) : b.null();
        s.failure = out.failure("PENDING",b.text(reason),spelling(out.eid(row)),actual);
    }
}

void Projection::binding_error(Id, Text reason, Id row, Value actual, Value required) {
    auto& s = *state_;
    Encode out{s.final,s.input};
    s.failure = out.failure(reason=="rebinding" ? "INVALID_INPUT" : "PENDING",out.b.text(reason),
                            spelling(out.eid(row)),actual,required);
}

void Projection::initial_error(Id, const Reservation& r, Id storage) {
    auto& s = *state_;
    Encode out{s.final,s.input};
    auto result = out.reservation(r);
    auto key = out.eid(s.input.acquire(storage));
    s.failure = out.failure(r.status=="FAILED" ? "REJECTED" : r.status,result.get("reason"),spelling(key),
                            result,{},causes(out.b,key,result.get("holders")));
}

void Projection::error(Id, const Halt& error, const Ids& owners) {
    auto& s = *state_;
    auto& b = s.final;
    Encode out{b,s.input};
    auto row = error.location;
    if (error.admission) {
        auto decision = out.admission(row,s.group(row),*error.admission,s.leased,&owners);
        auto key = out.eid(row);
        s.failure = out.failure(error.status,decision.get("reason"),spelling(key),decision.get("detail"),{},
                                causes(b,key,decision.get("holders")));
    } else if (!error.work.empty()) {
        Map work;
        std::set<Value,decltype(&records::less)> missing(&records::less);
        for (auto& witness : error.work) {
            work.emplace_back(out.eid(witness.key),out.demands(witness.demands));
            for (auto& demand : witness.demands)
                if (!lookup(s.meta.capacities,out.sym(demand.resource))) missing.insert(out.sym(demand.resource));
        }
        std::string location;
        if (error.reason=="capacity") {
            location = "[";
            for (auto name : missing) {
                if (location.size()>1) location += ", ";
                location += spelling(name,true);
            }
            location += "]";
        } else location = spelling(out.sym(row));
        s.failure = out.failure(error.status,b.text(error.reason),location,{},{},{},b.map(std::move(work)));
    } else {
        auto key = row<s.meta.size ? out.eid(row) : b.integer(row);
        s.failure = out.failure(error.status,b.text(error.reason),spelling(key));
    }
}

namespace {

// Keep the original insertion order for unresolved producers and graphlib's
// first cycle. The public waiting map can still be sorted canonically.
struct WaitGraph {
    Builder& b;
    Ids order;
    std::map<Id,Ids> edges;
    Ids& operator[](Value value) {
        Id key = b.copy(value).id;
        auto [it,inserted] = edges.try_emplace(key);
        if (inserted) order.push_back(key);
        return it->second;
    }
    Value map() const {
        Map rows;
        for (auto& [key,parents] : edges) {
            List values;
            for (Id id : parents) values.push_back(b.at(id));
            rows.emplace_back(b.at(key),b.tuple(values));
        }
        return b.map(std::move(rows));
    }
    Value analyze(Encode& out) {
        for (auto& [key,parents] : edges) {
            std::set<Id> seen;
            std::erase_if(parents,[&](Id id){ return !seen.insert(id).second; });
        }
        auto actual = map();
        auto unresolved = [&](Id task, Id parent=NO_ID) {
            auto node = b.at(task);
            auto missing = parent==NO_ID ? node : b.at(parent);
            auto causes = parent==NO_ID ? b.tuple({node}) : b.tuple({node,missing});
            return out.failure("PENDING",b.text("unresolved"),spelling(missing),actual,{},causes);
        };
        Ids roots;
        std::map<Id,Ids> successors;
        auto discover = [&](Id id) {
            if (successors.try_emplace(id).second) roots.push_back(id);
        };
        for (Id task : order) {
            auto& parents = edges.at(task);
            if (parents.empty()) return unresolved(task);
            discover(task);
            for (Id parent : parents) {
                auto entry = edges.find(parent);
                if (entry==edges.end() || entry->second.empty()) return unresolved(task,parent);
                discover(parent);
                successors.at(parent).push_back(task);
            }
        }
        std::set<Id> done;
        std::map<Id,Id> position;
        Pairs stack;
        for (Id root : roots) {
            if (done.contains(root)) continue;
            stack.emplace_back(root,0);
            position[root] = 0;
            while (!stack.empty()) {
                auto& [task,i] = stack.back();
                const auto& children = successors.at(task);
                if (i==children.size()) {
                    done.insert(task);
                    position.erase(task);
                    stack.pop_back();
                    continue;
                }
                auto child = children[i++];
                if (done.contains(child)) continue;
                if (auto found = position.find(child); found!=position.end()) {
                    List cycle{b.at(child)};
                    for (Id j=stack.size(); j>found->second; --j) cycle.push_back(b.at(stack[j-1].first));
                    return out.failure("REJECTED",b.text("deadlock"),spelling(cycle.front()),
                                       actual,{},b.tuple(cycle));
                }
                position[child] = stack.size();
                stack.emplace_back(child,0);
            }
        }
        return out.failure("PENDING",b.text("unresolved"),"run",actual);
    }
};

}  // namespace

Value Projection::State::graph(const Waits& waits, const Pairs* tails) {
    auto& b = final;
    Encode out{b,input};
    WaitGraph graph{b};
    auto key = [&](Id id) {
        if (tails && NO_ID-id<tails->size()) {
            auto [thread,frame] = tails->at(NO_ID-id);
            return b.tuple({b.text("queue"),out.sym(thread),b.integer(frame)});
        }
        return b.copy(input.signal(b,id));
    };
    for (Id row : waits.order) {
        auto& parents = graph[key(row)];
        for (Id peer : waits.edges.at(row)) parents.push_back(key(peer).id);
    }
    for (auto& [row,frozen] : blocked) {
        if (!active.contains(row) && !waits.pending_host.contains(row)) continue;
        auto eid = out.eid(row);
        auto resource = b.tuple({b.text("resource"),frozen.value.item(0),eid});
        graph[eid] = {resource.id};
        auto holders = frozen.value.item(1);
        auto accesses = frozen.value.item(2);
        for (Id i=0; i<accesses.size(); ++i) {
            auto& producers = graph[holders.item(i)];
            producers.clear();
            auto refs = accesses.item(i);
            for (Id j=0; j<refs.size(); ++j) producers.push_back(b.copy(refs.item(j)).id);
        }
        auto& parents = graph[resource];
        for (Id i=0; i<holders.size(); ++i) parents.push_back(b.copy(holders.item(i)).id);
    }
    Pairs original;
    for (auto& [id,item] : active)
        if (tails || !item.bound) original.emplace_back(item.order,id);
    std::ranges::sort(original);
    for (auto [order,id] : original) {
        auto& item = active.at(id);
        auto info = input.read(b,id,RowPart::core);
        if (!item.bound && info.missing.size()) {
            auto& parents = graph[info.instance];
            parents.clear();
            for (Id i=0; i<info.missing.size(); ++i) parents.push_back(b.copy(info.missing.item(i)).id);
        }
        if (!tails) continue;
        // Dependency order and repeated inputs belong to the registration,
        // while serialized maps are sorted by the public port keys.
        std::ranges::sort(item.woken);
        for (auto port : input.registered_ports(id)) {
            if (std::ranges::binary_search(item.woken,port.id)) continue;
            auto signal = input.delivery(b,port.id,port.signal);
            graph[info.instance].push_back(b.copy(signal_owner(signal)).id);
        }
        for (Id peer : item.group) {
            auto member = active.find(peer);
            if (peer!=id && (member==active.end() || !member->second.started))
                graph[info.instance].push_back(b.copy(out.eid(peer)).id);
        }
    }
    Value result = graph.map();
    if (tails) failure = graph.analyze(out);
    return result;
}

// A summary without a byte limit has no per-event projection. On failure
// reconstruct only the live waits, with the original registration order.
void Projection::recover(Id row, const Launch& job, Dependencies& deps, bool lease, bool stalled) {
    auto& s = *state_;
    auto count = columns::add(job.group.size(), stalled ? job.ports.size() : 0);
    if (count) s.budget.check("projection.active",columns::product(count,sizeof(Id)));
    auto& item = s.active.try_emplace(row,Active{job.tail,job.thread,job.registered,job.group}).first->second;
    item.bound = job.bound;
    item.started = job.start != NO_ID;
    if (lease) s.leased.insert(row);
    if (!stalled) return;
    item.woken.reserve(job.ports.size());
    bool complete = !deps.missing(row);
    for (auto& port : job.ports)
        if (complete || deps.published(port.signal)) item.woken.push_back(port.id);
}

void Projection::recover_block(Id row, const Admission& wait, bool host) {
    auto& s = *state_;
    s.remember_block(row,s.draft().admission(row,s.group(row),wait,s.leased,nullptr,host),wait);
}

void Projection::stall(Id now, const Pairs& tails, const Waits& waits, const Ids& owners) {
    auto& s = *state_;
    Encode out{s.final,s.input};
    s.edges = s.graph(waits,&tails);
    auto holders = out.tuple(owners,[&](Id owner){ return out.owner(owner); });
    s.record(now,Kind::stall,{},{{"waiting",s.edges},{"limits",s.meta.slots},{"holders",holders}});
}

Value Projection::State::stats(Id now, const Totals& totals) {
    auto& b = final;
    Encode out{b,input};
    auto host = b.map();
    if (account) host = b.fields({
        {"templates",b.integer(meta.templates)},{"trace",b.integer(accounted[0])},
        {"index",b.integer(accounted[1])},{"checkpoints",b.integer(accounted[2])},
        {"active",b.integer(accounted[3])},{"queues",b.integer(accounted[4])}});
    Fields values{
        {"events",b.integer(totals.starts)},{"resident",b.integer(totals.resident)},
        {"host_bytes",account ? b.integer(peak_host) : b.null()},{"sequence_key",meta.sequence_key},
        {"host",host},{"updates",b.integer(updates)},{"limits",limits}};
    if (now) {
        Map utilization, residency;
        for (auto& [key,value] : totals.utilization)
            utilization.emplace_back(out.sym(key),b.ratio(value.rational()));
        for (auto [id,time] : totals.sm) {
            auto device = out.sym(id);
            auto count = lookup(meta.machines,device).get("sm_count").number();
            residency.emplace_back(device,b.ratio(Rational(time,Integer(now)*count)));
        }
        values.emplace_back("resource_utilization",b.map(std::move(utilization)));
        values.emplace_back("sm_residency",b.map(std::move(residency)));
    }
    if (meta.recording.journal!=JournalMode::none && updates) {
        Map exposure, overlap, counts;
        List waits, critical;
        for (auto [gap,row] : totals.waits) {
            critical.push_back(b.integer(row));
            waits.push_back(b.tuple({b.integer(gap),b.integer(row)}));
        }
        for (auto& [rank,meter] : totals.exposure) {
            Map partition;
            for (auto& [tags,time] : meter.partition) {
                List labels;
                for (Id id : tags) labels.push_back(b.text(totals.tags.at(id)));
                std::ranges::sort(labels,records::less);
                partition.emplace_back(b.tuple(labels),b.integer(time));
            }
            exposure.emplace_back(b.integer(rank),b.map(std::move(partition)));
            if (meter.fused)
                overlap.emplace_back(b.integer(rank),b.tuple({b.integer(meter.crossed),b.integer(meter.fused)}));
        }
        auto events = writer.counts();
        for (Id i=0; i<events.size(); ++i) counts.emplace_back(b.text(records::names[i]),b.integer(events[i]));
        Map first;
        for (auto [key,time] : totals.first) {
            auto [cycle,attempt,rank] = key;
            first.emplace_back(b.tuple({b.integer(cycle),b.integer(attempt),b.integer(rank)}),b.integer(time));
        }
        values.emplace_back("first_starts",b.map(std::move(first)));
        values.emplace_back("path",out.ids(totals.path));
        values.emplace_back("critical",b.tuple(critical));
        values.emplace_back("waits",b.tuple(waits));
        values.emplace_back("exposure",b.map(std::move(exposure)));
        if (!overlap.empty()) values.emplace_back("exposure_overlap",b.map(std::move(overlap)));
        values.emplace_back("events_by_kind",b.map(std::move(counts)));
        values.emplace_back("event_digest",b.text(writer.journal_digest()));
    }
    return b.fields(std::move(values));
}

records::Handle Projection::finish(Id now, const Totals& totals, const Waits& waits,
                                   const LinesByDevice& lanes_used) {
    auto& s = *state_;
    auto& b = s.final;
    Encode out{b,s.input};
    auto& meta = s.meta;
    if (!s.failure && meta.unmatched.size())
        s.failure = out.failure("INVALID_INPUT",b.text("unmatched"),"microbenchmarks",meta.unmatched);
    if (s.failure) {
        if (!s.edges) s.edges = s.graph(waits);
        if (!present(s.failure.get("work"))) {
            Builder updated(s.budget);
            s.failure = b.copy(records::replace(updated,s.failure,{{"work",meta.work}}));
        }
        s.record(now,Kind::failure,{},{{"failure",s.failure},{"waiting",s.edges}});
        struct Cancel { Id order; Value key; Text phase; };
        std::pmr::vector<Cancel> cancelled{&s.pool};
        cancelled.reserve(s.active.size());
        for (auto& [row,item] : s.active)
            cancelled.push_back({s.input.cancellation_order(row),out.eid(row),item.phase});
        std::ranges::sort(cancelled,[](const Cancel& a, const Cancel& b) {
            return a.order!=b.order ? a.order<b.order : records::less(a.key,b.key);
        });
        for (auto& item : cancelled)
            s.record(now,Kind::cancel,item.key,{{"phase",b.text(item.phase)}});
        Map sm;
        for (auto& [id,used] : lanes_used) {
            auto device = out.sym(id);
            auto count = lookup(meta.machines,device).get("sm_count").number();
            s.budget.check("projection.rollback",columns::product(count,sizeof(Value)));
            List lanes;
            lanes.reserve(count);
            for (Id i=0; i<count; ++i) lanes.push_back(out.lane({},used.contains(i)));
            sm.emplace_back(device,b.tuple(lanes));
        }
        s.record(now,Kind::rollback,{},{{"slots",meta.slots},{"sm",b.map(std::move(sm))}});
    }
    Map peaks;
    for (auto& snap : meta.initial) {
        Pair loc{snap.device,snap.domain};
        if (!s.peaks.contains(loc)) s.memory(now,snap,{},true);
        auto& peak = s.peaks.at(loc);
        if (meta.summary && meta.ideal.contains(loc) && !s.window && !s.before_initial)
            s.record(now,Kind::memory,{},{{"snapshot",peak.snapshot.value}});
        auto key = b.tuple({b.integer(loc.first),out.sym(loc.second)});
        peaks.emplace_back(key,b.fields({{"total",b.integer(peak.total)},{"live",b.integer(peak.live)},
              {"pinned",b.integer(peak.pinned)},{"snapshot",peak.snapshot.value}}));
    }
    return s.writer.finish(b.fields({
        {"plan",meta.plan},{"sequence",meta.sequence.get("index")},{"source",meta.source},
        {"peaks",b.map(std::move(peaks))},{"stats",s.stats(now,totals)},
        {"time_ns",b.integer(now)},{"failure",out.nullable(s.failure)}}));
}

}  // namespace costmodel::sim
