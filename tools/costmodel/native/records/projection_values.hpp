#pragma once

#include "records/projection_input.hpp"
#include "records/memory_rows.hpp"
#include "records/record_values.hpp"

namespace costmodel::sim::projection {

using records::Fields;
using records::Tag;
using Map = records::Pairs;
using List = std::vector<Value>;
using Text = std::string_view;

constexpr std::array<Text,7> parts{"wait","launch","body","tail","record","save","restore"};
constexpr std::array<Text,5> usage{"threads","warps","registers","shared","blocks"};

using records::lookup;
using records::present;

inline Map entries(Value table) {
    Map result;
    result.reserve(table.size());
    for (Id i=0; i<table.size(); ++i) result.emplace_back(table.key(i),table.item(i));
    return result;
}

inline Text short_name(Value v) {
    return v.text().substr(v.text().rfind('.')+1);
}

// Failure.location is a Python str(), with repr() for nested identifiers.
inline std::string spelling(Value value, bool nested=false) {
    switch (value.tag()) {
        case Tag::null: return "None";
        case Tag::boolean: return value.text()=="true" ? "True" : "False";
        case Tag::text: case Tag::bytes: {
            auto text = value.text();
            bool bytes = value.tag()==Tag::bytes;
            if (!bytes && !nested) return std::string(text);
            char quote = text.find('\'')!=Text::npos && text.find('"')==Text::npos ? '"' : '\'';
            std::string result = bytes ? "b" : "";
            result += quote;
            constexpr char hex[] = "0123456789abcdef";
            for (unsigned char c : text) {
                if (c=='\n') result += "\\n";
                else if (c=='\r') result += "\\r";
                else if (c=='\t') result += "\\t";
                else if (c<32 || c==127 || (bytes && c>=128)) {
                    result += "\\x";
                    result += hex[c>>4];
                    result += hex[c&15];
                } else {
                    if (c==quote || c=='\\') result += '\\';
                    result += c;
                }
            }
            return result + quote;
        }
        case Tag::tuple: case Tag::record: case Tag::map: {
            bool record = value.tag()==Tag::record, map = value.tag()==Tag::map;
            std::string out = record ? std::string(short_name(value)) : "";
            out += map ? '{' : '(';
            for (Id i=0; i<value.size(); ++i) {
                if (i) out += ", ";
                if (record) out += spelling(value.key(i))+"=";
                if (map) out += spelling(value.key(i),true)+": ";
                out += spelling(value.item(i),true);
            }
            if (!record && !map && value.size()==1) out += ',';
            return out + (map ? '}' : ')');
        }
        case Tag::rational: {
            auto num = spelling(value.item(0)), den = spelling(value.item(1));
            if (nested) return "Fraction("+num+", "+den+")";
            return den=="1" ? num : num+"/"+den;
        }
        default: return std::string(value.text());
    }
}

// All intermediates live in the caller's draft. Only the active frontier,
// latest checkpoint and strictly greater memory peaks survive a page flush.
struct Encode {
    Builder& b;
    const ProjectionInput& in;
    const Metadata& m = in.meta;

    Value optional(Id n) const { return n==NO_ID ? b.null() : b.integer(n); }
    Value nullable(Value v) const { return v ? v : b.null(); }
    Value eid(Id row) const { return in.execution(b,row); }
    Value sym(Id id) const { return in.symbol(id); }
    Value owner(Id id) const {
        if (id<m.size) return eid(id);
        return b.tuple({b.text(id/m.size==1 ? "submit" : "lease"),eid(id%m.size)});
    }

    template<class Items, class Project>
    Value tuple(const Items& items, Project project) const {
        List values;
        values.reserve(items.size());
        for (auto& item : items) values.push_back(project(item));
        return b.tuple(values);
    }
    Value ids(std::span<const Id> values) const { return tuple(values,[&](Id v){ return b.integer(v); }); }
    Value members(Id row, const Ids& group) const {
        return group.empty() ? b.tuple({eid(row)}) : tuple(group,[&](Id peer){ return eid(peer); });
    }
    Value slots(const Slots& values, bool symbols=true) const {
        Map items;
        for (auto [key,count] : values)
            items.emplace_back(symbols ? sym(key) : b.integer(key), b.integer(count));
        return b.map(std::move(items));
    }
    Value demands(const Demands& needs, bool integral=false) const {
        Map values;
        for (auto& [id,amount] : needs)
            values.emplace_back(sym(id),b.ratio(amount.rational(),integral));
        return b.map(std::move(values));
    }
    Value failure(Text status, Value reason, Text location, Value actual={}, Value required={},
                  Value causes={}, Value work={}) const {
        return b.record("costmodel.contracts.Failure",{
            {"status",b.text(status)},{"reason",reason},{"location",b.text(location)},
            {"work",nullable(work)},{"lower",b.null()},{"upper",b.null()},
            {"actual",nullable(actual)},{"required",nullable(required)},
            {"causes",causes ? causes : b.tuple({})}});
    }
    Value due(const Notice& n) const {
        return b.record("costmodel.contracts.Due",{
            {"execution",in.signal(b,n.execution)},{"revision",b.integer(n.revision)},
            {"time_ns",b.integer(n.due)},{"stage",b.integer(n.stage)}});
    }
    Value ports(const RowInfo& info, Id tail) const {
        if (tail==NO_ID) return info.ports;
        auto data = entries(info.ports);
        data.emplace_back(b.text("stream"),b.tuple({b.text("finished"),eid(tail)}));
        return b.map(std::move(data));
    }
    Value allocation(const Allocation& a) const {
        return b.record("costmodel.contracts.AllocationId",{
            {"device",b.integer(a.device)},{"domain",sym(a.domain)},{"pool",sym(a.pool)},
            {"segment",b.integer(a.segment)},{"block",b.integer(a.block)},{"generation",b.integer(a.generation)}});
    }
    Value line(const Line& v) const {
        return b.tuple({allocation(v.allocation),sym(v.version),sym(v.offset)});
    }
    Value lines(const std::vector<Line>& values) const {
        return tuple(values,[&](auto& v){ return line(v); });
    }
    Value accesses(const Ids& ids) const { return tuple(ids,[&](Id id){ return in.signal(b,id); }); }
    Value block(const Block& v, Value id) const {
        return b.record("costmodel.memory.Block",{
            {"allocation",id},{"requested",b.integer(v.requested)},{"size",b.integer(v.size)},
            {"storage",in.storage(b,v.storage)},{"kind",sym(v.kind)},{"accesses",accesses(v.accesses)},
            {"owner",b.boolean(v.owner)},{"capture",in.signal(b,v.capture)},{"outside",b.boolean(v.outside)}});
    }
    Value request(const MemoryRequest& v) const {
        return b.record("costmodel.memory.MemoryRequest",{
            {"size",b.integer(v.size)},{"device",b.integer(v.device)},{"domain",sym(v.domain)},
            {"pool",sym(v.pool)},{"ordinal",b.integer(v.ordinal)},{"storage",in.storage(b,v.storage)},
            {"kind",sym(v.kind)},{"accesses",accesses(v.accesses)},{"owner",b.boolean(v.owner)},
            {"capture",in.signal(b,v.capture)},{"outside",b.boolean(v.outside)}});
    }
    enum class MemoryView { full, peak, rejected };
    Value memory(const MemorySnapshot& v, Value active, MemoryView view=MemoryView::full,
                 MemoryRows* cache=nullptr) const {
        Map pools;
        Ids segments, blocks;
        bool ordered_segments=true, ordered_blocks=true;
        auto pool = [&](Value key, Id reserved, Id free, Id live, Id maximum) {
            pools.emplace_back(key,b.fields({{"reserved",b.integer(reserved)},{"free",b.integer(free)},
                                             {"in_use",b.integer(live)},{"maximum",b.integer(maximum)}}));
        };
        if (view==MemoryView::full) {
            for (auto& p : v.pools) pool(sym(p.pool),p.reserved,p.free,p.in_use,p.maximum);
            segments.reserve(columns::product(2,v.segments.size()));
            Id prior=0;
            for (auto& seg : v.segments) {
                auto encode = [&] {
                    auto free = tuple(seg.free,[&](auto pair){
                        return b.tuple({b.integer(pair.first),b.integer(pair.second)});
                    });
                    return std::pair{b.integer(seg.segment), b.record("costmodel.memory.Segment",{
                        {"pool",sym(seg.pool)},{"size",b.integer(seg.size)},{"free",free}})};
                };
                auto [key,value]=cache ? cache->segment(b,seg,encode) : encode();
                if (!segments.empty() && prior>=seg.segment) ordered_segments=false;
                prior=seg.segment;
                segments.push_back(key.id);
                segments.push_back(value.id);
            }
        } else pool(b.text("default"),view==MemoryView::peak ? v.in_use : 0,0,v.in_use,0);
        auto delayed = b.tuple({});
        if (view!=MemoryView::peak) {
            blocks.reserve(columns::product(2,v.blocks.size()));
            const Allocation* prior=nullptr;
            List delayed_ids;
            delayed_ids.reserve(v.delayed.size());
            for (auto& item : v.blocks) {
                auto encode = [&] {
                    auto id = allocation(item.allocation);
                    return std::pair{id,block(item,id)};
                };
                auto [key,value]=cache ? cache->block(b,item,encode) : encode();
                const auto& id=item.allocation;
                if (prior && ordered_blocks) {
                    // Symbol IDs need not follow public domain or pool spelling.
                    bool same_names=prior->domain==id.domain && prior->pool==id.pool;
                    ordered_blocks=same_names ? *prior<id : records::less(b.at(blocks[blocks.size()-2]),key);
                }
                // Physical snapshots list delayed owners in block order.
                // Reuse their existing keys without re-encoding allocations.
                if (delayed_ids.size()<v.delayed.size() && id==v.delayed[delayed_ids.size()])
                    delayed_ids.push_back(key);
                prior=&id;
                blocks.push_back(key.id);
                blocks.push_back(value.id);
            }
            // A tentative reservation can append delayed IDs independently.
            for (size_t i=delayed_ids.size(); i<v.delayed.size(); ++i)
                delayed_ids.push_back(allocation(v.delayed[i]));
            delayed = b.tuple(delayed_ids);
        }
        return b.record("costmodel.memory.MemorySnapshot",{
            {"time_ns",b.integer(v.time_ns)},{"device",b.integer(v.device)},{"domain",sym(v.domain)},
            {"reserved",b.integer(v.reserved)},{"in_use",b.integer(v.in_use)},{"requested",b.integer(v.requested)},
            {"outside",b.integer(v.outside)},{"total",b.integer(v.total)},{"pinned",b.integer(v.pinned)},
            {"maximum",b.integer(v.maximum)},{"pools",b.map(std::move(pools))},
            {"segments",b.map_ids(segments,ordered_segments)},{"blocks",b.map_ids(blocks,ordered_blocks)},
            {"delayed",delayed},{"active",active},{"generation",b.integer(v.generation)}});
    }
    Value reservation(const Reservation& r, Value key={}, const Ids* owners=nullptr) const {
        auto alloc = [&](auto& a){ return allocation(a); };
        auto location = [&](auto& loc){
            return b.tuple({b.integer(loc[0]),sym(loc[1]),sym(loc[2]),b.integer(loc[3])});
        };
        auto actual = b.null();
        if (r.actual) {
            List active;
            if (owners && !m.summary) for (Id id : *owners) active.push_back(owner(id));
            if (owners) active.push_back(key);
            auto& v = *r.actual;
            bool ideal = m.summary && m.ideal.contains({v.device,v.domain});
            actual = memory(v,b.tuple(active),ideal ? MemoryView::rejected : MemoryView::full);
        }
        return b.record("costmodel.memory.Reservation",{
            {"status",b.text(r.status)},{"allocations",tuple(r.allocations,alloc)},
            {"reason",r.reason.empty() ? b.null() : b.text(r.reason)},
            {"location",r.reason.empty() ? b.tuple({}) : location(r.location)},
            {"holders",tuple(r.holders,alloc)},{"returns",tuple(r.returns,location)},
            {"required",r.required ? b.integer(r.required) : b.null()},{"actual",actual}});
    }
    Value placements(std::span<const Placement> rows) const {
        return tuple(rows,[&](auto& v){
            return b.tuple({sym(v.device),b.integer(v.first),ids(v.positions),b.integer(v.issued)});
        });
    }
    Value admission(Id row, const Ids& group, const Admission& a, const std::set<Id>& leased,
                    const Ids* owners=nullptr, bool host=false) const {
        auto key = host ? owner(m.size+row) : eid(group.empty() ? row : group.front());
        auto reason = a.reason.empty() ? b.null() : b.text(a.reason);
        auto detail = b.null(), allocations = b.tuple({});
        auto holders = tuple(a.owners,[&](Id id){ return owner(leased.contains(id) ? 2*m.size+id : id); });
        if (a.reservation) {
            detail = reservation(*a.reservation,key,owners);
            allocations = detail.get("allocations");
            holders = detail.get("holders");
        } else if (a.reason=="slot") reason = sym(a.resource.id);
        else if (a.reason=="unplaceable") {
            detail = a.resource.kind==ResourceClass::slot
                ? b.tuple({sym(a.resource.id),b.integer(a.actual),b.integer(a.required)}) : sym(a.resource.id);
        } else if (a.reason=="mandatory") detail = b.tuple({in.read(b,a.actual,RowPart::core).key});
        else if (a.reason=="residency") detail = sym(a.resource.id);
        else if (a.resource.kind==ResourceClass::grid && !a.reason.empty()) {
            auto device = sym(a.resource.id);
            auto find_grid = [&](Id peer) {
                auto grid = in.read(b,peer,RowPart::core).grid;
                if (!present(grid) || records::compare(grid.get("device"),device)) return false;
                detail = grid.get("residency").get("failure");
                if (!present(detail)) {
                    auto actual = a.reason=="grid_peak" ? grid.get("grid_peak") : optional(a.actual);
                    auto work = a.reason=="cooperative" ? grid.get("remaining") : b.null();
                    if (a.reason=="cooperative") actual = b.null();
                    detail = failure(a.status,reason,spelling(device),actual,{},{},work);
                }
                return true;
            };
            if (group.empty()) find_grid(row);
            else for (Id peer : group) if (find_grid(peer)) break;
        }
        auto all = placements(a.placements);
        auto first = all.size() ? all.item(0) : Value{};
        return b.record("costmodel.arbiter.Admission",{
            {"key",key},{"status",b.text(a.status)},{"reason",reason},{"holders",holders},
            {"allocations",allocations},{"placement",first ? first.item(2) : b.tuple({})},
            {"first",first ? first.item(1) : b.integer(0)},{"issued",first ? first.item(3) : b.integer(0)},
            {"detail",detail},{"placements",all}});
    }
    Value held(const HeldState& item) const {
        Id row = item.owner%m.size;
        auto info = in.read(b,row,RowPart::core);
        bool host = item.owner/m.size==1;
        bool empty = item.owner==row && (item.leased || (!info.group.empty() && row!=info.group.front()));
        auto empty_tuple = b.tuple({});
        List members, grids;
        auto member = [&](const RowInfo& peer, Id time) {
            members.push_back(b.record("costmodel.arbiter.Member",{
                {"key",peer.member},{"priority",b.signed_integer(peer.priority)},
                {"queued_ns",b.integer(time)},{"rank",b.integer(peer.rank)}}));
        };
        auto demand = b.map(), memory = empty_tuple, launch = b.null(), placement = empty_tuple;
        if (host) {
            member(info,item.qualified);
            demand = b.map({{sym(info.slot),b.integer(1)}});
        } else if (!empty) {
            std::map<Value,Id,decltype(&records::less)> totals(&records::less);
            if (info.group.size()>1) {
                auto joint = info.options.get("joint_slots");
                for (Id i=0; i<joint.size(); ++i) totals[joint.key(i)] = joint.item(i).number();
            }
            auto collect = [&](const RowInfo& peer) {
                member(peer,item.ready);
                for (auto slot : peer.slots) {
                    auto& count = totals[sym(slot.resource)];
                    count = add(count,slot.amount);
                }
                if (present(peer.grid)) grids.push_back(peer.grid);
            };
            if (info.group.empty()) collect(info);
            else for (Id peer : info.group) collect(in.read(b,peer,RowPart::core));
            Map values;
            for (auto [key,count] : totals) values.emplace_back(key,b.integer(count));
            demand = b.map(std::move(values));
            launch = b.tuple(grids);
            if (item.claim) {
                memory = tuple(item.claim->memory,[&](auto& v){ return request(v); });
                placement = placements(item.claim->placements);
            }
        }
        auto zero = b.integer(0);
        auto req = b.record("costmodel.arbiter.Request",{
            {"key",host ? owner(item.owner) : info.instance},{"members",b.tuple(members)},
            {"slots",demand},{"memory",memory},{"prefetch",b.boolean(!empty && !host && item.trial)},
            {"launch",launch},{"phase",zero},{"thread",zero},{"ordinal",zero},{"priorities",b.boolean(true)}});
        return b.tuple({req,placement});
    }

    Value lane(const Usage& values, bool used) const {
        if (!used && values==Usage{}) return b.map();
        Fields items;
        for (Id i=0; i<usage.size(); ++i) items.emplace_back(usage[i],b.integer(values[i]));
        return b.fields(std::move(items));
    }
    Value pending(const ActiveState& state) const {
        auto info = in.row(b,state.row);
        auto all = ports(info,state.tail);
        Map waiting;
        for (auto id : state.missing) {
            auto port = in.port(id);
            waiting.emplace_back(port,lookup(all,port));
        }
        auto name = b.text(""), left = b.null(), speed = b.null(), paused = b.null();
        List stages;
        if (auto* flight = state.flight) {
            auto& steps = flight->task.steps;
            name = b.text(parts.at(Id(steps.at(flight->index).part)));
            if (flight->active) {
                left = b.ratio(state.progress->remaining.rational());
                speed = b.ratio(state.progress->speed.rational());
            }
            if (!flight->paused.zero()) paused = b.ratio(flight->paused.rational());
            for (Id i=flight->index+flight->active; i<steps.size(); ++i)
                stages.push_back(b.tuple({b.text(parts.at(Id(steps[i].part))),b.ratio(steps[i].duration.rational())}));
        }
        return b.fields({
            {"instance",info.instance},{"phase",name},{"host_ns",b.integer(state.qualified)},
            {"ready_ns",optional(state.ready)},{"start_ns",optional(state.start)},{"remaining",left},
            {"speed",speed},{"paused",paused},{"stages",b.tuple(stages)},{"waiting",b.map(std::move(waiting))},
            {"fallback",b.boolean(state.fallback)},{"submitted",b.boolean(state.submitted)},
            {"bound",state.bound ? info.bound : b.null()}});
    }
    Value queues(const QueueState& frame) const {
        Map ranks;
        for (Id i=0; i<m.ranks.size(); ++i) {
            auto rank = m.ranks.item(i);
            auto index = rank.number();
            auto counters = [&](const auto& items) {
                Map group;
                for (auto it=items.lower_bound({index,0}); it!=items.end() && it->first.first==index; ++it)
                    group.emplace_back(sym(it->first.second),b.integer(it->second));
                return b.map(std::move(group));
            };
            auto position = frame.positions.contains(index) ? frame.positions.at(index) : 0;
            ranks.emplace_back(rank,b.tuple({b.integer(position),counters(frame.cursors),
                m.multi ? counters(frame.by_thread) : b.tuple({})}));
        }
        return b.map(std::move(ranks));
    }
    Value snapshot(const Snapshot& snap, const UpdateInfo& update) const {
        Map pools, timers, cache, frames, holds, sm;
        for (auto& v : snap.pools)
            pools.emplace_back(b.tuple({b.integer(v.device),sym(v.domain)}),memory(v,b.tuple({})));
        for (auto [key,time] : snap.timers) timers.emplace_back(in.signal(b,key),b.integer(time));
        for (auto& [key,data] : snap.cache) cache.emplace_back(sym(key),lines(data));
        for (auto& q : snap.queues) frames.emplace_back(b.integer(q.frame),queues(q));
        for (auto& item : snap.held) holds.emplace_back(owner(item.owner),held(item));
        for (auto& [device,values] : snap.sm) {
            List lanes;
            for (auto& row : values) {
                bool used = snap.used.contains(device) && snap.used.at(device).contains(lanes.size());
                lanes.push_back(lane(row,used));
            }
            sm.emplace_back(sym(device),b.tuple(lanes));
        }
        return b.fields({
            {"active",tuple(snap.active,[&](auto& v){ return pending(v); })},
            {"pools",b.map(std::move(pools))},{"slots",slots(snap.slots)},
            {"timers",b.map(std::move(timers))},{"cache",b.map(std::move(cache))},
            {"queues",b.map(std::move(frames))},{"held",b.map(std::move(holds))},
            {"sm",b.map(std::move(sm))},{"controls",update.controls},{"lag",update.lag}});
    }

    // The public queue stores the actual D01 sort keys of each heap item.
    Value sort_key(Value v) const {
        auto group = records::group(v.tag());
        auto code = b.integer(group);
        if (group==0) return b.tuple({code});
        if (group<=2) return b.tuple({code,v});
        List children;
        if (v.tag()==Tag::bytes) {
            auto bytes = std::string(v.text());
            for (unsigned char c : bytes) children.push_back(sort_key(b.integer(c)));
        } else {
            for (Id i=0; i<v.size(); ++i) children.push_back(sort_key(v.tag()==Tag::map ? v.key(i) : v.item(i)));
        }
        if (group==3) return b.tuple({code,b.text(short_name(v)),b.tuple(children)});
        return b.tuple({code,b.tuple(children)});
    }
    Value pending_due(const Notice& n) const {
        auto d = due(n);
        auto order = b.tuple({sort_key(d.get("execution")),sort_key(d.get("stage"))});
        return b.tuple({d.get("time_ns"),order,d.get("revision"),d});
    }
};

}  // namespace costmodel::sim::projection
