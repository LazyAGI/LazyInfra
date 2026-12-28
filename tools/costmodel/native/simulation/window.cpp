#include "simulation/sequence.hpp"

namespace costmodel::sim {
namespace {

// Window equivalence removes absolute times and allocator address drift.
// A stale cache line keeps its distance from the current allocation generation.
class Normalize {
    Builder b;
    using Text = std::string_view;
    using Location = std::tuple<Id,Id,Id>;
    using BlockKey = std::tuple<Id,Id,Id,Id,Id>;
    std::map<Location,Id> segments;
    std::map<BlockKey,Id> live;
    Id now, cycle, frame;

    Value relative(Value v, Id base) {
        return b.integer(Integer(std::string(v.text()))-base);
    }
    Value allocation(Value v) {
        auto device = v.get("device"), domain = v.get("domain"), pool = v.get("pool");
        auto segment = v.get("segment"), block = v.get("block"), generation = v.get("generation");
        Location segment_key{device.number(),domain.id,segment.number()};
        BlockKey current{device.number(),domain.id,pool.id,segment.number(),block.number()};
        return b.tuple({device,domain,pool,segments.contains(segment_key) ?
                        b.integer(segments.at(segment_key)) : segment,block,
                        live.contains(current) ? relative(generation,live.at(current)) : generation});
    }
    Value memory(Value v) {
        auto table = v.get("segments");
        std::vector<Value> layout;
        for (Id j = 0; j < table.size(); ++j) {
            auto piece = table.item(j);
            Location key{v.get("device").number(),v.get("domain").id,table.key(j).number()};
            layout.push_back(b.tuple({b.integer(segments.at(key)),piece.get("pool"),
                                      piece.get("size"),piece.get("free")}));
        }
        return b.tuple({b.tuple(layout),project(v.get("blocks")),project(v.get("delayed")),
                        v.get("outside"),v.get("pinned"),project(v.get("pools"))});
    }
    Value project(Value v, Text field = {}) {
        using columns::Tag;
        if (v.tag() == Tag::integer) {
            if (field == "host_ns" || field == "ready_ns" || field == "start_ns" ||
                    field == "queued_ns" || field == "time_ns" || field == "due_ns")
                return relative(v,now);
            if (field == "update_number" || field == "parameter_version" || field == "signal_number")
                return relative(v,frame);
        }
        if (v.tag() == Tag::record) {
            auto type = v.text();
            if (type == "costmodel.contracts.ExecutionId")
                return b.tuple({v.get("sequence"),relative(v.get("cycle"),cycle),v.get("attempt"),
                                v.get("microbatch"),v.get("instruction")});
            if (type == "costmodel.contracts.AllocationId") return allocation(v);
            if (type == "costmodel.memory.MemorySnapshot") return memory(v);
            records::Fields items;
            for (Id j = 0; j < v.size(); ++j) {
                auto key = v.key(j).text();
                auto value = v.item(j);
                if (type == "costmodel.memory.Block" && key == "storage" && value.tag() == Tag::tuple) {
                    auto first = v.get("owner").text() == "true" ? b.integer(0) : relative(value.item(0),frame);
                    value = b.tuple({first,value.item(1)});
                } else value = project(value,key);
                items.emplace_back(key,value);
            }
            return b.record(type,items);
        }
        if (v.tag() == Tag::map) {
            records::Pairs fields;
            for (Id j = 0; j < v.size(); ++j) {
                auto key = v.key(j);
                if (key.text() == "trace_id" || key.text() == "reclaimed_events") continue;
                auto result = field == "queues" && key.tag() == Tag::integer ? relative(key,frame) : project(key);
                fields.emplace_back(result,project(v.item(j),key.text()));
            }
            return b.map(std::move(fields));
        }
        if (v.tag() == Tag::tuple) {
            if (v.size() == 3 && v.item(0).text() == "timer")
                return b.tuple({v.item(0),relative(v.item(1),frame),project(v.item(2))});
            std::vector<Value> values;
            for (Id j = 0; j < v.size(); ++j) values.push_back(project(v.item(j)));
            if (field == "active") std::ranges::sort(values,Less{});
            return b.tuple(values);
        }
        return v;
    }

public:
    Normalize(Budget& budget, Value point, Id index)
        : b(budget), now(point.get("time_ns").number()), cycle(point.get("cycle").number()), frame(index) {}

    std::string state(Value point) {
        auto state = point.get("state");
        auto pools = state.get("pools");
        for (Id j = 0; j < pools.size(); ++j) {
            auto snapshot = pools.item(j);
            auto blocks = snapshot.get("blocks"), slabs = snapshot.get("segments");
            std::set<Id> ids;
            Id device = snapshot.get("device").number(), domain = snapshot.get("domain").id;
            for (Id i = 0; i < slabs.size(); ++i) ids.insert(slabs.key(i).number());
            for (Id i = 0; i < blocks.size(); ++i) {
                auto id = blocks.key(i);
                Id address = id.get("segment").number();
                ids.insert(address);
                live[{device,domain,id.get("pool").id,address,id.get("block").number()}] =
                    id.get("generation").number();
            }
            Id number = 0;
            for (Id id : ids) segments[{device,domain,id}] = number++;
        }
        canonical::Sha256 hash;
        canonical::write(hash,project(state));
        return hash.bytes();
    }
};

}  // namespace

std::string normalize(Budget& budget, Value point, Id index) {
    return Normalize(budget,point,index).state(point);
}

bool Window::observe(Id number, Id now, std::string state) {
    lengths.push_back(now-end);
    end = now;
    states.push_back(std::move(state));
    if (lengths.size() > stable) {
        states.pop_front();
        lengths.pop_front();
    }
    Id cycles = number/period;
    Ids sorted(lengths.begin(), lengths.end());
    std::sort(sorted.begin(), sorted.end());
    auto n = sorted.size();
    Rational median = (Rational(sorted[(n-1)/2]) + sorted[n/2])/2;
    bool ok = n >= stable && median > 0 && sorted.back()-sorted.front() <= spread.rational()*median &&
        std::ranges::all_of(states, [&](const auto& s) { return s == states.front(); });
    if (first && (!ok || selected != states.back())) first = 0;
    if (!first && ok) {
        selected = states.back();
        first = cycles;
    }
    return (first && cycles == first+timed) || cycles >= cap;
}

}  // namespace costmodel::sim
