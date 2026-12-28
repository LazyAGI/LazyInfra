#include "records/record_values.hpp"
#include "records/result.hpp"

namespace costmodel::records {

Result::Result(std::shared_ptr<Store> store, bool verify)
    : store_(std::move(store)), root_(store_->get(0),0,verify) {
    if (verify) check();
    canonical::Sha256 hash;
    hash.update(canonical::prefix);
    write(hash,true);
    hash.update("]");
    fingerprint_ = hash.hex();
}

void Result::check() const {
    auto n = store_->pages();
    require(n == add(size(),page_size-1)/page_size &&
            root_[Column::roots].size==2 && root_[Column::hashes].width==1 &&
            root_[Column::hashes].size==product(n,32), "D08 root layout");
    require(meta().tag()==Tag::map && meta().get("signals").tag()==Tag::map &&
            facts().get("change_hashes").size()==n, "D08 metadata");
    auto starts = root_[Column::begin];
    auto rows = root_[Column::positions];
    require(root_[Column::order].size==keys() && starts.size==keys()+1 &&
            !starts[0] && starts[keys()]==rows.size && rows.size<=size(), "D08 index length");
    Id first_equal = 0;
    for (Id i=0; i<keys(); ++i) {
        require(ordered(i)<keys() && starts[i]<starts[i+1] && starts[i+1]<=rows.size,
                "D08 index key");
        if (!i) continue;
        auto key = instance(ordered(i));
        int order = compare(instance(ordered(i-1)),key);
        require(order<=0, "D08 key order");
        if (order<0) first_equal=i;
        for (Id j=first_equal; j<i; ++j)
            require(compare(instance(ordered(j)),key,true)!=0, "D08 duplicate key");
    }
    auto hashes = root_[Column::hashes];
    Id last = 0, indexed = 0;
    for (Id i=0; i<n; ++i) {
        auto bytes = store_->get(i+1);
        string_view expected(reinterpret_cast<const char*>(hashes.data)+i*32,32);
        require(bytes.data.ends_with(expected), "D08 page identity");
        Block p(bytes,i+1,true);
        require(p.rows()==std::min(page_size,size()-i*page_size), "D08 page count");
        for (Id j=0; j<p.rows(); ++j) {
            require(p[Column::time_ns][j] >= last, "D08 cross-page time");
            last = p[Column::time_ns][j];
            if (auto id=p[Column::instance][j]) {
                require(id<=keys(), "D08 key lookup");
                Id first=starts[id-1], end=starts[id];
                while (first<end) {
                    Id mid=first+(end-first)/2;
                    if (rows[mid]<i*page_size+j) first=mid+1;
                    else end=mid;
                }
                require(first<starts[id] && rows[first]==i*page_size+j, "D08 index disagreement");
                ++indexed;
            }
        }
    }
    require(indexed==rows.size, "D08 index coverage");
}

std::optional<Id> Result::lookup(Value key, bool signal) const {
    auto signals = meta().get("signals");
    auto at = [&](Id i) { return signal ? signals.key(i) : instance(ordered(i)); };
    Id i = find_key(signal ? signals.size() : keys(), at, key);
    if (i==columns::NO_ID) return std::nullopt;
    return signal ? i : ordered(i);
}

std::vector<Id> Result::positions(Id index) const {
    auto starts = root_[Column::begin], rows = root_[Column::positions];
    std::vector<Id> result;
    auto first=starts[index], end=starts[index+1];
    if (end-first>4096) store_->limits().check("D08.positions",product(end-first,sizeof(Id)));
    result.reserve(end-first);
    for (Id i=first; i<end; ++i) result.push_back(rows[i]);
    return result;
}

std::vector<Id> Result::select(Kind kind, std::optional<Id> index) const {
    std::vector<Id> result;
    if (index) {
        auto starts=root_[Column::begin], rows=root_[Column::positions];
        std::optional<Block> p;
        for (Id i=starts[*index]; i<starts[*index+1]; ++i) {
            auto ordinal = rows[i];
            if (!p || p->number()!=ordinal/page_size+1) {
                p.reset();
                p.emplace(page(ordinal/page_size));
            }
            if ((*p)[Column::kind][ordinal%page_size]==Id(kind)) result.push_back(ordinal);
        }
    } else visit(kind,[&](const Block& p, Id i) { result.push_back((p.number()-1)*page_size+i); });
    return result;
}

std::vector<Id> Result::timeline(Id start, Id end, std::optional<Id> rank) const {
    require(start<=end && end<=meta().get("time_ns").number(), "window outside journal");
    std::vector<Id> result;
    for (Id number=0; number<store_->pages(); ++number) {
        auto p = page(number);
        for (Id i=0; i<p.rows(); ++i) {
            if (rank) {
                auto key = owner(p,i);
                if (!key || key.get("instruction").get("rank").number()!=*rank) continue;
            }
            auto time=p[Column::time_ns][i];
            bool visible = start<=time && time<=end;
            if (p[Column::kind][i]==Id(Kind::interval)) {
                auto part = p.detail(i).get("part");
                Id a=part.get("start_ns").number(), b=part.get("end_ns").number();
                visible = a==b ? start<=a && a<=end : std::max(start,a)<std::min(end,b);
            }
            if (visible) result.push_back(number*page_size+i);
        }
    }
    return result;
}

std::map<Id,Exposure> Result::overlap(Id start, Id end) const {
    require(start<=end && end<=meta().get("time_ns").number(), "window outside journal");
    using Labels = std::vector<std::string>;
    struct Edge {
        Id time, owner;
        const Labels* labels;
        bool entering;
    };
    std::map<Id,Labels> tags;
    std::map<Id,std::vector<Edge>> edges;
    auto budget = store_->limits();
    auto activity = facts().get("activity");
    visit(Kind::interval,[&](const Block& p, Id i) {
        auto detail=p.detail(i), part=detail.get("part");
        Id a=std::max(start,part.get("start_ns").number());
        Id b=std::min(end,part.get("end_ns").number());
        if (a>=b || number(part.get("speed"))==0) return;
        auto index=p[Column::instance][i]-1;
        auto rank=instance(index).get("instruction").get("rank").number();
        string_view phase=detail.get("phase").text();
        static constexpr string_view separate[]{"save","restore","wait","record","launch","tail"};
        const Labels* labels;
        if (auto it=std::ranges::find(separate,phase); it!=std::end(separate)) {
            auto key=columns::NO_ID-(it-std::begin(separate));
            labels=&tags.try_emplace(key,1,std::string(phase)).first->second;
        } else {
            require(index<activity.size(), "D08 missing activity");
            auto value=activity.item(index);
            require(value.tag()==Tag::tuple, "D08 activity descriptor");
            auto [pos,inserted]=tags.try_emplace(value.id);
            if (inserted)
                for (Id k=0; k<value.size(); ++k) pos->second.emplace_back(value.item(k).text());
            labels=&pos->second;
        }
        if (labels->empty()) return;
        auto& events = edges[rank];
        columns::make_room(events,budget,"D08.overlap",2);
        events.push_back({a,index,labels,true});
        events.push_back({b,index,labels,false});
    });
    std::map<Id,Exposure> result;
    for (auto& [rank,events] : edges) {
        std::ranges::sort(events,{},&Edge::time);
        auto& result_rank=result[rank];
        std::map<std::string,std::map<Id,Id>> active;
        Id last=start;
        for (const auto& e : events) {
            auto duration=e.time-last;
            last=e.time;
            if (duration && !active.empty()) {
                Labels labels;
                for (auto& [label,owners] : active) labels.push_back(label);
                result_rank.partition[labels]+=duration;
                if (active.contains("comm") && active.contains("compute")) {
                    auto& comm=active.at("comm");
                    auto& compute=active.at("compute");
                    if (comm.size()>1 || compute.size()>1 || comm.begin()->first!=compute.begin()->first)
                        result_rank.crossed+=duration;
                    for (auto [id,count] : comm) if (compute.contains(id)) {
                        result_rank.fused+=duration;
                        break;
                    }
                }
            }
            for (const auto& tag : *e.labels) {
                auto& owners=active[tag];
                if (e.entering) ++owners[e.owner];
                else if (--owners.at(e.owner)==0) {
                    owners.erase(e.owner);
                    if (owners.empty()) active.erase(tag);
                }
            }
        }
    }
    return result;
}

}  // namespace costmodel::records
