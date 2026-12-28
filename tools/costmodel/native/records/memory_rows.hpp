#pragma once

#include "records/projection_input.hpp"

namespace costmodel::sim::projection {

// One writer page, one input. IDs are local to the page draft. Allocation
// generation alone does not cover owner, delayed references or segment holes.
class MemoryRows {
    template<class T>
    struct Row {
        T source{};
        Id key=NO_ID;
        Id value=NO_ID;
    };

    Budget& budget_;
    std::vector<Row<Block>> blocks_;
    std::vector<Row<SegmentSnapshot>> segments_;
    Id access_space_=0, hole_space_=0;

    template<class T, class F>
    auto get(Builder& builder, Row<T>& row, const T& source, auto children, Id& space, F encode) {
        if (row.key!=NO_ID && row.source==source)
            return std::pair{builder.at(row.key),builder.at(row.value)};
        auto pair=encode();
        auto& src=source.*children;
        std::unique_lock<std::recursive_mutex> allocation;
        auto capacity=(row.source.*children).capacity();
        if (src.size()>capacity) {
            // Share the original 32 items per slot across the table. Sparse
            // rows leave room for long-lived blocks with many readers.
            if (src.size()-capacity>space) return pair;
            try {
                allocation = budget_.allocate("D08.row.children",columns::product(src.size(),sizeof(src.front())));
            } catch (const columns::MemoryLimit&) {
                return pair;
            }
        }
        row.source=source;
        space+=capacity;
        auto reserved=(row.source.*children).capacity();
        if (reserved>space) {
            row=Row<T>{};
            return pair;
        }
        space-=reserved;
        row.key=pair.first.id;
        row.value=pair.second.id;
        return pair;
    }

public:
    MemoryRows(Budget& budget, const MemorySnapshot& snapshot) : budget_(budget) {
        auto count=[](Id n) { return std::min<Id>(n,2048)*2; };
        auto blocks=count(snapshot.blocks.size()), segments=count(snapshot.segments.size());
        auto bytes = add(columns::product(blocks,sizeof(Row<Block>)),
                         columns::product(segments,sizeof(Row<SegmentSnapshot>)));
        auto allocation = budget_.allocate("D08.rows", bytes);
        blocks_.resize(blocks);
        segments_.resize(segments);
        access_space_=blocks*32;
        hole_space_=segments*32;
    }

    template<class F>
    auto block(Builder& b, const Block& source, F encode) {
        if (blocks_.empty()) return encode();
        auto key=source.allocation.generation;
        auto slot=canonical::page_slot(key,blocks_.size(),[&](size_t i) {
            return blocks_[i].key==NO_ID || blocks_[i].source.allocation.generation==key;
        });
        return get(b,blocks_[slot],source,&Block::accesses,access_space_,encode);
    }

    template<class F>
    auto segment(Builder& b, const SegmentSnapshot& source, F encode) {
        if (segments_.empty()) return encode();
        auto slot=canonical::page_slot(source.segment,segments_.size(),[&](size_t i) {
            return segments_[i].key==NO_ID || segments_[i].source.segment==source.segment;
        });
        return get(b,segments_[slot],source,&SegmentSnapshot::free,hole_space_,encode);
    }
};

}  // namespace costmodel::sim::projection
