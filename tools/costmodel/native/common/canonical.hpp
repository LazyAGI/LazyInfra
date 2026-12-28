#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/sha.h>
#endif

#include "common/value.hpp"

namespace costmodel::canonical {

using std::string_view;

// Entries live for one page and are never removed within that page. A
// collision is common for long-lived IDs spaced at multiples of the table
// size. Try a bounded number of alternate slots before replacing the first.
template<class Accept>
size_t page_slot(columns::Id key, size_t size, Accept accept) {
    auto first=key%size;
    if (accept(first)) return first;
    auto hash=key;
    for (int i=1; i<8; ++i) {
        hash=hash*0x9e3779b97f4a7c15ULL+1;
        auto next=(hash>>32)%size;
        if (accept(next)) return next;
    }
    return first;
}
// The dictionary interns child IDs without rewriting earlier values. Keep
// only the prior value ID, never a span into a growing draft. Offsets cover
// whole items so the wire grammar and separator bytes remain unchanged.
class WireRange {
    columns::Value previous_;
    std::span<std::byte> bytes_, ends_, next_;

    // Offsets can be unaligned in the byte view of the borrowed entries.
    uint32_t end(size_t i) const {
        uint32_t result;
        std::memcpy(&result,ends_.data()+i*sizeof(result),sizeof(result));
        return result;
    }
    void save(size_t i, uint32_t value) {
        std::memcpy(next_.data()+i*sizeof(value),&value,sizeof(value));
    }
    const char* data() const { return reinterpret_cast<const char*>(bytes_.data()); }

public:
    columns::Value current;

    void borrow(std::span<std::byte>& space, size_t items, size_t width) {
        bytes_=space.first(items*width);
        ends_=space.subspan(bytes_.size(),items*sizeof(uint32_t));
        next_=space.subspan(bytes_.size()+ends_.size(),ends_.size());
        space=space.subspan(bytes_.size()+2*ends_.size());
    }

    // A wide table still benefits on the leading rows. Return the number
    // written so the ordinary encoder can continue from that boundary.
    template<class Emit>
    size_t write(std::string& out, columns::Value value, Emit emit) {
        if (value!=current) return 0;
        const size_t width=value.tag()==columns::Tag::tuple ? 1 : 2;
        auto children=[&](columns::Value source) {
            auto ids=source.draft_children();
            return ids.first(std::min(ids.size(),width*(ends_.size()/sizeof(uint32_t))));
        };
        auto ids=children(value);
        if (ids.empty()) return 0;
        auto previous=children(previous_);
        auto n=ids.size()/width, old=previous.size()/width;
        if (value==previous_) {
            out.append(data(),end(n-1));
            return n;
        }
        size_t first=0, suffix=0;
        if (previous_.tag()==value.tag()) {
            auto prefix=std::mismatch(ids.begin(),ids.end(),previous.begin(),previous.end());
            first=(prefix.first-ids.begin())/width;
            auto limit=(std::min(n,old)-first)*width;
            auto tail=std::mismatch(ids.rbegin(),ids.rbegin()+limit,previous.rbegin());
            suffix=(tail.first-ids.rbegin())/width;
        }
        auto start=out.size();
        if (first) {
            out.append(data(),end(first-1));
            std::memcpy(next_.data(),ends_.data(),first*sizeof(uint32_t));
        }
        for (size_t i=first;i<n-suffix;++i) {
            if (i) out.push_back(',');
            emit(i);
            save(i,uint32_t(out.size()-start));
        }
        if (suffix) {
            if (n>suffix) out.push_back(',');
            auto begin=old>suffix ? end(old-suffix-1)+1 : 0;
            auto position=out.size()-start;
            out.append(data()+begin,end(old-1)-begin);
            for (size_t i=0;i<suffix;++i)
                save(n-suffix+i,uint32_t(position+end(old-suffix+i)-begin));
        }
        auto length=out.size()-start;
        if (length<=bytes_.size()) {
            std::memcpy(bytes_.data(),out.data()+start,length);
            previous_=value;
            std::swap(ends_,next_);
        }
        return n;
    }
};

// A reference spelling depends on the D01 reference set and the owner's
// dictionary. Writers retain this bounded cache for one draft page only.
class ReferenceCache {
    struct Entry {
        columns::Id key = columns::NO_ID;
        std::array<char,64> digest;
    };
    const columns::Values* owner_;
    std::vector<Entry> entries_;
    size_t active_;
    columns::Value device_, domain_;
    bool mixed_=false;

public:
    std::array<WireRange,3> ranges;
    const std::span<const string_view> types;
    ReferenceCache(columns::Budget& budget, const columns::Values* owner, size_t slots,
                   std::span<const string_view> names) : owner_(owner), types(names) {
        columns::require(owner && slots,"D01 dictionary cache");
        auto allocation = budget.allocate("D08.references", columns::product(slots,sizeof(Entry)));
        entries_.resize(slots);
        active_=slots;
    }

    void observe(columns::Value snapshot) {
        if (mixed_ || !snapshot) return;
        auto device=snapshot.get("device"), domain=snapshot.get("domain");
        if (!device_) {
            device_=device;
            domain_=domain;
            return;
        }
        if (device!=device_ || domain!=domain_) {
            // Alternating devices benefit from the full reference table.
            // Discard byte views and restore every borrowed entry first.
            mixed_=true;
            ranges={};
            std::fill(entries_.begin()+active_,entries_.end(),Entry{});
            active_=entries_.size();
            return;
        }
        if (active_==entries_.size()) {
            // Borrow the tail only after observing locality. The page owns
            // this fixed allocation until flush. Lookups use the prefix only.
            constexpr size_t per_row=152+98+75+6*sizeof(uint32_t);
            constexpr size_t slots_per_row=8;
            static_assert(per_row<slots_per_row*sizeof(Entry));
            static_assert(std::is_trivially_copyable_v<Entry>);
            auto rows=active_/slots_per_row;
            active_-=(rows*per_row+sizeof(Entry)-1)/sizeof(Entry);
            auto space=std::as_writable_bytes(std::span(entries_).subspan(active_));
            ranges[0].borrow(space,rows,152);
            ranges[1].borrow(space,rows,98);
            ranges[2].borrow(space,rows,75);
        }
        ranges[0].current=snapshot.get("blocks");
        ranges[1].current=snapshot.get("segments");
        ranges[2].current=snapshot.get("delayed");
    }
    string_view lookup(columns::Value value) const {
        if (value.store!=owner_) return {};
        const auto& entry=entries_[value.id%active_];
        if (entry.key!=value.id) return {};
        return {entry.digest.data(),entry.digest.size()};
    }
    void remember(columns::Value value, string_view digest) {
        if (value.store!=owner_) return;
        auto& entry=entries_[value.id%active_];
        columns::require(digest.size()==entry.digest.size(),"D01 reference width");
        entry.key=value.id;
        std::copy(digest.begin(),digest.end(),entry.digest.begin());
    }
};

struct References {
    std::span<const string_view> types;
    ReferenceCache* cache = nullptr;
    References() = default;
    template<class Range> requires std::is_convertible_v<const Range&,std::span<const string_view>>
    References(const Range& names) : types(names) {}
    explicit References(ReferenceCache& owner) : types(owner.types), cache(&owner) {}
};

// Snapshotting a context leaves the incremental writer usable after a checkpoint.
class Sha256 {
#ifdef __APPLE__
    CC_SHA256_CTX state_;
#else
    SHA256_CTX state_;
#endif
public:
    Sha256() {
#ifdef __APPLE__
        CC_SHA256_Init(&state_);
#else
        SHA256_Init(&state_);
#endif
    }
    void update(string_view bytes) {
#ifdef __APPLE__
        while (!bytes.empty()) {
            auto size = std::min<size_t>(bytes.size(), UINT32_MAX);
            CC_SHA256_Update(&state_, bytes.data(), size);
            bytes.remove_prefix(size);
        }
#else
        SHA256_Update(&state_, bytes.data(), bytes.size());
#endif
    }
    std::string bytes() const {
        auto copy = state_;
        unsigned char hash[32];
#ifdef __APPLE__
        CC_SHA256_Final(hash, &copy);
#else
        SHA256_Final(hash, &copy);
#endif
        return {reinterpret_cast<const char*>(hash), sizeof(hash)};
    }
    std::string hex() const {
        constexpr char digits[] = "0123456789abcdef";
        std::string result;
        result.reserve(64);
        for (unsigned char byte : bytes()) {
            result.push_back(digits[byte >> 4]);
            result.push_back(digits[byte & 15]);
        }
        return result;
    }
};

// Reference hashes consume many short tokens. Batch their original bytes
// without materializing a string proportional to the size of the record.
class ReferenceDigest {
    Sha256 digest_;
    std::array<char,512> bytes_;
    size_t used_=0;
public:
    void update(string_view token) {
        if (token.size()>bytes_.size()-used_) {
            digest_.update({bytes_.data(),used_});
            used_=0;
            if (token.size()>=bytes_.size()) {
                digest_.update(token);
                return;
            }
        }
        std::copy(token.begin(),token.end(),bytes_.data()+used_);
        used_+=token.size();
    }
    std::string hex() {
        digest_.update({bytes_.data(),used_});
        return digest_.hex();
    }
};

struct Text {
    std::string data;
    void update(string_view bytes) { data.append(bytes); }
};

template<class Sink>
void write_quote(Sink& out, string_view text) {
    constexpr char digits[] = "0123456789abcdef";
    out.update("\"");
    size_t first = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        unsigned char ch = text[i];
        if (ch >= 32 && ch != '"' && ch != '\\') continue;
        out.update(text.substr(first, i-first));
        switch (ch) {
            case '"': out.update("\\\""); break;
            case '\\': out.update("\\\\"); break;
            case '\b': out.update("\\b"); break;
            case '\f': out.update("\\f"); break;
            case '\n': out.update("\\n"); break;
            case '\r': out.update("\\r"); break;
            case '\t': out.update("\\t"); break;
            default: {
                char escape[] = {'\\', 'u', '0', '0', digits[ch >> 4], digits[ch & 15]};
                out.update({escape, sizeof(escape)});
            }
        }
        first = i+1;
    }
    out.update(text.substr(first));
    out.update("\"");
}

template<class Sink>
void write_base64(Sink& out, string_view input) {
    constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::array<char, 1024> block;
    size_t used = 0;
    for (size_t i = 0; i < input.size(); i += 3) {
        unsigned bits = static_cast<unsigned char>(input[i]) << 16;
        if (i+1 < input.size()) bits |= static_cast<unsigned char>(input[i+1]) << 8;
        if (i+2 < input.size()) bits |= static_cast<unsigned char>(input[i+2]);
        block[used++] = alphabet[bits >> 18];
        block[used++] = alphabet[(bits >> 12) & 63];
        block[used++] = i+1 < input.size() ? alphabet[(bits >> 6) & 63] : '=';
        block[used++] = i+2 < input.size() ? alphabet[bits & 63] : '=';
        if (used == block.size()) {
            out.update({block.data(), used});
            used = 0;
        }
    }
    if (used) out.update({block.data(), used});
}

constexpr string_view prefix = "[\"D01.v1\",";
constexpr string_view ref_prefix = "[\"ref\",\"";

// Fields retain declaration order. Map keys are sorted by the producer using
// the contracts.sort_key order, never by their encoded bytes.
template<class Sink, class V>
void write(Sink& out, const V& value, References refs = {}, bool intern = true) {
    using columns::Tag;
    auto tag = value.tag();
    switch (tag) {
        case Tag::missing: throw std::invalid_argument("missing D01 value");
        case Tag::null: out.update("null"); return;
        case Tag::integer: case Tag::boolean: case Tag::floating:
            out.update(value.text());
            return;
        case Tag::text: write_quote(out, value.text()); return;
        case Tag::bytes:
            out.update("[\"bytes\",\"");
            write_base64(out, value.text());
            out.update("\"]");
            return;
        case Tag::rational:
            out.update("[\"rational\",");
            out.update(value.item(0).text());
            out.update(",");
            out.update(value.item(1).text());
            out.update("]");
            return;
        case Tag::tuple: out.update("[\"list\",["); break;
        case Tag::map: out.update("[\"map\",["); break;
        case Tag::record:
            if constexpr (requires { out.replay(value); }) {
                if (intern && refs.types.empty() && out.replay(value)) return;
            }
            if (intern && std::ranges::find(refs.types, value.text()) != refs.types.end()) {
                if constexpr (std::is_same_v<V,columns::Value>) {
                    if (refs.cache) {
                        if (auto hit=refs.cache->lookup(value); !hit.empty()) {
                            out.update(ref_prefix);
                            out.update(hit);
                            out.update("\"]");
                            return;
                        }
                    }
                }
                ReferenceDigest hash;
                hash.update(prefix);
                write(hash, value, refs, false);
                hash.update("]");
                out.update(ref_prefix);
                auto digest=hash.hex();
                if constexpr (std::is_same_v<V,columns::Value>) {
                    if (refs.cache) refs.cache->remember(value,digest);
                }
                out.update(digest);
                out.update("\"]");
                return;
            }
            out.update("[\"record\",");
            write_quote(out, value.text());
            out.update(",[");
            break;
        default: throw std::invalid_argument("unknown D01 type");
    }
    auto item = [&](columns::Id i) {
        if (tag != Tag::tuple) {
            out.update("[");
            write(out, value.key(i), refs);
            out.update(",");
        }
        write(out, value.item(i), refs);
        if (tag != Tag::tuple) out.update("]");
    };
    columns::Id start=0;
    if constexpr (std::is_same_v<Sink,Text> && std::is_same_v<V,columns::Value>) {
        if (refs.cache && tag!=Tag::record) {
            for (auto& rows : refs.cache->ranges) {
                start=rows.write(out.data,value,item);
                if (start) break;
            }
        }
    }
    for (columns::Id i=start; i<value.size(); ++i) {
        if (i) out.update(",");
        item(i);
    }
    out.update("]]");
}

template<class V> std::string encode(const V& value, References refs = {}) {
    Text out;
    out.update(prefix);
    write(out, value, refs);
    out.update("]");
    return std::move(out.data);
}

template<class V> std::string digest(const V& value, References refs = {}) {
    Sha256 hash;
    hash.update(prefix);
    write(hash, value, refs);
    hash.update("]");
    return hash.hex();
}

}  // namespace costmodel::canonical
