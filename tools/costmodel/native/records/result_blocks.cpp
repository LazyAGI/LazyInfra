#include <cerrno>
#include <sys/mman.h>
#include <unistd.h>
#include <system_error>

#include "records/result_blocks.hpp"

namespace costmodel::records {
namespace {

constexpr string_view magic = "D08LE002";
constexpr Id header_size = 40, descriptor_size = 64;
static_assert(std::endian::native == std::endian::little);

Id aligned(Id bytes) { return add(bytes,7) & ~Id(7); }

std::string checksum(string_view data) {
    canonical::Sha256 hash;
    hash.update(data);
    return hash.bytes();
}

Id word(string_view data, Id at) {
    require(add(at, 8) <= data.size(), "D08 truncated word");
    Id result;
    std::memcpy(&result, data.data()+at, 8);
    return result;
}

void io_failure(const char* point) {
    throw std::system_error(errno, std::generic_category(), point);
}

}  // namespace

Store::Store(Budget budget, bool mapped) : budget_(budget) {
    if (mapped) {
        auto file=std::tmpfile();
        if (!file) io_failure("D08 temporary file");
        stream_.reset(file,fclose);
    }
    std::lock_guard lock(columns::host().gate);
    columns::host().caches.insert(&cached_.owner);
}

Store::~Store() {
    std::lock_guard lock(columns::host().gate);
    columns::host().caches.erase(&cached_.owner);
}

void Store::append(Id number, BlockBytes data) {
    require(number == entries_.size() || (!number && !entries_[0].length), "D08 block order");
    if (stream_) {
        append_chunk(number,{data.data(),data.size()});
        return;
    }
    auto bytes = std::make_shared<const BlockBytes>(std::move(data));
    Entry entry{{bytes,{bytes->data(),bytes->size()}},written_,bytes->size()};
    if (number) {
        columns::make_room(entries_,budget_,"D08.directory");
        entries_.push_back(std::move(entry));
    } else entries_[0] = std::move(entry);
    written_ = add(written_,bytes->size());
}

void Store::append_chunk(Id number, string_view data) {
    require(stream_ && !data.empty(), "D08 empty chunk");
    if (number == entries_.size()) {
        columns::make_room(entries_,budget_,"D08.directory");
        entries_.push_back(Entry{{},written_,0});
    }
    auto& entry = entries_.at(number);
    if (!entry.length) entry.offset=written_;
    require(add(entry.offset,entry.length)==written_, "D08 noncontiguous block");
    auto end = add(written_,data.size());
    require(end <= std::numeric_limits<off_t>::max(), "D08 file range");
    size_t sent = 0;
    while (sent < data.size()) {
        auto n = pwrite(fileno(stream_.get()), data.data()+sent, data.size()-sent, written_+sent);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) io_failure("D08 write");
        sent += n;
    }
    entry.length += data.size();
    written_ = end;
}

// Share only the sealed, unlinked file. The mapping window, its budget and
// any outstanding borrowers belong to one reader, never to the archive.
std::shared_ptr<Store> Store::reader(Budget budget) const {
    auto bytes = product(entries_.size(),sizeof(Entry));
    auto allocation = budget.allocate("D08.archive",bytes);
    auto output = std::make_shared<Store>(budget,!stream_);
    if (stream_) {
        output->stream_ = stream_;
        output->entries_ = entries_;
        output->written_ = written_;
    } else {
        output->entries_.resize(entries_.size());
        columns::touch_pages(output->entries_.data(),bytes,0,true);
        allocation.unlock();
        for (Id i=0; i<entries_.size(); ++i)
            output->append_chunk(i,entries_[i].memory.data);
    }
    return output;
}

Blob Store::get(Id number, Budget* requested) const {
    const auto& entry = entries_.at(number);
    require(entry.length, "D08 missing block");
    auto& host = columns::host();
    std::lock_guard guard(host.gate);
    auto policy = requested ? *requested : budget_;
    policy.check("D08.read");
    if (!stream_) return entry.memory;
    if (!number) {
        if (auto owner=root_owner_.lock()) return {std::move(owner),root_data_};
    }
    if (cached_.owner && cached_id_ == number) return cached_;
    cached_id_ = columns::NO_ID;
    cached_ = {};
    auto page = sysconf(_SC_PAGESIZE);
    require(page > 0, "D08 OS page size");
    Id adjustment = entry.offset % page, length = add(entry.length, adjustment);
    auto charge = product(add(length,page-1)/page,page);
    policy.check("D08.map",charge);
    auto data = mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fileno(stream_.get()),entry.offset-adjustment);
    if (data == MAP_FAILED) {
        if (errno == ENOMEM) throw std::bad_alloc();
        io_failure("D08 mmap");
    }
    // The shared gate covers mmap and first touch. A borrowed window stays
    // registered even after the store and its one-entry read cache are gone.
    auto ledger = accounting_;
    ledger->mapped += charge;
    ledger->pending += charge;
    ledger->peak = std::max(ledger->peak,ledger->mapped.load());
    auto raw = static_cast<volatile const char*>(data);
    for (Id i=0; i<length; i+=page) (void)raw[i];
    ledger->pending -= charge;
    std::shared_ptr<void> owner(data, [length,ledger,charge](void* p) {
        auto& host = columns::host();
        std::lock_guard guard(host.gate);
        if (host.windows.erase(reinterpret_cast<uintptr_t>(p))) host.mapped -= charge;
        munmap(p,length);
        ledger->mapped -= charge;
    });
    host.windows.emplace(reinterpret_cast<uintptr_t>(data), charge);
    host.mapped += charge;
    policy.check("D08.window");
    cached_ = {owner,{static_cast<const char*>(data)+adjustment,entry.length}};
    if (!number) {
        root_owner_=owner;
        root_data_=cached_.data;
    }
    cached_id_ = number;
    ++reads_;
    read_bytes_ = add(read_bytes_,entry.length);
    return cached_;
}

void Store::evict() const {
    std::lock_guard guard(columns::host().gate);
    cached_id_ = columns::NO_ID;
    cached_ = {};
}

std::map<std::string,Id> Store::metrics() const {
    std::lock_guard guard(columns::host().gate);
    return {{"written_pages",pages()}, {"written_bytes",written_}, {"mapped",bool(stream_)},
            {"read_pages",reads_}, {"read_bytes",read_bytes_},
            {"directory_bytes",entries_.capacity()*sizeof(Entry)},
            {"mapped_bytes",accounting_->mapped.load()}, {"pending_bytes",accounting_->pending.load()},
            {"peak_mapped",accounting_->peak}};
}

void dictionary(Layout& fields, const Values& values) {
    Id i=0;
    values.layout([&](string_view name, const Dense& column) {
        require(name == column_names[i], "D08 dictionary column");
        fields[i++] = column.view();
    });
}

// A long table is a persistent array of short child-ID fragments. Immutable
// block records already share dictionary IDs; a changed table stores new
// fragments only. Readers follow two offsets and never replay earlier events.
struct Fragments {
    Dense tag, start, child, data;

    void compact(Budget& budget, Layout& layout) {
        auto starts=layout[Column::start], tags=layout[Column::tag], links=layout[Column::child];
        Id groups=0;
        for (Id i=0; i<tags.size; ++i)
            if (starts[i+1]-starts[i]>=fragment_size) ++groups;
        if (groups<2) return;
        // Each of the four scratch buffers can require its own rounded mapping.
        auto tags_bytes=columns::storage_bytes(product(add(tags.size,1),sizeof(Id)));
        auto links_bytes=columns::storage_bytes(product(links.size,sizeof(Id)));
        columns::Promise allocation("D08.fragments", product(add(tags_bytes,links_bytes),2), budget);
        columns::Storage<Id> types, offsets, children, fragments;
        columns::IndexMemory memory(budget, "D08.fragments");
        std::pmr::unordered_map<string_view,Id> unique(&memory);
        types.reserve(tags.size);
        offsets.reserve(tags.size+1);
        offsets.push_back(0);
        children.reserve(links.size);
        fragments.reserve(links.size);
        for (Id i=0; i<tags.size; ++i) {
            Id first=starts[i], length=starts[i+1]-first;
            if (length<fragment_size) {
                types.push_back(tags[i]);
                for (Id j=0; j<length; ++j) children.push_back(links[first+j]);
            } else {
                types.push_back(tags[i]|paged_flag);
                children.push_back(length);
                for (Id j=0; j<length; j+=fragment_size) {
                    Id n=std::min(fragment_size,length-j);
                    string_view key(reinterpret_cast<const char*>(links.data+(first+j)*links.width),
                                    n*links.width);
                    auto [it,inserted]=unique.try_emplace(key,fragments.size());
                    children.push_back(it->second);
                    if (inserted)
                        for (Id k=0; k<n; ++k) fragments.push_back(links[first+j+k]);
                }
            }
            offsets.push_back(children.size());
        }
        auto previous=links.size*links.width+starts.size*starts.width;
        if (children.size()+fragments.size()>=links.size) return;
        allocation.close();
        child=Dense(budget,Input(children));
        data=Dense(budget,Input(fragments));
        start=Dense(budget,Input(offsets));
        if (child.bytes()+data.bytes()+start.bytes()+descriptor_size>=previous) {
            *this = {};
            return;
        }
        tag=Dense(budget,Input(types));
        layout[Column::tag]=tag.view();
        layout[Column::start]=start.view();
        layout[Column::child]=child.view();
        layout[Column::fragments]=data.view();
    }
};

BlockBytes pack(Budget& budget, Id number, Id rows, Layout fields) {
    Fragments fragments;
    if (number) {
        try {
            fragments.compact(budget,fields);
        } catch (const columns::MemoryLimit&) {
            // Fragment compression is optional. Reserve the direct DAG instead.
            fragments = {};
        }
    }
    Id count=0, total=header_size;
    for (auto field : fields) if (field.data || field.size) {
        ++count;
        total = add(total,add(descriptor_size,aligned(product(field.size,field.width))));
    }
    auto capacity = add(total,32);
    BlockBytes out;
    {
        auto allocation = budget.allocate("D08.pack", columns::storage_bytes(capacity));
        out.resize(capacity);
    }
    Id at = 0;
    auto write = [&](string_view bytes) {
        require(at <= capacity && bytes.size() <= capacity-at, "D08 block size");
        if (!bytes.empty()) std::memcpy(out.data()+at,bytes.data(),bytes.size());
        at += bytes.size();
    };
    write(magic);
    auto put = [&](Id n) { write({reinterpret_cast<const char*>(&n),8}); };
    put(number);
    put(rows);
    put(count);
    put(header_size);
    Id offset = add(header_size, product(descriptor_size,count));
    for (Id i=0; i<fields.size(); ++i) {
        auto f = fields[i];
        if (!f.data && !f.size) continue;
        Id size = product(f.size,f.width);
        put(i);
        put(f.width);
        put(f.size);
        put(offset);
        write(checksum({reinterpret_cast<const char*>(f.data),size}));
        offset = add(offset,aligned(size));
    }
    for (auto field : fields) if (field.size) {
        write({reinterpret_cast<const char*>(field.data), field.size*field.width});
        at = aligned(at);
    }
    require(at == total, "D08 pack size");
    write(checksum({out.data(),total}));
    return out;
}

Block::Block(Blob block, Id number, bool verify) : block_(std::move(block)), number_(number) {
    auto data = block_.data;
    require(data.size() >= header_size+32 && data.starts_with(magic) &&
            word(data,8)==number && word(data,32)==header_size, "D08 block header");
    rows_ = word(data,16);
    Id count = word(data,24);
    require(count <= Column::count, "D08 directory size");
    Id offset = header_size+count*descriptor_size;
    Id last = 0;
    for (Id i=0; i<count; ++i) {
        auto at = header_size+i*descriptor_size;
        Id id=word(data,at), width=word(data,at+8), size=word(data,at+16);
        require(id < Column::count && (!i || id>last) && width<=8 && std::has_single_bit(width),
                "D08 column type");
        require(word(data,at+24)==offset, "D08 directory offset");
        Id length = product(size,width);
        require(add(offset,length)<=data.size()-32, "D08 truncated column");
        auto view = data.substr(offset,length);
        if (verify) require(checksum(view) == data.substr(at+32,32), "D08 column checksum");
        fields_[id] = Input(std::as_bytes(std::span(view)),width);
        last = id;
        offset = add(offset,aligned(length));
    }
    require(offset == data.size()-32, "D08 block size");
    if (verify) {
        require(checksum(data.substr(0,offset)) == data.substr(offset), "D08 block checksum");
        validate();
    }
}

Ref Block::at(Id i) const {
    require(i<fields_[Column::tag].size, "D08 value reference");
    return {this,i};
}

Ref Block::detail(Id row) const {
    auto code = fields_[Column::kind][row];
    auto first = fields_[Column::base][code];
    auto index = add(first,fields_[Column::slot][row]);
    return at(fields_[Column::payload][index]);
}

Ref Block::root(Id i) const { return at(fields_[Column::roots][i]); }

void Block::validate() const {
    auto n = fields_[Column::tag].size;
    auto offsets = fields_[Column::offset], starts = fields_[Column::start];
    auto children = fields_[Column::child];
    require(n && offsets.size == n+1 && starts.size == n+1 &&
            !offsets[0] && !starts[0] && fields_[Column::bytes].width == 1 &&
            offsets[n] == fields_[Column::bytes].size && starts[n] == children.size,
            "D08 value columns");
    for (Id i=0; i<n; ++i) {
        auto value = at(i);
        require(fields_[Column::tag].width==1 && value.tag()>Tag::missing && value.tag()<=Tag::record,
                "D08 value type");
        require(offsets[i] <= offsets[i+1] && starts[i] <= starts[i+1], "D08 value offset");
        auto count = starts[i+1]-starts[i];
        if (value.paged()) {
            auto length = children[starts[i]];
            require(length>=fragment_size && count==1+add(length,fragment_size-1)/fragment_size,
                    "D08 fragment count");
            count=length;
        }
        require((value.tag() >= Tag::rational || !count) && (!value.keyed() || !(count%2)) &&
                (value.tag()!=Tag::rational || count==2), "D08 value arity");
        for (Id j=0; j<count; ++j)
            require(value.entry(j).id < i, "D08 child order");
    }
    if (!number_) return;
    require(rows_ && rows_ <= page_size, "D08 page size");
    for (auto c : {Column::time_ns,Column::kind,Column::instance,Column::slot,Column::payload})
        require(fields_[c].size == rows_, "D08 page coverage");
    auto bases = fields_[Column::base];
    require(bases.size == std::size(names)+1 && !bases[0] &&
            bases[std::size(names)] == rows_, "D08 payload order");
    std::array<Id,std::size(names)> next{};
    for (Id i=0; i<rows_; ++i) {
        auto code = fields_[Column::kind][i];
        require(code < std::size(names) && bool(fields_[Column::instance][i]) != global(Kind(code)),
                "D08 instance kind");
        require(next[code]++ == fields_[Column::slot][i] && detail(i).tag() == Tag::map,
                "D08 payload type");
    }
    for (Id code=0; code<next.size(); ++code)
        require(add(bases[code],next[code]) == bases[code+1], "D08 payload range");
}

}  // namespace costmodel::records
