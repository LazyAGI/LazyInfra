#include <pybind11/stl.h>
#include <cerrno>
#include <system_error>
#include <unistd.h>
#include "records/result.hpp"
#include "bindings/value_io.hpp"

namespace costmodel {
namespace {
using namespace records;
using namespace py::literals;

Buffer whole(Blob blob) {
    return {blob,Input(std::as_bytes(std::span(blob.data)),1)};
}

// A sealed file has no Python callbacks and holds no mapped root between reads.
struct Archive {
    std::shared_ptr<Store> store;
    std::string fingerprint;
};

Archive seal(const Result& result, Id limit, Id pending, Id reserve) {
    return {result.store().reader({limit,pending,reserve}), result.fingerprint()};
}

Archive import_archive(py::iterable blocks, Id limit, Id pending, Id reserve) {
    Budget budget{limit,pending,reserve};
    budget.check("D08.archive");
    auto store = std::make_shared<Store>(budget,true);
    Id number=0;
    for (auto block : blocks) {
        for (auto chunk : py::reinterpret_borrow<py::iterable>(block)) {
            require(py::isinstance<py::bytes>(chunk), "D08 archive byte chunk");
            auto data=py::cast<string_view>(chunk);
            py::gil_scoped_release release;
            store->append_chunk(number,data);
        }
        ++number;
        require(store->pages()+1==number, "D08 missing block");
    }
    py::gil_scoped_release release;
    Result validated(store,true);
    store->evict();
    return {store,validated.fingerprint()};
}

py::buffer_info view(const Buffer& data) {
    auto column = data.column;
    const char* format = column.width==1 ? "B" : column.width==2 ? "H" :
                         column.width==4 ? "I" : "Q";
    return py::buffer_info(const_cast<std::byte*>(column.data),column.width,format,1,
                           {py::ssize_t(column.size)},{py::ssize_t(column.width)},true);
}

Handle reopen(py::iterable blocks, bool mapped, Id limit, Id pending, Id reserve) {
    Budget budget{limit,pending,reserve};
    budget.check("D08.open");
    auto store = std::make_shared<Store>(budget,mapped);
    Id number=0;
    for (auto item : blocks) {
        auto source = py::reinterpret_borrow<py::buffer>(item).request();
        require(source.ndim==1 && source.itemsize==1 && source.strides[0]==1 &&
                source.size>0, "D08 byte buffer");
        columns::Promise allocation("D08.restore", columns::storage_bytes(source.size), budget);
        auto first=static_cast<const char*>(source.ptr);
        BlockBytes data(first,first+source.size);
        allocation.close();
        py::gil_scoped_release release;
        store->append(number++,std::move(data));
    }
    require(number>0, "D08 empty archive");
    py::gil_scoped_release release;
    return std::make_shared<Result>(std::move(store),true);
}

Id find(const Result& result, py::handle key, bool signal) {
    Budget budget;
    ValueBuilder values(budget);
    auto value = ValueWriter(values).write(key);
    auto n = result.lookup(value,signal);
    if (!n) throw py::key_error(py::repr(key).cast<std::string>());
    return *n;
}

py::object read_event(const Result& result, Id index) {
    auto p = result.page(index/page_size);
    Id i=index%page_size;
    auto key = result.owner(p,i);
    auto type = contracts().attr("_RECORDS")["costmodel.run_record.Change"];
    return type(p[Column::time_ns][i],index,names[p[Column::kind][i]],
                key ? read_value(key) : py::none(),read_value(p.detail(i)));
}

// The digest and explicit D01 export use the same stream. The caller owns
// the file descriptor and publishes its temporary file only after success.
class Output {
    canonical::Sha256 hash_;
    int fd_;
    std::array<char, 65536> buffer_;
    size_t used_=0;
    Budget& budget_;

    // Reuse the exact D01 spelling of immutable records on the same sealed
    // page. Generation protects against remapping at a previously used address.
    struct Slice {
        Id generation=0, id=0;
        uint32_t offset=0, size=0;
    };
    std::vector<Slice> index_;
    std::vector<char> text_;
    Id generation_=0;
    size_t end_=0;
    bool disabled_=false;

    void flush() {
        hash_.update({buffer_.data(),used_});
        if (fd_<0) {
            used_=0;
            return;
        }
        size_t sent=0;
        while (sent<used_) {
            auto n=::write(fd_,buffer_.data()+sent,used_-sent);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) throw std::system_error(errno,std::generic_category(),"D01 export");
            sent+=n;
        }
        used_=0;
    }
public:
    Output(int fd, Budget& budget) : fd_(fd), budget_(budget) {}

    void begin_page(const Block&) {
        generation_=add(generation_,1);
        end_=0;
    }

    bool replay(Ref value) {
        if (!value.block->number() || disabled_) return false;
        if (value.text()=="costmodel.memory.MemorySnapshot") {
            if (index_.empty() && add(value.get("blocks").size(),value.get("segments").size())>=16) {
                constexpr size_t count=16384, capacity=2*1024*1024;
                try {
                    auto allocation = budget_.allocate("D09.fragments", count*sizeof(Slice)+capacity);
                    index_.resize(count);
                    text_.resize(capacity);
                } catch (const columns::MemoryLimit&) {
                    disabled_=true;
                }
            }
            return false;
        }
        if (index_.empty()) return false;
        auto& slot=index_[value.id%index_.size()];
        if (slot.generation==generation_ && slot.id==value.id) {
            update({text_.data()+slot.offset,slot.size});
            return true;
        }
        if (end_==text_.size() || std::ranges::find(shared_types,value.text())==std::end(shared_types))
            return false;
        // A bounded capture forwards an oversize record without changing its bytes.
        struct Capture {
            Output& out;
            size_t first;
            bool full=false;
            void update(string_view data) {
                if (!full && data.size()<=out.text_.size()-out.end_) {
                    std::memcpy(out.text_.data()+out.end_,data.data(),data.size());
                    out.end_+=data.size();
                    return;
                }
                if (!full) {
                    out.update({out.text_.data()+first,out.end_-first});
                    full=true;
                    out.end_=out.text_.size();
                }
                out.update(data);
            }
        } capture{*this,end_};
        canonical::write(capture,value);
        if (!capture.full) {
            slot={generation_,value.id,uint32_t(capture.first),uint32_t(end_-capture.first)};
            update({text_.data()+slot.offset,slot.size});
        }
        return true;
    }

    void update(string_view data) {
        while (!data.empty()) {
            auto n=std::min(buffer_.size()-used_,data.size());
            std::memcpy(buffer_.data()+used_,data.data(),n);
            data.remove_prefix(n);
            used_+=n;
            if (used_==buffer_.size()) flush();
        }
    }
    std::string finish() {
        flush();
        return hash_.hex();
    }
};

void wire(Output& out, const py::object& parts) {
    py::gil_scoped_acquire acquire;
    for (auto part : parts) out.update(py::cast<string_view>(part));
}

std::string evaluation(Value meta, const std::vector<Handle>& records, bool summary,
                       const py::object& schedule, const py::object& work, int fd, Budget& budget) {
    require(meta.tag()==Tag::record && meta.text()=="costmodel.evaluation.Evaluation" &&
            meta.get("records").tag()==Tag::tuple && !meta.get("records").size(), "D09 envelope");
    Output out(fd,budget);
    out.update(canonical::prefix);
    if (summary) {
        out.update("[\"list\",[");
        for (auto name : {"schema","plan","source","status","reasons","reference","work","capacity",
                          "metrics","windows","steps","overlap"}) {
            if (string_view(name)=="work" && !work.is_none()) wire(out,work);
            else canonical::write(out,meta.get(name));
            out.update(",");
        }
        out.update("[\"list\",[");
        for (Id i=0; i<records.size(); ++i) {
            if (i) out.update(",");
            canonical::write_quote(out,records[i]->fingerprint());
        }
        out.update("]]]]]");
    } else {
        out.update("[\"record\",\"costmodel.evaluation.Evaluation\",[");
        for (Id i=0; i<meta.size(); ++i) {
            if (i) out.update(",");
            out.update("[");
            canonical::write(out,meta.key(i));
            out.update(",");
            if (meta.key(i).text() == "records") {
                out.update("[\"list\",[");
                for (Id j=0; j<records.size(); ++j) {
                    if (j) out.update(",");
                    records[j]->write(out);
                }
                out.update("]]");
            } else if (meta.key(i).text()=="schedule" && !schedule.is_none()) {
                // Ordinary queues already know how to stream sealed keys in
                // bounded batches. Never ask ValueWriter to expand their rows.
                wire(out,schedule);
            } else if (meta.key(i).text()=="work" && !work.is_none()) {
                wire(out,work);
            } else canonical::write(out,meta.item(i));
            out.update("]");
        }
        out.update("]]]");
    }
    return out.finish();
}

}  // namespace

void bind_records(py::module_& module) {
    py::register_local_exception<std::system_error>(module,"ArchiveError",PyExc_OSError);
    py::class_<Archive>(module,"ResultArchive")
        .def_readonly("fingerprint",&Archive::fingerprint)
        .def_property_readonly("pages",[](const Archive& a) { return a.store->pages(); })
        .def("open",[](const Archive& a, Id limit, Id pending, Id reserve) {
            return std::make_shared<Result>(a.store->reader({limit,pending,reserve}),a.fingerprint);
        },"limit"_a,"pending"_a,"reserve"_a,py::call_guard<py::gil_scoped_release>());
    module.def("archive_result",&seal,"result"_a,"limit"_a,"pending"_a,"reserve"_a,
               py::call_guard<py::gil_scoped_release>());
    module.def("import_archive",&import_archive,"blocks"_a,"limit"_a,"pending"_a,"reserve"_a);
    py::class_<Buffer>(module,"ResultBuffer",py::buffer_protocol()).def_buffer(&view);
    auto read = [context=py::object(module.attr("_memory_budget"))](const Result& r, Id n) {
        auto limits = context.attr("get")().cast<py::dict>();
        if (!limits.size()) return r.store().get(n);
        auto budget = r.store().limits();
        budget.limit = std::min(budget.limit, limits["limit"].cast<Id>());
        budget.pending = limits["pending"].cast<Id>();
        budget.reserve = limits["reserve"].cast<Id>();
        return r.store().get(n, &budget);
    };
    py::class_<Result,Handle>(module,"Result")
        .def("__len__",&Result::size)
        .def_property_readonly("fingerprint",&Result::fingerprint)
        .def_property_readonly("pages",[](const Result& r) { return r.store().pages(); })
        .def_property_readonly("metrics",[](const Result& r) { return r.store().metrics(); })
        .def("evict",[](const Result& r) { r.store().evict(); })
        .def_property_readonly("host_budget",[](const Result& r) {
            auto b = r.store().limits();
            return py::dict("limit"_a=b.limit,"reserve"_a=b.reserve,"pending"_a=b.pending);
        })
        .def("block",[read](const Result& r, Id n) { return whole(read(r,n)); })
        .def("column",[read](const Result& r, Id n, string_view name) {
            auto it=std::ranges::find(column_names,name);
            require(it!=std::end(column_names), "D08 unknown column");
            auto column=records::Column(it-std::begin(column_names));
            auto block=Block(read(r,n),n);
            return block.buffer(column);
        })
        .def("field",[](const Result& r, string_view name) { return read_value(r.meta().get(name)); })
        .def("facts",[](const Result& r) { return read_value(r.facts().get("observations")); })
        .def("digests",[](const Result& r) {
            return py::make_tuple(read_value(r.facts().get("change_hashes")),
                                  read_value(r.facts().get("signal_hashes")));
        })
        .def("length",[](const Result& r, bool signal) {
            return signal ? r.meta().get("signals").size() : r.keys();
        })
        .def("key",[](const Result& r, bool signal, Id i) {
            return read_value(signal ? r.meta().get("signals").key(i) : r.instance(r.ordered(i)));
        })
        .def("get",[](const Result& r, bool signal, py::handle key) -> py::object {
            auto i = find(r,key,signal);
            if (signal) return read_value(r.meta().get("signals").item(i));
            return py::tuple(py::cast(r.positions(i)));
        })
        .def("select",[](const Result& r, string_view name, py::object key) {
            std::optional<Id> index;
            if (!key.is_none()) index = find(r,key,false);
            py::gil_scoped_release release;
            auto it=std::ranges::find(names,name);
            if (it==std::end(names)) return std::vector<Id>{};
            return r.select(Kind(it-std::begin(names)),index);
        }, "kind"_a, "instance"_a=py::none())
        .def("at",&read_event)
        .def("timeline",&Result::timeline,"start"_a,"end"_a,"rank"_a=py::none(),
             py::call_guard<py::gil_scoped_release>())
        .def("overlap",[](const Result& r, Id start, Id end) {
            auto ranks = [&] {
                py::gil_scoped_release release;
                return r.overlap(start,end);
            }();
            py::dict result;
            for (auto& [rank,exposure] : ranks) {
                py::dict partition;
                for (auto& [labels,duration] : exposure.partition)
                    partition[py::tuple(py::cast(labels))] = duration;
                result[py::int_(rank)] = py::make_tuple(partition,exposure.crossed,exposure.fused);
            }
            return result;
        })
        .def("raw",[](const Result& r, Id index) {
            canonical::Text text;
            {
                py::gil_scoped_release release;
                auto page=r.page(index/page_size);
                r.event(text,page,index%page_size);
            }
            return py::bytes(text.data);
        })
        .def("wire_page",[](const Result& r, Id n) {
            canonical::Text text;
            {
                py::gil_scoped_release release;
                auto p=r.page(n);
                for (Id i=0; i<p.rows(); ++i) {
                    if (i) text.update(",");
                    r.event(text,p,i);
                }
            }
            return py::bytes(text.data);
        })
        .def("signature",[](const Result& r, int fd, Id limit, Id pending, Id reserve) {
            py::gil_scoped_release release;
            Budget budget{limit,pending,reserve};
            budget.check("D08.write");
            Output hash(fd,budget);
            hash.update(canonical::prefix);
            r.write(hash);
            hash.update("]");
            return hash.finish();
        },"fd"_a=-1,"limit"_a=1'024'000'000,"pending"_a=0,"reserve"_a=8'388'608);
    module.def("open_result",&reopen,"blocks"_a,"mapped"_a=true,"limit"_a=1'024'000'000,
               "pending"_a=0,"reserve"_a=8'388'608);
    module.def("evaluation_digest",[](py::object envelope, std::vector<Handle> records, bool summary,
                                     py::object schedule, py::object work, int fd, Id limit, Id pending, Id reserve) {
        Budget budget{limit,pending,reserve};
        budget.check("D09.write");
        ValueBuilder builder(budget);
        auto meta=ValueWriter(builder).write(envelope);
        py::gil_scoped_release release;
        return evaluation(meta,records,summary,schedule,work,fd,budget);
    },"envelope"_a,"records"_a,"summary"_a,"schedule"_a=py::none(),"work"_a=py::none(),"fd"_a=-1,
       "limit"_a=1'024'000'000,"pending"_a=0,"reserve"_a=8'388'608);
}

}  // namespace costmodel
