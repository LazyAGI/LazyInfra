#pragma once

#include "records/result_blocks.hpp"

namespace costmodel::records {

constexpr string_view shared_types[] = {
    "costmodel.contracts.AllocationId", "costmodel.contracts.ExecutionId",
    "costmodel.contracts.InstructionId", "costmodel.contracts.SignalId",
    "costmodel.contracts.StorageId", "costmodel.performance.ServiceProfile",
    "costmodel.memory.Block", "costmodel.memory.Segment"
};

template<class Sink> void decimal(Sink& out, Id n) {
    char buffer[24];
    auto result = std::to_chars(buffer,buffer+sizeof(buffer),n);
    out.update({buffer,size_t(result.ptr-buffer)});
}

template<class Sink, class Key, class Detail>
void change(Sink& out, Id now, Id ordinal, Kind kind, Key key, Detail detail,
            canonical::References refs = {}) {
    out.update("[\"record\",\"costmodel.run_record.Change\",[[\"time_ns\",");
    decimal(out,now);
    out.update("],[\"ordinal\",");
    decimal(out,ordinal);
    out.update("],[\"kind\",\"");
    out.update(names[Id(kind)]);
    out.update("\"],[\"instance\",");
    if (key) canonical::write(out,key,refs);
    else out.update("null");
    out.update("],[\"detail\",");
    canonical::write(out,detail,refs);
    out.update("]]]");
}

struct Exposure {
    std::map<std::vector<std::string>,Id> partition;
    Id crossed=0, fused=0;
};

class Result {
    std::shared_ptr<Store> store_;
    Block root_;
    std::string fingerprint_;
    void check() const;
public:
    explicit Result(std::shared_ptr<Store> store, bool verify = false);
    Result(std::shared_ptr<Store> reader, const std::string& fingerprint)
        : store_(std::move(reader)), root_(store_->get(0),0), fingerprint_(fingerprint) {}
    Store& store() const { return *store_; }
    Id size() const { return root_.rows(); }
    Ref meta() const { return root_.root(0); }
    Ref facts() const { return root_.root(1); }
    const std::string& fingerprint() const { return fingerprint_; }
    Id keys() const { return root_[Column::instances].size; }
    Ref instance(Id index) const { return root_.at(root_[Column::instances][index]); }
    Id ordered(Id i) const { return root_[Column::order][i]; }
    std::optional<Id> lookup(Value key, bool signal) const;
    std::vector<Id> positions(Id index) const;
    std::vector<Id> select(Kind kind, std::optional<Id> index) const;
    std::map<Id,Exposure> overlap(Id start, Id end) const;
    std::vector<Id> timeline(Id start, Id end, std::optional<Id> rank) const;
    Block page(Id i) const {
        if (i>=store_->pages()) throw std::out_of_range("D08 page");
        return Block(store_->get(i+1), i+1);
    }
    Ref owner(const Block& page, Id i) const {
        Id code = page[Column::instance][i];
        return code ? instance(code-1) : Ref{};
    }
    template<class Sink> void event(Sink& out, const Block& page, Id i) const {
        change(out,page[Column::time_ns][i],(page.number()-1)*page_size+i,
               Kind(page[Column::kind][i]),owner(page,i),page.detail(i));
    }
    template<class Sink> void write(Sink& out, bool fingerprint = false) const;
    template<class F> void visit(Kind kind, F visit_row) const {
        for (Id number=0; number<store_->pages(); ++number) {
            auto p = page(number);
            for (Id i=0; i<p.rows(); ++i) {
                if (p[Column::kind][i] == Id(kind)) visit_row(p,i);
            }
        }
    }
};

template<class Sink> void Result::write(Sink& out, bool fingerprint) const {
    out.update("[\"record\",\"costmodel.run_record.RunRecord\",[");
    auto fields = meta();
    auto field = [&](string_view name) {
        if (name != "plan") out.update(",");
        out.update("[\"");
        out.update(name);
        out.update("\",");
        canonical::write(out,fields.get(name));
        out.update("]");
    };
    field("plan");
    field("sequence");
    field("source");
    out.update(",[\"changes\",");
    if (fingerprint) canonical::write(out,facts().get("change_hashes"));
    else {
        out.update("[\"list\",[");
        for (Id number=0; number<store_->pages(); ++number) {
            auto p = page(number);
            if constexpr (requires { out.begin_page(p); }) out.begin_page(p);
            for (Id i=0; i<p.rows(); ++i) {
                if (number || i) out.update(",");
                event(out,p,i);
            }
        }
        out.update("]]");
    }
    out.update("],[\"index\",[\"map\",[");
    auto starts = root_[Column::begin];
    auto rows = root_[Column::positions];
    for (Id i=0; i<keys(); ++i) {
        Id key = ordered(i);
        if (i) out.update(",");
        out.update("[");
        canonical::write(out,instance(key));
        out.update(",[\"list\",[");
        for (Id j=starts[key]; j<starts[key+1]; ++j) {
            if (j != starts[key]) out.update(",");
            decimal(out,rows[j]);
        }
        out.update("]]]");
    }
    out.update("]]]");
    field("boundaries");
    if (fingerprint) {
        out.update(",[\"signals\",");
        canonical::write(out,facts().get("signal_hashes"));
        out.update("]");
    } else field("signals");
    field("peaks");
    field("stats");
    field("time_ns");
    field("failure");
    out.update(",[\"schema\",\"D08.v1\"]]]");
}

}  // namespace costmodel::records
