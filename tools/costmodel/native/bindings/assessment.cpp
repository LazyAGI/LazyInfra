#include <pybind11/stl.h>
#include "bindings/exact_io.hpp"
#include "records/record_values.hpp"
#include "records/result.hpp"
#include "bindings/value_io.hpp"
#include "common/storage.hpp"

namespace costmodel {
namespace {

using namespace records;
using namespace py::literals;

// This is the D09 event_lower_ns map itself. Drop the plan and borrow only
// from its detached result dictionary for later lookup and streaming.
struct Lower {
    std::shared_ptr<const Values> owner;
    Value entries;

    py::bytes page(Id start) const {
        canonical::Text out;
        {
            py::gil_scoped_release release;
            for (Id i=start; i<std::min(entries.size(),add(start,page_size)); ++i) {
                if (i!=start) out.update(",");
                out.update("[");
                canonical::write(out,entries.key(i));
                out.update(",");
                canonical::write(out,entries.item(i));
                out.update("]");
            }
        }
        return py::bytes(out.data);
    }

    py::object lookup(py::object key) const {
        Budget budget;
        ValueBuilder data(budget);
        auto target=ValueWriter(data).write(key);
        Id first=0, last=entries.size();
        while (first<last) {
            auto mid=first+(last-first)/2;
            if (less(entries.key(mid),target)) first=mid+1;
            else last=mid;
        }
        if (first==entries.size() || less(target,entries.key(first)))
            throw py::key_error(py::repr(key).cast<std::string>());
        return read_value(entries.item(first));
    }
};

using Totals = std::map<Id,Integer>;

py::dict totals(const Totals& values) {
    py::dict result;
    for (const auto& [key,value] : values) result[py::int_(key)] = write_integer(value);
    return result;
}

py::dict assessment_work(const columns::BaseRows& base, Id limit, Id reserve, Id pending) {
    Budget budget{limit,pending,reserve};
    Builder builder(budget);
    Totals sent, received, executed;
    Pairs items;
    Lower lower;
    {
        py::gil_scoped_release release;
        auto messages=base.root("messages");
        for (Id i=0; i<messages.size(); ++i) {
            auto msg=messages.item(i), key=msg.get("key");
            Integer bytes(std::string(msg.get("wire").text()));
            sent[key.get("source").number()] += bytes;
            received[key.get("destination").number()] += bytes;
        }
        // The same serial stage can occur under many services and rows.
        std::unordered_map<Id,Value> stages;
        std::unordered_map<Id,Rational> rates;
        for (Id row=0; row<base.size(); ++row) {
            auto flops=base.field(row,"cost").get("executedWork").get("flops");
            require(flops.tag()==Tag::integer,"static executed work");
            executed[base.rank[row]] += Integer(std::string(flops.text()));
            auto serial=base.field(row,"stages");
            for (Id j=0; j<serial.size(); ++j) {
                auto stage=serial.item(j), work=stage.get("essential"), peaks=stage.get("peaks");
                if (!work.size()) continue;
                auto [it,inserted]=stages.try_emplace(stage.id);
                if (inserted) {
                    Rational total=0;
                    for (Id i=0; i<work.size(); ++i) {
                        auto part=work.item(i);
                        Rational maximum=0;
                        for (Id k=0; k<part.size(); ++k) {
                            auto amount=part.item(k);
                            require(amount.tag()==Tag::integer && !amount.text().starts_with('-'),
                                    "essential work");
                            for (Id p=0; p<peaks.size(); ++p) {
                                if (compare(part.key(k),peaks.key(p))) continue;
                                auto rate=peaks.item(p);
                                auto [pos,fresh]=rates.try_emplace(rate.id);
                                if (fresh) {
                                    if (rate.tag()==Tag::integer || rate.tag()==Tag::rational)
                                        pos->second=number(rate);
                                    else {
                                        // Match Fraction(str(x)) for decimal rates.
                                        py::gil_scoped_acquire lock;
                                        auto q=contracts().attr("ratio")(read_value(rate));
                                        pos->second=Rational(read_integer(q.attr("numerator")),
                                                             read_integer(q.attr("denominator")));
                                    }
                                }
                                if (pos->second>0) {
                                    Rational ns=number(amount)/pos->second;
                                    maximum=std::max(maximum,ns);
                                }
                                break;
                            }
                        }
                        total+=maximum;
                    }
                    it->second=builder.ratio(total);
                }
                auto key=builder.tuple({base.field(row,"id"),builder.integer(j)});
                columns::make_room(items,budget,"D09.work");
                items.emplace_back(key,it->second);
            }
        }
        lower.entries=builder.map(std::move(items));
        lower.owner=builder.seal();
    }
    return py::dict("sent"_a=totals(sent),"received"_a=totals(received),
                    "static_execution"_a=totals(executed),"event_lower_ns"_a=std::move(lower));
}

// Only requested columns cross the language boundary for explicit timeline
// queries. Element 1 is a stable run-local instance code, zero for global facts.
using Projection=std::map<std::string,std::vector<std::string>>;

py::list selected(const Result& run, Id number, const Projection& requested) {
    std::array<const std::vector<std::string>*,std::size(names)> fields{};
    for (const auto& [name,columns] : requested) {
        auto kind=std::ranges::find(names,name);
        if (kind!=std::end(names)) fields[kind-std::begin(names)]=&columns;
    }
    auto page=run.page(number);
    py::list rows;
    for (Id i=0; i<page.rows(); ++i) {
        auto code=page[Column::kind][i];
        if (!fields[code]) continue;
        auto detail=page.detail(i);
        py::dict values;
        for (const auto& name : *fields[code]) {
            auto value=name=="bound_cost" ? detail.get("instruction").get("cost") : detail.get(name);
            if (value) values[py::str(name)] = read_value(value);
        }
        rows.append(py::make_tuple(names[code],page[Column::instance][i],page[Column::time_ns][i],
                                   number*page_size+i,values));
    }
    return rows;
}

}  // namespace

void bind_assessment(py::module_& module) {
    py::class_<Lower>(module,"EventLower")
        .def("__len__",[](const Lower& lower) { return lower.entries.size(); })
        .def("key",[](const Lower& lower, Id i) { return read_value(lower.entries.key(i)); })
        .def("page",&Lower::page)
        .def("lookup",&Lower::lookup);
    module.def("assessment_work",&assessment_work,"base"_a,"limit"_a,"reserve"_a,"pending"_a);
    module.def("peak_snapshot",[](const Result& run, Id ordinal) {
        auto page=run.page(ordinal/page_size);
        return read_value(page.detail(ordinal%page_size).get("snapshot"));
    });
    module.def("timeline_interval",[](const Result& run, Id ordinal) -> py::object {
        auto page=run.page(ordinal/page_size);
        Id row=ordinal%page_size;
        if (page[Column::kind][row]!=Id(Kind::interval)) return py::none();
        return read_value(page.detail(row).get("part"));
    });
    module.def("timeline_template",[](const columns::BaseRows& base, Id row, bool cost) {
        auto fields=base.field(row,"attrs");
        py::dict attrs;
        for (auto name : {"activity","protocol","traits"})
            if (auto v=fields.get(name)) attrs[name]=read_value(v);
        if (auto v=fields.get("runtime").get("activity"))
            attrs["runtime"]=py::dict("activity"_a=read_value(v));
        return py::make_tuple(read_value(base.field(row,"phase")),read_value(base.field(row,"kind")),
                              attrs,cost ? read_value(base.field(row,"cost")) : py::none());
    });
    module.def("timeline_rows",&selected);
    module.def("timeline_instance",[](const Result& run, Id i) { return read_value(run.instance(i)); });
}

}  // namespace costmodel
