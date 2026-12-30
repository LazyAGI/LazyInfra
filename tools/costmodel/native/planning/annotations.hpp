#pragma once

#include "common/value.hpp"

namespace costmodel::columns {

// All structured values refer to one DAG. Services are profile indexed;
// instance attributes never require a duplicate copy of their nested data.
struct Annotations {
    std::shared_ptr<const Values> values;
    Value roots;
    Dense instructions, services;

    Annotations(Budget& budget, std::shared_ptr<const Values> dictionary, Id root,
                Input rows, Input profiles)
        : values(std::move(dictionary)), roots(values->at(root)),
          instructions(budget, rows), services(budget, profiles) {
        require(roots.tag() == Tag::map, "annotation root");
        require(!instructions.size() || services.size(),
                "instruction profiles");
        for (auto data : {&instructions, &services})
            require(!data->size() || data->view().maximum() < values->size(), "value coverage");
    }

    Value root(std::string_view name) const { return roots.get(name); }
    Value instruction(Id row) const { return values->at(instructions[row]); }
    Value service(Id profile) const { return values->at(services[profile]); }

    template<class F> void layout(F visit) const {
        values->layout(visit);
        visit("instruction", instructions);
        visit("service", services);
    }
};

}  // namespace costmodel::columns
