#include "ops/schema.hpp"

#include <set>

namespace costmodel::flow {

void Schema::check() const {
    CM_CHECK(!name.empty() && !version.empty() && !inputs.empty() && !outputs.empty(), "invalid schema ",
             name);
    CM_CHECK(options.is_object(), "invalid options for ", name);
    std::set<std::string> ports;
    for (auto list : {&inputs, &outputs})
        for (auto& p : *list) CM_CHECK(!p.empty() && ports.insert(p).second, name, " duplicate port ", p);
    for (auto& p : ports) CM_CHECK(!ports.contains("d" + p), name, " gradient port collision d", p);
    for (auto& p : nondiff) CM_CHECK(has(inputs, p), name, " unknown nondiff input ", p);
    for (auto list : {&optional, &metadata}) {
        std::set<int> seen;
        for (auto i : *list)
            CM_CHECK(i >= 0 && size_t(i) < inputs.size() && seen.insert(i).second, name,
                     " invalid or duplicate port index ", i);
    }
    if (!reverse.empty())
        CM_CHECK(inputs == Names{"X"} && outputs == Names{"Y"}, name, " reverse requires X -> Y");
    Names required;
    for (auto& [key, v] : options.items()) {
        CM_CHECK(!v.is_object() &&
                     !(v.is_array() &&
                       (v.empty() || !std::ranges::all_of(v, [](const Json& x) { return x.is_string(); }))),
                 name, " invalid option ", key);
        if (v.is_null()) required.push_back(key);
    }
    bind(Json::object(), required);
}

// null denotes a required positive integer. Arrays are enums, first spelling is the default.
Json Schema::bind(const Json& provided, const Names& deferred) const {
    CM_CHECK(provided.is_object(), name, " attributes must be an object");
    for (auto& k : deferred) CM_CHECK(options.contains(k), "unknown ", name, " attribute ", k);
    for (auto& [k, v] : provided.items()) CM_CHECK(options.contains(k), "unknown ", name, " attribute ", k);
    Json args = Json::object();
    for (auto& [key, rule] : options.items()) {
        if (has(deferred, key)) continue;
        CM_CHECK(provided.contains(key) || !rule.is_null(), "missing option ", key);
        const auto& v = provided.contains(key) ? provided.at(key) : rule.is_array() ? rule.front() : rule;
        bool ok;
        if (key == "share")
            ok = v.is_string() || (v.is_object() && v.contains("owner") && v.contains("slot") &&
                                   v.at("owner").is_string() && v.at("slot").is_string());
        else if (rule.is_array())
            ok = v.is_string() && has(rule, v);
        else if (rule.is_null() || rule.is_number_integer())
            ok = v.is_number_integer() && (v.get<Int>() > 0 || (v == 0 && rule == 0));
        else if (rule.is_number_float())
            ok = v.is_number() && std::isfinite(v.get<double>());
        else
            ok = v.type() == rule.type();
        CM_CHECK(ok, "invalid ", key, "=", v);
        args[key] = v;
    }
    return args;
}

Json communication_rules(const std::string& role, const std::string& kind, const std::string& group,
                         const Names& stages) {
    const bool weight = role == "weight", grad = role == "grad";
    const bool restore = group == "dp" || group == "gtp_remat" || group == "fsdp";
    const bool valid = (grad && kind == "AllReduce" &&
                        has(Names{"tp", "dp", "ep", "cp", "etp", "replica", "gtp_remat", "fsdp"}, group)) ||
                       (restore && ((weight && kind == "AllGather") || (grad && kind == "ReduceScatter"))) ||
                       ((weight || grad) && group == "pp" && kind == "SendRecv");
    CM_CHECK(valid, "unsupported communication declaration ", role, " ", kind, " ", group);
    Names allowed = weight ? Names{"Forward", "Recompute", "Backward"} : Names{"Wgrad"};
    Json result = Json::array();
    for (auto& stage : stages.empty() ? allowed : stages) {
        CM_CHECK(has(allowed, stage), "invalid ", role, " communication stage ", stage);
        result.push_back({role, kind, group, stage});
    }
    return result;
}

} // namespace costmodel::flow
