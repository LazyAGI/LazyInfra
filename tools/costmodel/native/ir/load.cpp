#include "ir/model.hpp"
#include "ir/key.hpp"
#include "ops/basic/elementwise.hpp"
#include "ops/common/gemm.hpp"

#include <set>

namespace costmodel::flow {

namespace {
TensorSpec read_spec(const Json& row, const Shape& segments = {}) {
    TensorSpec spec{read_shape(row.at("shape")), row.at("dtype"), segments};
    spec.check();
    return spec;
}

// Old Flow 2 records lack phase order and alias annotations. These defaults cover
// the original schemas only. All current files carry ordered declarations.
Names keys(const Json& row) {
    Names result;
    for (auto& item : row.items()) result.push_back(item.key());
    return result;
}

Names export_order(const ModelIR& m) {
    Names result;
    for (auto& ref : m.flows.at(m.entry).at("outputs"))
        for (auto& [key, value] : m.outputs.items())
            if (value == ref && !has(result, key)) {
                result.push_back(key);
                break;
            }
    return result;
}

Phase read_phase(const std::string& name, const Json& row, const Json& views) {
    Phase p{name};
    auto reads = row.at("reads").get<Names>(), writes = row.at("writes").get<Names>();
    for (const auto& item : views) {
        auto dest = item.at(0).get<std::string>();
        CM_CHECK(!p.aliases.contains(dest), "duplicate view ", dest);
        p.aliases[dest] = {item.at(1), read_count(item.at(2), "view offset"), read_shape(item.at(3))};
    }
    CM_CHECK(reads.size() >= p.aliases.size() && writes.size() >= p.aliases.size(), "bad aliases");
    size_t r = reads.size() - p.aliases.size(), w = writes.size() - p.aliases.size();
    for (auto& [dest, v] : p.aliases) {
        CM_CHECK(reads.at(r++) == v.source && writes.at(w++) == dest, "invalid alias ", dest);
    }
    reads.resize(reads.size() - p.aliases.size());
    writes.resize(writes.size() - p.aliases.size());
    p.reads = accesses(reads);
    p.writes = accesses(writes);
    return p;
}

Phase legacy_forward(const Node& n, const ModelIR& m) {
    Phase p{"Forward"};
    static const Names views{"Split",     "SplitQKV",   "SplitAxes", "Unpack",
                             "LastToken", "WindowTail", "PopToken"};
    if (has(views, n.op)) {
        for (auto& [key, ref] : n.outputs) p.aliases[key] = {"X"};
    } else {
        auto xs = logical_inputs(m, n);
        auto reads = InferContext{*n.schema, n.args, xs}.data_inputs();
        append(reads, n.params.keys());
        auto writes = n.outputs.keys();
        append(writes, n.aux.keys());
        p.reads = accesses(reads);
        p.writes = accesses(writes);
    }
    return p;
}

void restore_backward(Node& n, const Json& g, const Json& d) {
    n.need = g.at("need").get<Names>();
    n.dy = g.at("dy").get<Names>();
    for (auto& p : n.need) CM_CHECK(n.inputs.contains(p) || n.params.contains(p), "bad gradient target ", p);
    for (auto& p : n.dy)
        CM_CHECK(p.starts_with("d") && n.outputs.contains(p.substr(1)), "bad gradient source ", p);
    auto& phases = g.at("phases");
    Names order;
    if (d.is_null()) {
        for (auto name : {"Dgrad", "Wgrad", "Bgrad", "GradX", "GradZ", "GradW", "Backward"})
            if (phases.contains(name)) order.push_back(name);
    } else
        order = d.at("phases").get<Names>();
    CM_CHECK(order.size() == phases.size(), "missing phase in ", n.id);
    BackwardResult result;
    for (auto& name : order) {
        Json aliases = Json::array();
        if (!d.is_null())
            aliases = d.at("aliases").value(name, Json::array());
        else if (n.op == "Add")
            for (auto& k : n.need) aliases.push_back({"d" + k, "dY", 0, Json::array()});
        result.push_back(read_phase(name, phases.at(name), aliases));
    }
    n.backward = std::make_shared<const BackwardResult>(std::move(result));
    finalize(n);
    if (n.builtin && dynamic_cast<const Linear*>(n.rule.get())) check_projection_gradients(*n.backward);
    size_t i = 0;
    for (auto& name : order)
        CM_CHECK(phases.at(name).at("forward_reads") == n.forward_reads.at(i++), "bad forward_reads at ",
                 n.id);
}

struct Reader {
    ModelIR& m;
    const Json& vs;
    const Json& ps;
    const Json& segments_by_ref;
    ParameterBinding binding{m};

    TensorSpec add_value(const std::string& ref, const std::string& origin, Shape widths = {}) {
        const auto& row = vs.at(ref);
        CM_CHECK(row.at("origin") == origin, "producer mismatch ", ref);
        CM_CHECK(m.ids.emplace(ref, ValueId{m.tensors.size()}).second, "duplicate value ", ref);
        auto spec =
            read_spec(row, segments_by_ref.contains(ref) ? read_shape(segments_by_ref.at(ref)) : widths);
        Value v{spec};
        if (origin == "input") {
            v.batch = row.at("batch");
            v.sequence_parallel = row.at("sequence_parallel");
            auto expected = input_value(m, ref);
            CM_CHECK(v.spec == expected.spec && v.batch == expected.batch &&
                         v.sequence_parallel == expected.sequence_parallel,
                     "inconsistent input spec ", ref);
        } else {
            CM_CHECK(ref.starts_with("v"), "invalid activation name ", ref);
            v.producer = NodeId{m.nodes.size()};
        }
        m.tensors.push_back(std::move(v));
        return spec;
    }

    void bind(Node& n, const Json& row, const Json& d) {
        using json_text::operator==;
        const auto& s = *n.schema;
        CM_CHECK(!d.is_null() || n.builtin, "missing extension schema for ", n.op);
        if (!d.is_null()) {
            CM_CHECK(d.at("version") == s.version && d.at("inputs") == s.inputs &&
                         d.at("outputs") == s.outputs,
                     "incompatible schema ", n.op);
        }
        auto& src = row.at("inputs");
        CM_CHECK_EQ(src.size(), s.inputs.size(), "wrong input arity");
        for (auto& k : s.inputs) {
            if (src.at(k).is_null()) {
                CM_CHECK(has(s.optional, n.inputs.size()), "missing ", k);
                n.inputs[k] = "";
                n.sources.emplace_back();
            } else {
                auto v = src.at(k).get<std::string>();
                CM_CHECK(m.ids.contains(v), n.id, " unordered edge ", k, "=", v);
                CM_CHECK(vs.at(v).at("origin") == "input" || vs.at(v).at("kind") == "outputs",
                         "auxiliary cannot be a graph input ", v);
                n.inputs[k] = v;
                n.sources.push_back(m.ids.at(v));
            }
        }
        LogicalResult r;
        auto params = d.is_null() ? keys(row.at("params")) : d.at("params").get<Names>();
        if (d.is_null()) {
            auto number = [&](const std::string& key) {
                return std::stoull(row.at("params").at(key).get<std::string>().substr(1));
            };
            std::sort(params.begin(), params.end(), [&](auto& a, auto& b) { return number(a) < number(b); });
        }
        CM_CHECK_EQ(params.size(), row.at("params").size(), "invalid parameter order");
        for (auto& slot : params) {
            const auto id = row.at("params").at(slot).get<std::string>();
            auto& p = ps.at(id);
            Shape widths;
            if (d.is_null()) {
                if (n.op == "QKV")
                    widths.assign(3, n.args.at("dim").get<Int>());
                else if (slot == "W")
                    widths = segments(n.args);
            }
            auto t = read_spec(p, segments_by_ref.contains(id) ? read_shape(segments_by_ref.at(id)) : widths);
            binding.parameter(n, slot, t);
            CM_CHECK_EQ(n.params.at(slot), id, "parameter sharing mismatch ", id);
            auto& meta = m.parameters.at(id);
            auto axis = meta.remat_axis;
            CM_CHECK(p.at("slot") == slot && p.at("owner") == meta.owner && p.at("share") == meta.share &&
                         (!axis || p.at("remat_axis").is_number_integer()) &&
                         p.at("remat_axis") == (axis ? Json(*axis) : Json(nullptr)),
                     "invalid parameter ", id);
            meta.version = read_count(p.at("version"), "version");
            r.params[slot] = t;
        }
        auto emit = [&](const std::string& kind, const Names& order, auto& refs, auto& specs) {
            auto& ports = row.at(kind);
            CM_CHECK_EQ(ports.size(), order.size(), "wrong port count ", kind);
            for (auto& k : order) {
                auto ref = ports.at(k).get<std::string>();
                Shape widths;
                if (d.is_null() && kind == "outputs") {
                    widths = segments(n.args);
                    if (!n.args.contains("out") && !n.inputs.empty() && !n.inputs.begin()->second.empty()) {
                        auto& x = m.spec(n.inputs.begin()->second);
                        if (vs.at(ref).at("shape") == x.shape) widths = x.segments;
                    }
                }
                CM_CHECK(vs.at(ref).at("kind") == kind && vs.at(ref).at("port") == k, "invalid port ", ref);
                refs[k] = ref;
                specs[k] = add_value(ref, n.id, widths);
                n.results.push_back(m.ids.at(ref));
            }
        };
        emit("outputs", s.outputs, n.outputs, r.outputs);
        emit("aux", d.is_null() ? keys(row.at("aux")) : d.at("aux").get<Names>(), n.aux, r.aux);
        for (auto& [port, routes] : row.at("grad_routes").items()) r.routes[port] = routes.get<Names>();
        r.forward = d.is_null() ? legacy_forward(n, m)
                                : read_phase("Forward", d.at("forward"),
                                             d.at("aliases").value("Forward", Json::array()));
        const auto xs = logical_inputs(m, n);
        InferContext c{s, n.args, xs};
        complete(r, c, true);
        if (n.builtin) {
            auto expected = legacy_forward(n, m);
            CM_CHECK(std::ranges::is_permutation(expected.reads, r.forward.reads),
                     "invalid saved forward reads");
            CM_CHECK(expected.name == r.forward.name && expected.writes == r.forward.writes &&
                         expected.aliases == r.forward.aliases, "invalid saved forward dependencies");
            r.forward.reads = std::move(expected.reads);
            if (dynamic_cast<const Elementwise*>(n.rule.get()))
                CM_CHECK(r.outputs.at("Y") == c.x() && r.aux.empty() && r.params.empty(),
                         "invalid elementwise output at ", n.path);
            if (dynamic_cast<const Linear*>(n.rule.get())) check_projection(c, r);
        }
        n.logical = std::make_shared<const LogicalResult>(std::move(r));
    }
};
} // namespace

Model ModelIRBuilder::load(Json data, std::optional<GradientTargets> target, bool cache) const {
    using json_text::operator==;
    CM_CHECK(data.at("schema") == "flow.model.2", "invalid model IR");
    auto model = std::make_shared<ModelIR>();
    auto& m = *model;
    m.entry = data.at("entry");
    m.inputs = data.at("inputs").get<Names>();
    m.outputs = std::move(data.at("outputs"));
    m.flows = std::move(data.at("flows"));
    m.records = std::move(data.at("records"));
    m.input_specs = std::move(data.at("input_specs"));
    m.symbols = std::move(data.at("symbols"));
    m.arguments = std::move(data.at("arguments"));
    m.communications = std::move(data.at("communications"));
    const auto& logic = data["logic"];
    const auto& g = data["autograd"];
    const auto& rows = data.at("nodes");
    const bool restore = !g.is_null() && (!target || target->portable() == g.at("goals"));
    m.exports = logic.is_null() ? export_order(m) : logic.at("exports").get<Names>();
    auto exports = m.exports;
    std::sort(exports.begin(), exports.end());
    CM_CHECK_EQ(exports, keys(m.outputs), "invalid export order");
    const Json empty = Json::object();
    Reader reader{m, data.at("values"), data.at("parameters"),
                  logic.is_null() ? empty : logic.at("segments")};
    for (auto& ref : m.inputs) {
        auto& spec = m.input_specs.at(ref.substr(1));
        if (!spec.contains("segments") && reader.segments_by_ref.contains(ref))
            spec["segments"] = reader.segments_by_ref.at(ref);
        reader.add_value(ref, "input");
    }
    if (!logic.is_null()) CM_CHECK_EQ(logic.at("topology").size(), rows.size(), "invalid topology");
    m.nodes.reserve(rows.size());
    TemplatesByKey<LogicalResult> logical;
    TemplatesByKey<BackwardResult> backward;
    for (size_t i = 0; i < rows.size(); ++i) {
        Node n;
        const Json missing;
        const auto& entry = logic.is_null() ? missing : logic.at("topology").at(i);
        CM_CHECK(logic.is_null() || (entry.is_array() && entry.size() == 2 && entry[0].is_string()),
                 "invalid topology entry at ", i);
        n.id = logic.is_null() ? "n" + std::to_string(i) : entry.at(0).get<std::string>();
        const auto& d =
            logic.is_null() ? missing : logic.at("declarations").at(read_count(entry.at(1), "declaration"));
        CM_CHECK(logic.is_null() || d.is_object(), "missing declaration ", n.id);
        const auto& row = rows.at(n.id);
        n.path = row.at("path");
        n.layer = row.at("layer");
        CM_CHECK_EQ(Json(n.layer), m.flows.at(n.path.substr(0, n.path.rfind('/'))).at("layer"),
                    "invalid layer");
        n.op = row.at("op");
        n.line = read_count(row.at("line"), "source line");
        static_cast<Definition&>(n) = registry.lookup(n.op);
        n.args = n.schema->bind(row.at("args"));
        at_node(n, [&] {
            reader.bind(n, row, d);
            if (restore) restore_backward(n, g.at("nodes").at(n.id), d);
        });
        bool share = cache && !n.callbacks;
        n.logical_id = logical.identify(logical_key(n, logical_inputs(m, n)), n.logical, share);
        if (restore) n.backward_id = backward.identify(backward_key(n), n.backward, share);
        m.nodes.push_back(std::move(n));
    }
    CM_CHECK(m.ids.size() == reader.vs.size() && m.parameters.size() == reader.ps.size(), "unbound values");
    check_model(m);
    if (restore) {
        CM_CHECK_EQ(g.at("nodes").size(), m.nodes.size(), "invalid adjoint table");
        m.goals = GradientTargets::from_training(g.at("goals"));
        m.seeds = g.at("seeds").get<Names>();
        validate_gradients(m);
    } else
        differentiate(m, target.value_or(GradientTargets{}), cache);
    return model;
}

} // namespace costmodel::flow
