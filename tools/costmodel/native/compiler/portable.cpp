#include "compiler/compiler.hpp"

namespace costmodel::flow {
namespace {

std::string storage_name(size_t index) {
    return "s" + std::to_string(index);
}

std::string producer(const PartitionedIR& ir, const LocalValue& v) {
    switch (v.origin) {
    case Origin::Input:
        return "input";
    case Origin::Parameter:
        return "parameter";
    case Origin::Seed:
        return "seed";
    case Origin::Phase:
        return ir.phase(v.producer).id();
    case Origin::Pending:
        CM_THROW(Error, "unbound value ", v.name);
    }
    CM_THROW(Error, "invalid producer");
}

Json value_record(const PartitionedIR& ir, const LocalValue& v) {
    Json row = v.spec.desc(ir.mesh);
    row["producer"] = producer(ir, v);
    row["storage"] = storage_name(v.storage.index);
    row["offset"] = v.offset;
    row["strides"] = v.strides;
    row["version"] = v.parameter ? ir.storage.at(v.storage.index).version : 0;
    if (v.alias_of) row["alias_of"] = ir.value(v.alias_of).name;
    if (v.gradient_of) row["gradient_of"] = ir.value(v.gradient_of).name;
    if (v.parameter) row["parameter"] = ir.value(v.parameter).name;
    if (v.replay_of) row["replay_of"] = ir.value(v.replay_of).name;
    Json::array_t uses;
    uses.reserve(v.uses.size());
    for (const auto& use : v.uses) {
        if (use.kind == UseKind::Spec) {
            uses.push_back({ir.model->nodes.at(use.node.index).id, use.port, "spec"});
        } else {
            auto mode = use.kind == UseKind::Read ? "read" : "alias";
            uses.push_back({ir.phase(use.phase).id(), use.port, mode});
        }
    }
    row["uses"] = std::move(uses);
    return row;
}

Json accesses(const PartitionedIR& ir, const std::vector<LocalAccess>& items) {
    Json::array_t result;
    result.reserve(items.size());
    for (const auto& a : items) {
        auto& access = result.emplace_back();
        access["port"] = a.port;
        access["ref"] = ir.value(a.ref).name;
        access["count"] = a.count;
        access["region"] = a.region;
        access["elements"] = a.elements;
        access["bytes"] = a.bytes;
        if (a.padding_bytes) access["padding_bytes"] = a.padding_bytes;
    }
    return result;
}

Json communication(const PartitionedIR& ir, const LocalPhase& p) {
    const auto& op = p.comm;
    bool active = p.send_bytes > 0;
    Json row;
    row["kind"] = active ? op.kind : "NoOp";
    row["group"] = op.group;
    row["logical_bytes"] = active ? op.bytes : 0;
    row["count"] = active ? op.count : 0;
    row["send_bytes"] = row["receive_bytes"] = p.send_bytes;
    row["active"] = active;
    row["barrier"] = p.barrier();
    if (!active) return row;
    if (!p.node) {
        row["role"] = p.period == Period::Wgrad ? "grad" : "weight";
        row["communicator"] = op.group + "." + op.kind;
    }
    for (const auto& a : p.reads) row["source"].push_back(ir.value(a.ref).name);
    for (const auto& a : p.writes) row["destination"].push_back(ir.value(a.ref).name);
    if (op.kind == "SendRecv") {
        row["from_stage"] = ir.value(p.reads.front().ref).spec.stage;
        row["to_stage"] = ir.value(p.writes.front().ref).spec.stage;
    }
    return row;
}

Json phase_record(const PartitionedIR& ir, const LocalPhase& p) {
    Json row;
    row["owner"] = p.owner;
    row["name"] = p.name;
    row["period"] = period_name(p.period);
    row["stage"] = p.stage;
    row["compute"] = p.compute;
    row["workspace"] = p.workspace;
    row["reads"] = accesses(ir, p.reads);
    row["writes"] = accesses(ir, p.writes);
    auto& aliases = row["aliases"] = Json::object();
    for (auto [dest, src] : p.aliases) aliases[ir.value(dest).name] = ir.value(src).name;
    auto& deps = row["dependencies"] = Json::array();
    for (auto id : p.dependencies) deps.push_back(ir.value(id).name);
    row["read_bytes"] = p.read_bytes;
    row["write_bytes"] = p.write_bytes;
    row["send_bytes"] = p.send_bytes;
    if (!p.estimate.empty()) row["estimate"] = p.estimate;
    if (!p.comm.kind.empty()) row["communication"] = communication(ir, p);
    if (p.comm.kind == "Slice") row["local_transform"] = "Slice";
    if (p.comm_scratch_bytes) row["comm_scratch_bytes"] = p.comm_scratch_bytes;
    return row;
}

Json policy_records(const PartitionedIR& ir) {
    auto rows = Json::array();
    for (const auto& [key, sites] : ir.policies) {
        Int read = 0, write = 0, send = 0, ops = 0;
        bool barrier = false;
        Names ids;
        for (auto site : sites) {
            const auto& p = ir.phase(site);
            ids.push_back(p.id());
            read = checked_add(read, p.read_bytes);
            write = checked_add(write, p.write_bytes);
            send = checked_add(send, p.send_bytes);
            for (const auto& [name, n] : p.compute) ops = checked_add(ops, n);
            barrier |= p.barrier();
        }
        rows.push_back({{"role", key.role},
                        {"period", key.period},
                        {"kind", key.kind},
                        {"group", key.group},
                        {"active", !sites.empty()},
                        {"count", sites.size()},
                        {"read_bytes", read},
                        {"write_bytes", write},
                        {"reduce_ops", ops},
                        {"sites", std::move(ids)},
                        {"send_bytes", send},
                        {"barrier", barrier}});
    }
    return rows;
}

Json parameter_record(const PartitionedIR& ir, const LocalParameter& p) {
    const auto& v = ir.value(p.resident);
    const auto& meta = ir.model->parameters.at(v.name);
    Json row;
    row["owner"] = meta.owner;
    row["shape"] = p.operand.logical.shape;
    row["version"] = meta.version;
    row["storage"] = v.name;
    row["compute"] = p.compute ? Json(ir.value(p.compute).name) : Json(nullptr);
    auto& copies = row["copies"] = Json::object();
    for (auto id : p.copies) copies[ir.value(id).name] = ir.value(id).spec.stage;
    auto& restorations = row["restorations"] = Json::array();
    for (const auto& restore : p.restorations) {
        const auto& name = ir.value(restore.ref).name;
        restorations.push_back(name);
    }
    auto& shard = row["shard"];
    shard["group"] = p.group.empty() ? Json(nullptr) : Json(p.group);
    shard["degree"] = p.degree;
    shard["axis"] = p.axis ? Json(*p.axis) : Json(nullptr);
    shard["local"] = v.local;
    shard["operand"] = p.operand.local(ir.mesh);
    shard["payload_bytes"] = p.payload_bytes;
    row["read_sites"] = row["read_counts"] = row["read_bytes"] = Json::object();
    row["needs_gradient"] = p.needs_gradient;
    row["trainable"] = p.trainable;
    row["optimizer_partition_elements"] = p.optimizer_elements;
    row["gradient"] = v.gradient ? Json(ir.value(v.gradient).name) : Json(nullptr);
    row["resident_gradient_bytes"] = v.gradient ? ir.value(v.gradient).bytes : 0;
    row["optimizer_bytes"] = checked_mul(p.optimizer_elements, 8);
    return row;
}

} // namespace

Json PartitionedIR::section(const std::string& key) const {
    if (key.empty()) throw std::out_of_range(key);
    if (key == "summary") return summary();
    auto out = encode(nullptr, key);
    if (!out.contains(key)) throw std::out_of_range(key);
    return std::move(out.at(key));
}

Json PartitionedIR::encode(std::string* stream, std::string_view only) const {
    Json out = Json::object();
    auto want = [&](std::string_view name) { return only.empty() || only == name; };
    if (want("schema")) out["schema"] = "flow.distributed.2";
    if (want("entry")) out["entry"] = model->entry;
    if (want("mesh")) out["mesh"] = mesh.portable();
    if (want("groups")) out["groups"] = mesh.groups();
    if (want("training")) out["training"] = training;
    if (want("outputs")) out["outputs"] = model->outputs;
    for (auto table : {"nodes", "gradients", "parameters", "recomputed", "backward_reads", "weight_usage"}) {
        if (want(table)) out[table] = Json::object();
    }
    if (want("nodes")) {
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& op = model->nodes.at(i);
            const auto& local = nodes.at(i);
            auto& row = out["nodes"][op.id];
            row["op"] = op.op;
            row["layer"] = op.layer;
            row["stage"] = local.stage;
            row["need"] = op.need;
            row["dy"] = op.dy;
            auto& ports = row["ports"];
            for (const auto& [port, id] : local.ports)
                ports[port] = id ? Json(value(id).name) : Json(nullptr);
            for (auto id : local.phases) row["phases"].push_back(phase(id).id());
            if (op.schema->requires_rng) row["requires_rng"] = true;
        }
    }
    if (want("gradients") || want("recomputed")) {
        for (const auto& v : values) {
            if (want("gradients") && v.gradient) out.at("gradients")[v.name] = value(v.gradient).name;
            if (want("recomputed") && v.replay) out.at("recomputed")[v.name] = value(v.replay).name;
        }
    }
    if (want("parameters")) {
        for (const auto& p : parameters)
            out.at("parameters")[value(p.resident).name] = parameter_record(*this, p);
    }
    if (want("policies")) out["policies"] = policy_records(*this);
    if (want("parameters") || want("backward_reads") || want("weight_usage")) {
        auto report = summarize(&out);
        if (want("summary")) out["summary"] = std::move(report);
    }
    // File output writes the largest tables row by row. The native query API
    // can also collect the same records into a structured Flow 2 document.
    if (stream) {
        *stream = out.dump();
        stream->pop_back();
        out.clear();
    }
    auto table = [&](const char* name, auto& rows, auto emit) {
        if (!want(name)) return;
        if (stream)
            *stream += "," + Json(name).dump() + ":{";
        else
            out[name] = Json::object();
        size_t i = 0;
        for (const auto& item : rows) {
            auto [key, row] = emit(item, i);
            if (stream) {
                if (i) stream->push_back(',');
                *stream += Json(key).dump();
                stream->push_back(':');
                *stream += row.dump();
            } else
                out.at(name)[key] = std::move(row);
            ++i;
        }
        if (stream) stream->push_back('}');
    };
    Json restored = Json::object();
    if (want("values")) {
        for (const auto& p : parameters) {
            for (const auto& restore : p.restorations) {
                auto& item = restored[value(restore.ref).name];
                item["scope"] = restore.epoch == "Retained" ? Json(nullptr) : Json(restore.scope);
                item["epoch"] = restore.epoch;
            }
        }
    }
    table("values", values, [&](const auto& v, size_t) {
        auto row = value_record(*this, v);
        if (auto pos = restored.find(v.name); pos != restored.end()) row.update(*pos);
        return std::pair{v.name, std::move(row)};
    });
    table("storage", storage, [&](const auto& s, size_t i) {
        Json row = {{"capacity", s.capacity},
                    {"stage", s.stage},
                    {"version", s.version},
                    {"owner", value(s.owner).name}};
        return std::pair{storage_name(i), std::move(row)};
    });
    table("phases", phases, [&](const auto& p, size_t) { return std::pair{p.id(), phase_record(*this, p)}; });
    if (stream) stream->push_back('}');
    return out;
}

std::string PartitionedIR::dump() const {
    std::string result;
    encode(&result);
    return result;
}

} // namespace costmodel::flow
