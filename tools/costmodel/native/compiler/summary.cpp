#include "compiler/compiler.hpp"

#include <set>

namespace costmodel::flow {
namespace {

struct Totals {
    Int read = 0, write = 0, send = 0, phases = 0;
    Compute compute;

    void add(const LocalPhase& p) {
        ++phases;
        read = checked_add(read, p.read_bytes);
        write = checked_add(write, p.write_bytes);
        send = checked_add(send, p.send_bytes);
        for (const auto& [key, work] : p.compute) compute[key] = checked_add(compute[key], work);
    }

    Json portable() const {
        Json result = Json::object();
        result["phases"] = phases;
        result["compute"] = compute;
        result["read_bytes"] = read;
        result["write_bytes"] = write;
        result["send_bytes"] = send;
        return result;
    }
};

struct Reads {
    Int sites = 0, count = 0, bytes = 0;
};

struct Demand {
    std::set<std::string> forward, backward, recompute;
};

struct WeightReport {
    std::map<std::string, Demand> layers;
    std::map<std::string, std::map<Period, Reads>> reads;

    void add(const PartitionedIR& ir, const LocalPhase& p) {
        for (const auto& a : p.reads) {
            const auto id = ir.value(a.ref).parameter;
            if (!id) continue;
            const auto& name = ir.value(id).name;
            auto& stats = reads[name][p.period];
            ++stats.sites;
            stats.count = checked_add(stats.count, a.count);
            stats.bytes = checked_add(stats.bytes, a.bytes);
            auto& layer = layers[ir.model->nodes.at(p.node.index).layer];
            if (p.period == Period::Forward) layer.forward.insert(name);
            else if (p.period == Period::Recompute) layer.recompute.insert(name);
            else layer.backward.insert(name);
        }
    }

    void finish(const PartitionedIR& ir, Json& summary, Json* details) const {
        Int parameters = 0, resident = 0, gradients = 0, optimizer = 0, gathers = 0, pinned = 0;
        std::map<std::string, Int> temporary;
        for (const auto& w : ir.parameters) {
            const auto& v = ir.value(w.resident);
            parameters = checked_add(parameters, prod(w.operand.logical.shape));
            resident = checked_add(resident, v.bytes);
            if (w.retain || w.group.empty())
                for (auto ref : w.copies) pinned = checked_add(pinned, ir.value(ref).bytes);
            if (v.gradient) gradients = checked_add(gradients, ir.value(v.gradient).bytes);
            optimizer = checked_add(optimizer, checked_mul(w.optimizer_elements, 8));
            gathers = checked_add(gathers, w.restorations.size());
            if (!reads.contains(v.name)) continue;
            if (!w.group.empty()) {
                if (w.retain) pinned = checked_add(pinned, w.payload_bytes);
                else temporary.emplace(v.name, w.payload_bytes);
            }
            if (!details || !details->contains("parameters")) continue;
            auto& row = details->at("parameters").at(v.name);
            for (const auto& [period, stats] : reads.at(v.name)) {
                const auto* key = period_name(period);
                row.at("read_sites")[key] = stats.sites;
                row.at("read_counts")[key] = stats.count;
                row.at("read_bytes")[key] = stats.bytes;
            }
        }
        Int slot = 0;
        auto capacity = [&](const auto& demand) {
            Int bytes = 0;
            for (const auto& name : demand) {
                if (auto it = temporary.find(name); it != temporary.end()) bytes = checked_add(bytes, it->second);
            }
            slot = std::max(bytes, slot);
            return bytes;
        };
        for (const auto& [layer, needs] : layers) {
            auto reverse = needs.recompute;
            reverse.insert(needs.backward.begin(), needs.backward.end());
            Int forward_bytes = capacity(needs.forward);
            Int reverse_bytes = capacity(reverse);
            if (!details || !details->contains("weight_usage")) continue;
            auto& row = details->at("weight_usage")[layer];
            row["forward_weights"] = needs.forward;
            row["backward_weights"] = needs.backward;
            row["recompute_weights"] = needs.recompute;
            row["required_weights"] = reverse;
            row["forward_buffer_bytes"] = forward_bytes;
            row["reverse_buffer_bytes"] = reverse_bytes;
        }
        summary["slot_bytes"] = slot;
        summary["double_buffer_bytes"] = checked_mul(slot, 2);
        summary["retained_weight_bytes"] = pinned;
        summary["resident_weight_bytes"] = resident;
        summary["resident_gradient_bytes"] = gradients;
        summary["optimizer_bytes"] = optimizer;
        summary["weight_gathers"] = gathers;
        summary["parameters"] = parameters;
    }
};

}  // namespace

const Json& PartitionedIR::summary() const {
    std::call_once(queries.report, [&] { queries.summary = summarize(nullptr); });
    return queries.summary;
}

size_t PartitionedIR::phase_index(const std::string& id) const {
    std::call_once(queries.phase_names, [&] {
        queries.phases.reserve(phases.size());
        for (size_t i = 0; i < phases.size(); ++i) queries.phases.emplace(phases[i].id(), i);
    });
    return queries.phases.at(id);
}

size_t PartitionedIR::value_index(const std::string& name) const {
    std::call_once(queries.value_names, [&] {
        queries.values.reserve(values.size());
        for (size_t i = 0; i < values.size(); ++i) queries.values.emplace(values[i].name, i);
    });
    return queries.values.at(name);
}

// Compare graph data, excluding instrumentation, query caches and model source locations.
bool PartitionedIR::operator==(const PartitionedIR& other) const {
    if (this == &other) return true;
    if (mesh != other.mesh || training != other.training || nodes != other.nodes || values != other.values ||
        storage != other.storage || phases != other.phases || parameters != other.parameters ||
        policies != other.policies)
        return false;
    if (model == other.model) return true;
    if (model->entry != other.model->entry || model->outputs != other.model->outputs) return false;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& a = model->nodes[i];
        const auto& b = other.model->nodes[i];
        if (a.id != b.id || a.op != b.op || a.layer != b.layer || a.need != b.need || a.dy != b.dy ||
            a.schema->requires_rng != b.schema->requires_rng)
            return false;
    }
    for (auto& p : parameters) {
        const auto& name = value(p.resident).name;
        const auto& a = model->parameters.at(name);
        const auto& b = other.model->parameters.at(name);
        if (a.owner != b.owner || a.version != b.version) return false;
    }
    return true;
}

Json PartitionedIR::summarize(Json* details) const {
    WeightReport weights;
    Totals total, forward, recompute, backward;
    Compute kinds, traffic;
    std::vector<bool> saved(storage.size());
    Shape per_stage(mesh.pp, 0);
    Int largest = 0, scratch = 0, saved_bytes = 0;
    for (const auto& p : phases) {
        total.add(p);
        if (p.period == Period::Forward) forward.add(p);
        else if (p.period == Period::Recompute) recompute.add(p);
        else backward.add(p);
        if (p.node) weights.add(*this, p);
        if (!p.node && p.period == Period::Wgrad && p.name.starts_with("Sync."))
            largest = std::max(largest, p.read_bytes);
        scratch = std::max(scratch, p.comm_scratch_bytes);
        if (p.communicates()) {
            auto& count = kinds[p.comm.kind];
            auto& bytes = traffic[p.comm.group];
            auto& stage = per_stage.at(p.stage);
            count = checked_add(count, p.comm.count);
            bytes = checked_add(bytes, p.send_bytes);
            stage = checked_add(stage, p.send_bytes);
        }
        if (p.period == Period::Forward || (!p.node && p.period == Period::Recompute)) continue;
        // Dependencies include alias sources and de-duplicate repeated reads of the same value.
        for (auto id : p.dependencies) {
            const auto& v = value(id);
            if (v.origin != Origin::Input && (!v.producer || phase(v.producer).name != "Forward")) continue;
            if (details && details->contains("backward_reads"))
                details->at("backward_reads")[v.name].push_back(p.id());
            if (saved.at(v.storage.index)) continue;
            saved.at(v.storage.index) = true;
            saved_bytes = checked_add(saved_bytes, storage.at(v.storage.index).capacity);
        }
    }
    Json report = total.portable();
    if (phases.empty()) {
        for (auto key : {"read_bytes", "write_bytes", "send_bytes"}) report.erase(key);
    }
    if (mesh.pp > 1) {
        for (Int i = 0; i < mesh.pp; ++i) report["send_bytes_per_stage"][std::to_string(i)] = per_stage.at(i);
    }
    report["nodes"] = nodes.size();
    report["collectives"] = kinds;
    report["send_bytes_by_group"] = traffic;
    report["forward"] = forward.portable();
    report["recompute"] = recompute.portable();
    report["backward"] = backward.portable();
    report["saved_candidate_bytes"] = saved_bytes;
    report["largest_gradient_input_bytes"] = largest;
    report["max_comm_scratch_bytes"] = scratch;
    weights.finish(*this, report, details);
    return report;
}

}  // namespace costmodel::flow
