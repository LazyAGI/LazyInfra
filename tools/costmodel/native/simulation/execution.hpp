#pragma once

#include "simulation/memory.hpp"
#include "planning/sealed.hpp"

namespace costmodel::sim {

using columns::require;

enum class JournalMode { none, legacy, extended };
enum class Destination { memory, mapped };

struct Recording {
    bool detail = true;
    JournalMode journal = JournalMode::none;
    Destination destination = Destination::memory;
};

struct RunOptions {
    bool compressed = false;  // Interval accounting and pause checkpoints.
    bool local = false;       // Local rate updates in theoretical mode.
    Recording recording;
    Budget host{1'024'000'000, 0, 8'388'608};
};

// Neither original graph shape nor the old compact switch enters the kernel.
struct Compatibility {
    RunOptions options;
    bool window;
};

inline Compatibility legacy_options(bool packed, bool compact, bool bindings,
                                     Id frames, bool drain, bool theory,
                                     std::optional<Budget> host = {}) {
    require(frames != 0, "empty sequence");
    bool rows = packed && !bindings;
    bool single = frames == 1 && drain;
    RunOptions result;
    result.compressed = compact && single;
    result.local = result.compressed && theory;
    result.recording.detail = !(rows && compact);
    result.recording.journal = rows ? JournalMode::legacy : JournalMode::none;
    constexpr Id ordinary_limit = Id{8} << 30;
    if (host) result.host = *host;
    else if (!packed) result.host.limit = ordinary_limit;
    if (!packed) result.host.limit = std::min(result.host.limit, ordinary_limit);
    return {result, rows && !single};
}

struct Limits {
    std::optional<Id> events, resident, host_bytes, time_ns;
};

struct FrameKey { Id cycle, attempt; };

struct Sequence {
    Id index, cycles, period;
    Limits limits;
    std::optional<Id> cancel_ns;
    bool drain = true;
    bool compressed = false;

    Id size() const { return columns::product(cycles, period); }
    FrameKey frame(Id number) const {
        require(number < size(), "frame index");
        return {number / period, number % period};
    }
};

// Views borrow the batch owner. A recorder persists dictionary IDs, never
// string_view pointers. The complete output label includes phase and block.
struct Instance {
    std::string_view plan;
    Id sequence;
    FrameKey frame;
    std::optional<Id> wave;
    Id row;
    std::optional<Id> instruction;
};
struct Signal { Instance instance; std::optional<Id> output; };
struct ExecutionPlan {
    std::shared_ptr<const columns::BoundRows> rows;
    std::string fingerprint;

    const columns::BaseRows& base() const {
        require(bool(rows), "missing plan rows");
        return *rows->base;
    }
    // Rule-generated identities use the base rank/profile/layer/block and
    // row ordinal. They need neither a dictionary entry nor a per-row key.
    Instance instance(Id sequence, FrameKey frame, Id row) const {
        const auto& keys = base().identities;
        std::optional<Id> id;
        if (keys) id = keys->instruction(row);
        return {fingerprint, sequence, frame, base().wave(row), row, id};
    }
};

}  // namespace costmodel::sim
