#pragma once

#include <limits>
#include <map>
#include <string>
#include <utility>

#include "common/check.hpp"
#include "common/types.hpp"

namespace costmodel {

// Record whole passes at their call sites. Each search worker owns its report.
// Nested requests and callback delegates restore the caller's active stage.
class LengthReads {
    using Counts = std::map<std::string, Index>;
    static inline thread_local LengthReads* active = nullptr;
    Counts& calls;
    const char* stage;
    LengthReads* previous;

    static std::string key(const char* stage, const char* operation) {
        return std::string("length_reads.") + stage + "." + operation;
    }

  public:
    LengthReads(Counts& calls, const char* stage)
        : calls(calls), stage(stage), previous(std::exchange(active, this)) {}
    LengthReads(const LengthReads&) = delete;
    ~LengthReads() { active = previous; }

    static void initialize(Counts& calls) {
        for (auto stage : {"assemble", "build", "search", "compile", "verify", "evaluate"})
            for (auto operation : {"walk", "copy", "encode", "hash", "compare"})
                calls.try_emplace(key(stage, operation), 0);
    }

    static void add(const char* operation, Index count) {
        if (!active) return;
        Index& total = active->calls[key(active->stage, operation)];
        CM_CHECK(count <= std::numeric_limits<Index>::max() - total, "length read count overflow");
        total += count;
    }
};

} // namespace costmodel
